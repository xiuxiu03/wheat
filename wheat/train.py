"""训练入口。以年份为批次，验证集选择权重，测试集仅用于最终报告。"""

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .model import Forecast, objective

BASE = ["xgboost", "lstm", "bilstm", "transformer", "cross"]
MODES = BASE + ["proposed", "no_space", "no_lag", "no_llm", "no_water", "no_remote"]


def inputs(panel, device):
    return {
        key: torch.as_tensor(panel[key], device=device)
        for key in ["x", "seen", "static", "idx", "km", "days", "y"]
    }


def run(root, mode, seed=None, epochs=None, llm=False):
    with np.load(root / "panel.npz") as f:
        data = dict(f)
    cfg = json.loads(str(data["config"]))
    if cfg.get("alignment") != "daily_v2":
        raise ValueError("请重新运行 wheat.prepare")
    seed = cfg["seed"] if seed is None else seed
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    years, y = data["years"], data["y"]
    train = years <= cfg["train_end"]
    valid = (~train) & (years <= cfg["valid_end"])
    test = years > cfg["valid_end"]
    assert all(np.isfinite(y[m]).any() for m in (train, valid, test))
    llm = mode == "proposed" or (llm and mode not in BASE + ["no_llm"])
    if llm and not (root / "knowledge.npz").is_file():
        raise FileNotFoundError(
            "请先生成并复核知识库，再执行 wheat.knowledge embed。无知识试跑请指定 --mode no_llm"
        )
    dest = root / (mode + ("_knowledge" if llm else "")) / str(seed)
    dest.mkdir(exist_ok=True, parents=True)
    if mode == "xgboost":
        from xgboost import XGBRegressor

        x = np.concatenate([data["x"], data["seen"]], -1).reshape(*y.shape, -1)
        x = np.concatenate(
            [x, np.broadcast_to(data["static"], (*y.shape, data["static"].shape[1]))], 2
        )
        a, b = [m[:, None] & np.isfinite(y) for m in (train, valid)]
        tree = XGBRegressor(
            n_estimators=500,
            max_depth=4,
            learning_rate=0.04,
            early_stopping_rounds=20,
            random_state=seed,
            n_jobs=2,
        )
        tree.fit(x[a], y[a], eval_set=[(x[b], y[b])], verbose=False)
        tree.save_model(dest / "tree.json")
        pred = tree.predict(x.reshape(-1, x.shape[-1])).reshape(*y.shape, 1)
    else:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        tensors = inputs(data, device)
        knowledge = None
        if llm:
            from .knowledge import vectors

            knowledge = torch.tensor(
                vectors(root, data), device=device, dtype=torch.float32
            )
            np.save(dest / "knowledge_used.npy", knowledge.cpu().numpy())
        model = Forecast(
            cfg,
            data["static"].shape[1],
            mode,
            0 if knowledge is None else knowledge.size(1),
        ).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=lr=0.0003, weight_decay=0.0001)
        print("实际学习率:", opt.param_groups[0]["lr"], flush=True)

        def forward(i, warm=False):
            return model(
                tensors["x"][i],
                tensors["seen"][i],
                tensors["static"],
                tensors["idx"],
                tensors["km"],
                tensors["days"][i],
                knowledge,
                warm,
            )

        best = np.inf
        history = []
        for epoch in range(epochs or cfg["epochs"]):
            model.train()
            losses = []
            for i in np.random.permutation(np.flatnonzero(train)):
                if not np.isfinite(y[i]).any():
                    continue
                opt.zero_grad()
                p, aux = forward(
                    i, epoch < min(cfg["warmup"], (epochs or cfg["epochs"]) // 3)
                )
                loss = objective(p, tensors["y"][i].float(), aux)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), 1, error_if_nonfinite=True
                )
                opt.step()
                losses.append(loss.item())
            model.eval()
            with torch.no_grad():
                v = np.stack(
                    [forward(i)[0][:, 0].cpu().numpy() for i in np.flatnonzero(valid)]
                )
            score = float(np.sqrt(np.nanmean((v - y[valid]) ** 2)))
            history.append([epoch + 1, np.mean(losses), score])
            if not np.isfinite(score):
                raise ValueError("验证损失异常")
            if score < best:
                best, at = score, epoch
                weights = {
                    k: v.detach().cpu().clone() for k, v in model.state_dict().items()
                }
            if epoch - at >= cfg["patience"]:
                break
        pd.DataFrame(history, columns=["epoch", "loss", "val_rmse"]).to_csv(
            dest / "history.csv", index=False
        )
        model.load_state_dict(weights)
        torch.save(weights, dest / "weights.pt")
        pieces = []
        with torch.no_grad():
            for i in range(len(years)):
                p, aux = forward(i)
                pieces.append(p.cpu().numpy())
                if test[i] and aux:
                    np.savez_compressed(
                        dest / f"attention_{years[i]}.npz",
                        **{k: v.cpu().numpy() for k, v in aux.items()},
                    )
        pred = np.stack(pieces)
    if not np.isfinite(pred).all():
        raise ValueError("预测包含非有限值")
    frame = pd.DataFrame(
        pred.reshape(-1, pred.shape[-1]),
        columns=["mean", "q10", "q50", "q90"][: pred.shape[-1]],
    )
    frame["year"] = np.repeat(years, y.shape[1])
    frame["county"] = np.tile(data["ids"], len(years))
    frame["actual"] = y.ravel()
    frame["split"] = np.repeat(
        np.select([train, valid], ["train", "valid"], default="test"), y.shape[1]
    )
    frame.to_csv(dest / "predictions.csv", index=False)
    e = frame.query("split=='test'").dropna(subset=["actual"])
    delta = e["mean"] - e.actual
    metrics = dict(
        model=dest.parent.name,
        seed=seed,
        n=len(e),
        rmse=np.sqrt(np.mean(delta**2)),
        mae=delta.abs().mean(),
        r2=1 - (delta**2).sum() / ((e.actual - e.actual.mean()) ** 2).sum(),
    )
    if "q10" in e:
        metrics.update(
            coverage80=e.actual.between(e.q10, e.q90).mean(),
            width80=(e.q90 - e.q10).mean(),
            best_epoch=at + 1,
        )
    pd.DataFrame([metrics]).to_csv(dest / "metrics.csv", index=False)
    print(pd.DataFrame([metrics]).to_string(index=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=Path("artifacts_daily"))
    parser.add_argument("--mode", choices=MODES + ["all"], default="proposed")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--epochs", type=int)
    parser.add_argument("--llm", action="store_true")
    args = parser.parse_args()
    modes = MODES if args.llm else [m for m in MODES if m != "proposed"]
    for name in modes if args.mode == "all" else [args.mode]:
        run(args.out, name, args.seed, args.epochs, args.llm)
