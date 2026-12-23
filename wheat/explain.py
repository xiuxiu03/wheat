"""用积分梯度解释各县自身动态特征。邻县、静态量与缺测标记保持不变。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .model import Forecast
from .prepare import NAMES
from .train import inputs


def explain(dest, steps):
    root = dest.parents[1]
    with np.load(root / "panel.npz") as f:
        d = dict(f)
    cfg = json.loads(str(d["config"]))
    mode = dest.parent.name.removesuffix("_knowledge")
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.set_num_threads(2)
    b = inputs(d, device)
    k = None
    if dest.parent.name.endswith("_knowledge"):
        k = torch.tensor(
            np.load(dest / "knowledge_used.npy"), device=device, dtype=torch.float32
        )
    net = Forecast(cfg, b["static"].shape[1], mode, 0 if k is None else k.size(1)).to(
        device
    )
    net.load_state_dict(
        torch.load(dest / "weights.pt", map_location=device, weights_only=True)
    )
    net.eval()
    # 每个局部图只解释中心县。单层空间传播保证与全图中心输出一致。
    rows = []
    with torch.backends.cudnn.flags(enabled=False):
        for i in np.flatnonzero(d["years"] > cfg["valid_end"]):
            idx = b["idx"]
            n, h = idx.shape
            # 将每个县的邻域复制到独立子图，避免邻县梯度混入。
            for start in range(0, n, 32):
                group = idx[start : start + 32]
                m = len(group)
                nodes = group.flatten()
                center = torch.arange(m, device=device) * h
                edges = (
                    torch.arange(m * h, device=device)
                    .reshape(m, h)
                    .repeat_interleave(h, 0)
                )
                km = b["km"][group[:, 0]].repeat_interleave(h, 0)
                observed = b["x"][i, nodes]
                x = observed[center]

                def score(z):
                    values = observed.index_copy(0, center, z)
                    return net(
                        values,
                        b["seen"][i, nodes],
                        b["static"][nodes],
                        edges,
                        km,
                        b["days"][i, nodes],
                        k,
                    )[0][center, 0]

                grad = torch.zeros_like(x)
                for j in range(steps):
                    z = (x * ((j + 0.5) / steps)).requires_grad_()
                    grad += torch.autograd.grad(score(z).sum(), z)[0]
                attribution = x * grad / steps
                with torch.no_grad():
                    residual = (
                        score(x) - score(torch.zeros_like(x)) - attribution.sum((1, 2))
                    )
                for code, values, error in zip(
                    d["ids"][start : start + m],
                    attribution.cpu().numpy(),
                    residual.cpu().numpy(),
                ):
                    rows.append([d["years"][i], code, error, *values.sum(0)])
    pd.DataFrame(rows, columns=["year", "county", "integration_error", *NAMES]).to_csv(
        dest / "attribution.csv", index=False
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    parser.add_argument("--steps", type=int, default=32)
    args = parser.parse_args()
    explain(args.dest, args.steps)
