"""生成论文用测试集对比、误差、分位区间、注意力及风险图。"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


def attention_grid(a, name):
    days = a["days"]
    dates = a[name + "_days"]
    weights = a[name + "_attention"].mean(1)
    grid = np.zeros((367, 367))
    np.add.at(grid, (days[:, :, None], dates[:, None, :]), weights)
    counts = np.bincount(days[weights.sum(-1) > 0], minlength=367)
    grid /= counts.clip(1)[:, None]
    lo, hi = days[days > 0].min(), days.max()
    return grid, lo, hi


def report(dest):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    root = dest.parents[1]

    def save(name):
        plt.tight_layout()
        for ext in ["png", "pdf"]:
            plt.savefig(dest / f"{name}.{ext}", dpi=350, bbox_inches="tight")
        plt.close()

    table = pd.concat([pd.read_csv(f) for f in root.glob("*/*/metrics.csv")])
    table.to_csv(root / "scores.csv", index=False)
    summary = table.groupby("model")[["rmse", "mae", "r2"]].agg(["mean", "std"])
    summary.to_csv(root / "summary.csv")
    summary["rmse"]["mean"].sort_values().plot.barh(
        color="#266577", xlabel="Test RMSE (t/ha)"
    )
    save("comparison")
    d = pd.read_csv(dest / "risk.csv")
    obs = d.dropna(subset=["actual"]).sort_values("actual")
    plt.scatter(obs.actual, obs["mean"], s=6, alpha=0.45, color="#246678")
    top = obs[["actual", "mean"]].max().max()
    plt.plot([0, top], [0, top], "k--")
    plt.xlabel("Observed (t/ha)")
    plt.ylabel("Predicted (t/ha)")
    save("observed")
    if "q10" in obs:
        sample = obs.iloc[:: max(1, len(obs) // 80)]
        x = np.arange(len(sample))
        plt.fill_between(x, sample.q10.to_numpy(), sample.q90.to_numpy(), alpha=0.25)
        plt.scatter(x, sample.actual, s=9, c="#993e21", label="Observed")
        plt.plot(x, sample.q50, label="Median")
        plt.legend()
        plt.xlabel("Sample rank by observed yield")
        plt.ylabel("Yield (t/ha)")
        save("interval")
    for path in dest.glob("attention_*.npz"):
        with np.load(path) as a:
            for name in ("ndvi", "fpar"):
                grid, lo, hi = attention_grid(a, name)
                plt.imshow(
                    grid[lo : hi + 1, lo : hi + 1],
                    extent=(lo - 0.5, hi + 0.5, lo - 0.5, hi + 0.5),
                    origin="lower",
                    cmap="viridis",
                )
                plt.colorbar(label="Mean attention")
                plt.xlabel(name.upper() + " availability (day of year)")
                plt.ylabel("Environment (day of year)")
                save(path.stem + "_" + name)
    latest = d[d.year == d.year.max()].merge(
        pd.read_csv(root / "counties.csv"), left_on="county", right_on="adm_id"
    )
    for level, label, color in [
        (0, "Low", "#19786b"),
        (1, "Medium", "#e0a32d"),
        (2, "High", "#af392d"),
    ]:
        g = latest[latest.mean_risk == level]
        plt.scatter(g.longitude, g.latitude, c=color, s=10, label=label)
    plt.legend()
    plt.xlabel("Longitude")
    plt.ylabel("Latitude")
    plt.title(f"County centroids | {latest.year.max()}")
    save("risk_centroids")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("dest", type=Path)
    report(p.parse_args().dest)
