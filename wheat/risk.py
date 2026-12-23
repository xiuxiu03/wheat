"""第六章。训练期县趋势、相对减产、全局与局部空间统计。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def expected(y, years, ids, end):
    """至少八年采用县趋势，短序列收缩到州均值。限制超出训练期的外推幅度。"""
    fit = years <= end
    base = []
    for j, code in enumerate(ids):
        ok = fit & np.isfinite(y[:, j])
        state = np.array([s[:5] == code[:5] for s in ids])
        pool = np.nanmean(y[fit][:, state])
        if ok.sum() >= 8:
            hist = y[ok, j]
            trend = np.polyval(np.polyfit(years[ok] - end, hist, 1), years - end)
            ref = np.clip(trend, 0.7 * hist.mean(), 1.3 * hist.mean())
        else:
            ref = np.full(len(years), (y[ok, j].sum() + 5 * pool) / (ok.sum() + 5))
        base.append(ref)
    return np.array(base).T


def spatial(rate, adj, reps, rng):
    """行标准化等权 KNN。全局随机置换，局部固定中心县、无放回抽样。"""
    n, k = adj.shape
    if rate.std() < 1e-10:
        return np.nan, 1.0, np.zeros(n), np.ones(n), np.repeat("NS", n)
    z = (rate - rate.mean()) / rate.std()
    lag = z[adj].mean(1)
    local = z * lag
    global_i = local.mean()
    count = 0
    hits = np.zeros(n)
    for _ in range(reps):
        perm = rng.permutation(z)
        sim = np.mean(perm * perm[adj].mean(1))
        count += abs(sim + 1 / (n - 1)) >= abs(global_i + 1 / (n - 1))
        # 对每个中心县从其余 n-1 个节点中随机抽 k 个。
        picks = rng.choice(n - 1, k, replace=False)
        other = picks[None, :] + (picks[None, :] >= np.arange(n)[:, None])
        center = -z * z / (n - 1)
        hits += np.abs(z * z[other].mean(1) - center) >= np.abs(local - center)
    p = (hits + 1) / (reps + 1)
    order = p.argsort()
    q = np.empty(n)
    q[order] = np.minimum.accumulate((p[order] * n / np.arange(1, n + 1))[::-1])[
        ::-1
    ].clip(0, 1)
    group = np.select(
        [(z > 0) & (lag > 0), (z > 0) & (lag <= 0), (z <= 0) & (lag > 0)],
        ["HH", "HL", "LH"],
        default="LL",
    )
    return (
        global_i,
        (count + 1) / (reps + 1),
        local,
        q,
        np.where(q <= 0.05, group, "NS"),
    )


def analyze(dest):
    root = dest.parents[1]
    with np.load(root / "panel.npz") as f:
        d = dict(f)
    c = json.loads(str(d["config"]))
    years, ids = d["years"], d["ids"]
    ref = expected(d["y"], years, ids, c["train_end"])
    frame = pd.read_csv(dest / "predictions.csv")
    assert np.array_equal(frame.county, np.tile(ids, len(years)))
    assert np.array_equal(frame.year, np.repeat(years, len(ids)))
    frame["baseline"] = ref.ravel()
    test = frame[frame.split == "test"].copy()
    for field in ["actual", "mean"]:
        rate = 1 - test[field] / test.baseline
        test[field + "_loss"] = rate
        test[field + "_risk"] = np.where(
            rate.isna(), -1, np.digitize(rate, c["risk_limits"])
        )
    rng = np.random.default_rng(c["seed"])
    records = []
    for year, g in test.groupby("year"):
        i, p, local, q, groups = spatial(
            g.mean_loss.to_numpy(), d["idx"][:, 1:], c["permutations"], rng
        )
        records.append([year, i, p])
        test.loc[g.index, "local_i"] = local
        test.loc[g.index, "q_bh"] = q
        test.loc[g.index, "cluster"] = groups
    pd.DataFrame(records, columns=["year", "moran_i", "p"]).to_csv(
        dest / "moran.csv", index=False
    )
    test.to_csv(dest / "risk.csv", index=False)
    obs = test.query("actual_risk>=0")
    mat = pd.crosstab(obs.actual_risk, obs.mean_risk).reindex(
        index=range(3), columns=range(3), fill_value=0
    )
    mat.to_csv(dest / "confusion.csv")
    tp = np.diag(mat)
    stats = pd.DataFrame(
        {
            "support": mat.sum(1),
            "precision": tp / mat.sum(0).replace(0, np.nan),
            "recall": tp / mat.sum(1).replace(0, np.nan),
            "f1": 2 * tp / (mat.sum(0) + mat.sum(1)).replace(0, np.nan),
        }
    )
    stats.to_csv(dest / "risk_metrics.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("dest", type=Path)
    analyze(parser.parse_args().dest)
