"""按同一预报日构建年度县面板。观测可用性与产量标签分别记录。"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

FIELDS = {
    "meteo": ["tmin", "tmax", "tavg", "prec", "rad", "et0", "vpd", "cwb"],
    "soil_moisture": ["ssm", "rsm"],
    "ndvi": ["ndvi"],
    "fpar": ["fpar"],
}
NAMES = sum(FIELDS.values(), [])
YEARS = np.arange(2004, 2024)


def neighbors(coords, k):
    """球面距离，首列保留自身，后续为最近 k 个其他县。"""
    lat, lon = np.radians(coords).T
    a = (
        np.sin((lat[:, None] - lat) / 2) ** 2
        + np.cos(lat[:, None]) * np.cos(lat) * np.sin((lon[:, None] - lon) / 2) ** 2
    )
    km = 12742 * np.arcsin(np.sqrt(a.clip(0, 1)))
    np.fill_diagonal(km, -1)
    idx = km.argsort(axis=1)[:, : k + 1]
    return idx, np.take_along_axis(km, idx, axis=1).clip(0)


def standardize(x, train):
    """只利用训练年全部日期的观测。缺测填训练均值，并额外保留观测掩码。"""
    mu, sd = np.nanmean(x[train], axis=(0, 1, 2)), np.nanstd(x[train], axis=(0, 1, 2))
    if not np.isfinite(mu).all():
        raise ValueError("训练期存在全程无观测的变量")
    return np.nan_to_num((x - mu) / np.maximum(sd, 1e-6)), mu, sd


def prepare(root, out, cfg):
    out.mkdir(parents=True, exist_ok=True)

    def read(name):
        frame = pd.read_csv(root / f"{name}_wheat_US_filtered.csv")
        if not frame.crop_name.isin(["wheat", "winter_wheat"]).all():
            raise ValueError(name)
        return frame

    static = pd.concat(
        [
            read(n).set_index("adm_id", verify_integrity=True).drop(columns="crop_name")
            for n in ["crop_calendar", "location", "soil", "crop_mask"]
        ],
        axis=1,
        join="inner",
    ).sort_index()
    if static.isna().any().any() or (static.eos <= static.sos).any():
        raise ValueError("请核验静态字段与跨年作物历")
    ids = static.index
    shape = (len(YEARS), len(ids))
    train = YEARS <= cfg["train_end"]
    start = np.ceil(static.sos.to_numpy()).astype(int)
    end = np.minimum(
        np.floor(static.eos.to_numpy()).astype(int),
        np.array([pd.Timestamp(f"{y}-{cfg['cutoff']}").dayofyear for y in YEARS])[
            :, None
        ],
    )
    width = end - start + 1
    t = int(width.max())
    days = start[None, :, None] + np.arange(t)
    days = np.where(days <= end[..., None], days, 0).astype("int16")
    if width.min() < 1:
        raise ValueError("预测日过早，无法覆盖全部县")
    blocks = []
    for name, cols in FIELDS.items():
        d = read(name)
        if d.duplicated(["adm_id", "date"]).any():
            raise ValueError(f"{name} 县日重复")
        date = pd.to_datetime(d.date, format="%Y%m%d")
        year = date.dt.year.to_numpy() - YEARS[0]
        county = ids.get_indexer(d.adm_id)
        day = date.dt.dayofyear.to_numpy()
        # 对合成产品按周期末可用处理，防止预测日前的时间戳包含未来观测。
        available = day.copy()
        if name == "ndvi":
            available = day + 7
        if name == "fpar":
            available = day + np.where(date.dt.day == 21, date.dt.days_in_month - 21, 9)
        valid = (county >= 0) & (year >= 0) & (year < len(YEARS))
        j = np.flatnonzero(valid)
        j = j[
            (available[j] >= start[county[j]])
            & (available[j] <= end[year[j], county[j]])
        ]
        a, b = year[j], county[j]
        offset = available[j] - start[b]
        arr = np.full((*shape, t, len(cols)), np.nan, dtype=np.float32)
        if (
            name in ("ndvi", "fpar")
            and pd.DataFrame(dict(a=a, b=b, t=offset)).duplicated().any()
        ):
            raise ValueError("合成数据可用日重复")
        arr[a, b, offset] = d[cols].to_numpy(dtype=np.float32)[j]
        blocks.append(arr)
        print(name, "records", len(j), flush=True)
    raw = np.concatenate(blocks, axis=-1)
    seen = np.isfinite(raw)
    x, mu, sd = standardize(raw, train)
    labels = read("yield")
    labels = labels[~labels.adm_id.str.endswith("-998")]
    panel = labels.pivot(
        index="harvest_year", columns="adm_id", values="yield"
    ).reindex(index=YEARS, columns=ids)
    y = panel.to_numpy(float, copy=True)
    labels[(labels["yield"] <= 0) | ~labels.adm_id.isin(ids)].to_csv(
        out / "review.csv", index=False
    )
    y[y <= 0] = np.nan
    if np.isfinite(y).sum() != (labels["yield"].gt(0) & labels.adm_id.isin(ids)).sum():
        raise ValueError("产量年份超出范围")
    # 无标签县可提供同期环境信息，绝不将邻县产量输入网络。
    if not seen[:, :, :, :8].any(axis=(2, 3)).all():
        raise ValueError("部分节点无气象记录")
    s = pd.get_dummies(
        static[
            [
                "awc",
                "bulk_density",
                "drainage_class",
                "crop_area",
                "crop_area_percentage",
            ]
        ],
        columns=["drainage_class"],
        dtype=float,
    )
    s[["crop_area"]] = np.log1p(s[["crop_area"]])
    z = s.to_numpy(float)
    fit = z[np.isfinite(y[train]).any(0)]
    z = (z - fit.mean(0)) / fit.std(0).clip(1e-6)
    idx, dist = neighbors(
        static[["latitude", "longitude"]].to_numpy(), cfg["neighbors"]
    )
    audit = pd.DataFrame(
        {
            "year": np.repeat(YEARS, len(ids)),
            "county": np.tile(ids, len(YEARS)),
            "label": np.isfinite(y).ravel(),
            "ndvi_observations": seen[..., 10].sum(2).ravel(),
            "fpar_observations": seen[..., 11].sum(2).ravel(),
            "days": width.ravel(),
            "water_observations": seen[..., 8].sum(2).ravel(),
            "zero_area": np.tile(static.crop_area.eq(0), len(YEARS)),
        }
    )
    audit.to_csv(out / "coverage.csv", index=False)
    static.to_csv(out / "counties.csv")
    np.savez_compressed(
        out / "panel.npz",
        x=x,
        seen=seen,
        y=y,
        years=YEARS,
        ids=ids.to_numpy(str),
        static=z.astype("f"),
        idx=idx,
        km=dist.astype("f"),
        days=days,
        mu=mu,
        sd=sd,
        raw=raw,
        static_names=s.columns.to_numpy(str),
        config=json.dumps(cfg),
    )
    print(
        "nodes, labels, sparse NDVI (<4 observed observations with label)",
        len(ids),
        audit.label.sum(),
        (audit.label & audit.ndvi_observations.lt(4)).sum(),
    )
    print(audit.groupby("year").label.sum())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--out", type=Path, default=Path("artifacts_daily"))
    parser.add_argument("--config", type=Path, default=Path("settings.json"))
    args = parser.parse_args()
    prepare(args.data, args.out, json.loads(args.config.read_text()))
