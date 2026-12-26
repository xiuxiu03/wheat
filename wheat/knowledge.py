"""仅在显式开启时请求兼容的对话和嵌入接口。按指标生成、复核后嵌入，训练仅使用本地文件。"""
import warnings
import argparse
import hashlib
import json
import os
import urllib.request
from pathlib import Path

import numpy as np

from .prepare import NAMES

# sk-ws-H.XXPDRDI.GkXI.MEYCIQDhqpj91VwKeOVwOOchL5Gk9WZe85oCczM4z3gDUsqjAQIhALicwlxsYp8HhXqQNgMLRlE1_7o6A_6uqXO0TNThoUdW
def request(endpoint, body):
    base = os.environ["WHEAT_API_BASE"].rstrip("/")
    if not base.startswith("https://"):
        raise ValueError("请使用 HTTPS 服务地址")
    headers = {
        "Authorization": "Bearer " + os.environ["WHEAT_API_KEY"],
        "Content-Type": "application/json",
    }
    req = urllib.request.Request(
        base + "/" + endpoint, json.dumps(body).encode(), headers
    )
    with urllib.request.urlopen(req, timeout=90) as response:
        return json.load(response)


# 未确认量纲的字段沿用源数据，禁止模型补写推断单位。
INFO = [
    ("日最低气温", "Daily minimum temperature", "当日气温最低值", "温度"),
    ("日最高气温", "Daily maximum temperature", "当日气温最高值", "温度"),
    ("日平均气温", "Daily mean temperature", "一天的平均气温", "温度"),
    ("日降水量", "Precipitation", "当日累计降水量，并非根区有效供水", "供水"),
    ("太阳辐射", "Solar radiation", "日尺度入射太阳辐射", "辐射"),
    (
        "参考蒸散量",
        "Reference evapotranspiration",
        "参考表面日蒸散需求，并非实际蒸散",
        "蒸散需求",
    ),
    (
        "水汽压亏缺",
        "Vapor pressure deficit",
        "饱和水汽压与实际水汽压之差",
        "大气干燥度",
    ),
    ("气候水分平衡", "Climatic water balance", "日降水与参考蒸散之差", "水分收支"),
    ("表层土壤水分", "Surface soil moisture", "近地表土层含水状况", "土壤水分"),
    ("根区土壤水分", "Root zone soil moisture", "根区土层含水状况", "土壤水分"),
    (
        "土壤有效持水量",
        "Available water capacity",
        "土壤储存植物可利用水的能力，并非实时含水量",
        "土壤属性",
    ),
    ("土壤容重", "Soil bulk density", "单位原状土体积对应的干土质量", "土壤属性"),
    (
        "土壤排水等级",
        "Soil drainage class",
        "土壤排水特征类别，类别编码不代表等距数值",
        "土壤属性",
    ),
]
CODES = NAMES[:10] + ["awc", "bulk_density", "drainage_class"]
FIELDS = "semantic_meaning physiological_mechanism phenological_sensitivity nonlinear_stress_response environmental_interaction temporal_lag_effect yield_formation_mechanism".split()


def messages(i):
    system, user = (
        Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("prompt.txt")
        .read_text(encoding="utf8")
        .split("\n---\n")
    )
    cn, en, meaning, category = INFO[i]
    meta = dict(
        variable_code=CODES[i],
        name_cn=cn,
        name_en=en,
        variable_definition=meaning,
        variable_unit="无量纲类别" if i == 12 else "原表未标明，勿猜测",
        temporal_resolution="逐日" if i < 10 else "静态",
        variable_category=category,
    )
    return [
        dict(role="system", content=system),
        dict(
            role="user",
            content=user.format(
                metadata=json.dumps(meta, ensure_ascii=False),
                names="、".join(row[0] for row in INFO),
            ),
        ),
    ]


def validate(i, note):
    if (
        set(note) != set(FIELDS + ["variable_code", "variable_name"])
        or note["variable_code"] != CODES[i]
        or note["variable_name"] != INFO[i][0]
    ):
        raise ValueError(CODES[i] + " 字段或名称不匹配")
        parts = [note[f] for f in FIELDS]

        # 空文本或非字符串仍然阻止后续处理。
        if any(not isinstance(v, str) or not v.strip() for v in parts):
            raise ValueError(CODES[i] + " 知识字段必须为非空文本")
    
        # 字数是写作建议，偏差只作提醒。
        if (
            any(not 60 <= len(v.strip()) <= 120 for v in parts)
            or sum(map(len, parts)) > 800
        ):
            warnings.warn(
                CODES[i] + " 文本长度偏离提示词建议，请复核内容",
                UserWarning,
            )
    result = "\n".join([INFO[i][0], *parts])
    if any(
        term in result.lower() for term in ("ndvi", "fpar", "遥感", "卫星", "植被指数")
    ):
        raise ValueError("知识内容含遥感信息")
    return result


def signature():
    return hashlib.sha256(
        json.dumps([messages(i) for i in range(13)]).encode()
    ).hexdigest()


def build(root, stage):
    folder = root / "knowledge" / signature()
    folder.mkdir(parents=True, exist_ok=True)
    texts = []
    for i, code in enumerate(CODES):
        path = folder / (code + ".json")
        if stage == "generate" and not path.exists():
            body = dict(
                model=os.environ["WHEAT_CHAT_MODEL"],
                messages=messages(i),
                temperature=0,
                enable_thinking=False,
                response_format={"type": "json_object"},
            )
            note = json.loads(
                request("chat/completions", body)["choices"][0]["message"]["content"]
            )
            path.write_text(
                json.dumps(dict(request=body, note=note), ensure_ascii=False, indent=2),
                encoding="utf8",
            )
        if stage == "embed":
            entry = json.loads(path.read_text(encoding="utf8"))
            if entry["request"]["messages"] != messages(i):
                raise ValueError(code + " 提示词版本不符")
            texts.append(validate(i, entry["note"]))
    print(folder)
    if stage == "embed":
        model = os.environ["WHEAT_EMBED_MODEL"]
        embeddings = []
        for start in range(0, len(texts), 10):
            batch = texts[start : start + 10]
            response = request(
                "embeddings",
                dict(
                    model=model,
                    input=batch,
                    encoding_format="float",
                ),
            )
            # 每批响应的 index 都从 0 开始。
            rows = sorted(response["data"], key=lambda r: r["index"])
            # 检查该批是否遗漏或重复。
            if [r["index"] for r in rows] != list(range(len(batch))):
                raise ValueError(
                    f"第 {start // 10 + 1} 批嵌入响应缺失或重复"
                )
            # 先批内排序，再按批次追加，保持原指标顺序。
            embeddings.extend(r["embedding"] for r in rows)
        matrix = normalize(embeddings)
        np.savez_compressed(
            root / "knowledge.npz",
            codes=CODES,
            matrix=matrix,
            model=model,
            texts=texts,
            signature=signature(),
        )


def normalize(values):
    k = np.asarray(values, dtype=np.float32)
    if (
        k.ndim != 2
        or k.shape[0] != 13
        or not np.isfinite(k).all()
        or (np.linalg.norm(k, axis=1) < 1e-8).any()
    ):
        raise ValueError("知识向量无效")
    return k / np.linalg.norm(k, axis=1, keepdims=True)


def vectors(root, data=None):
    with np.load(root / "knowledge.npz") as f:
        if f["codes"].tolist() != CODES or str(f["signature"]) != signature():
            raise ValueError("知识库版本不符，请重新生成并复核")
        return normalize(f["matrix"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage", choices=["generate", "embed"])
    parser.add_argument("--out", type=Path, default=Path("artifacts_daily"))
    args = parser.parse_args()
    build(args.out, args.stage)
