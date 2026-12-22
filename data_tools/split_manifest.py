"""
split_manifest.py

由来源台账和裁决配置生成唯一的 train/dev/eval 源图清单。只读输入，不移动或删除图像。

规则:
    1. 尺寸不合格或配置中点名的图先剔除（不使用模糊阈值）
    2. 同一照片只留一份：病害种类多者优先，其次非 E* 前缀、分辨率高者、编号小者
    3. 同一场景（含配置中的存疑对）整组进入同一集合
    4. 按组做多标签迭代分层。分层标签取照片全部副本的并集，
       因此标注冲突如何裁决不会改变划分

运行方式:
    python data_tools/split_manifest.py --ledger <source_ledger.csv> --config <split_config.json> --output <manifest.csv>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dataset_convert_raw import MAX_ASPECT, MIN_PIXELS, _assign_group

CLASSES = ["crack", "leakageB", "leakageW", "leakageG", "falloff", "segdamage"]
STRATA = CLASSES + ["multi", "mixed"]


def merge_scenes(scene: pd.Series, pairs: list[list[str]]) -> pd.Series:
    """把配置中的存疑图对并入同一场景，组名取较小编号。"""
    scene = scene.copy()
    for a, b in pairs:
        keep, drop = sorted((scene[a], scene[b]))
        scene[scene == drop] = keep
    return scene


def select_copies(df: pd.DataFrame, exclude: dict[str, str], override: dict[str, str]) -> pd.DataFrame:
    """每张照片选一份，写入 status / reason / kept_id。"""
    df = df.copy()
    small = df.width * df.height < MIN_PIXELS
    aspect = df[["width", "height"]].max(axis=1) / df[["width", "height"]].min(axis=1)
    reason = pd.Series("", index=df.index)
    reason[aspect > MAX_ASPECT] = "宽高比异常"
    reason[small] = "像素量过小"
    for sid, why in exclude.items():
        reason[sid] = why

    rank = df[reason == ""].assign(
        forced=lambda x: x.index != x.photo_group.map(override),
        is_e=lambda x: x.index.str.startswith("E"),
        neg_class=lambda x: -x.n_class, neg_area=lambda x: -x.width * x.height, sid=lambda x: x.index,
    ).sort_values(["forced", "neg_class", "is_e", "neg_area", "sid"])
    kept = rank.drop_duplicates("photo_group").set_index("photo_group").sid

    df["kept_id"] = df.photo_group.map(kept).fillna("")
    df["status"] = ["use" if s == k else "drop" for s, k in zip(df.index, df.kept_id)]
    duplicate = (df.status == "drop") & (reason == "")
    df["reason"] = reason.mask(duplicate, "同一照片，保留 " + df.kept_id)
    return df


def stratified_group_split(labels: dict[str, set[str]], sizes: dict[str, int],
                           ratios: dict[str, float], seed: int) -> dict[str, str]:
    """迭代分层：先分最稀有标签的组，每组进入该标签缺口最大的集合。

    组内顺序随机，不按大小排序，否则多照片场景会全部落入训练集。
    """
    rng = random.Random(seed)
    left = sorted(labels)
    rng.shuffle(left)
    names = sorted(set().union(*labels.values()))
    total = {l: sum(l in labels[g] for g in left) for l in names}
    want = {s: {l: r * total[l] for l in names} for s, r in ratios.items()}
    room = {s: r * sum(sizes.values()) for s, r in ratios.items()}

    result: dict[str, str] = {}
    while left:
        count = {l: sum(l in labels[g] for g in left) for l in names}
        label = min((l for l in names if count[l]), key=lambda l: (count[l], l))
        for g in [g for g in left if label in labels[g]]:
            s = max(ratios, key=lambda s: (want[s][label], room[s], rng.random()))
            result[g] = s
            room[s] -= sizes[g]
            for l in labels[g]:
                want[s][l] -= 1
        left = [g for g in left if g not in result]
    return result


def build_manifest(ledger: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    df = ledger.set_index("source_id")
    df["scene_group"] = merge_scenes(df.scene_group, cfg["same_scene_pairs"])
    df["tier"] = [_assign_group(w * h) for w, h in zip(df.width, df.height)]
    has = df[[f"poly_{c}" for c in CLASSES]].gt(0).set_axis(CLASSES, axis=1)
    df["classes"] = has.apply(lambda r: "+".join(c for c in CLASSES if r[c]), axis=1)
    df = select_copies(df, cfg["exclude"], cfg["keep_override"])
    df["pending"] = df.photo_group.map(cfg["pending"]).fillna("")

    union = has[~df.index.isin(cfg["exclude"])].assign(photo=df.photo_group).groupby("photo").any()
    union["multi"] = union[CLASSES].sum(axis=1) >= 2
    union["mixed"] = union.crack & union[CLASSES[1:]].any(axis=1)
    used = df[df.status == "use"]
    labels: dict[str, set[str]] = {}
    for sid, row in used.iterrows():
        tags = {l for l in STRATA if union.at[row.photo_group, l]} | {f"tier_{row.tier}"}
        labels.setdefault(row.scene_group, set()).update(tags)
    split = stratified_group_split(labels, used.scene_group.value_counts().to_dict(), cfg["ratios"], cfg["seed"])
    df["split"] = df.scene_group.map(split).where(df.status == "use", "")

    columns = ["file", "file_sha256", "json_sha256", "pixel_sha256", "width", "height", "tier", "classes", "n_class",
               "multi", "mixed", "photo_group", "scene_group", "status", "kept_id", "reason", "pending", "split"]
    return df[columns].sort_index()


def check_disjoint(manifest: pd.DataFrame) -> None:
    """任何照片、场景、文件或像素哈希跨集合即报错。"""
    used = manifest[manifest.status == "use"]
    for key in ("photo_group", "scene_group", "file_sha256", "json_sha256", "pixel_sha256"):
        crossing = used.groupby(key).split.nunique()
        if (crossing > 1).any():
            raise ValueError(f"{key} 跨集合: {crossing[crossing > 1].index.tolist()[:5]}")
    if used.photo_group.duplicated().any():
        raise ValueError("同一照片保留了多份")


def support_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """各集合的照片数与场景数，写作 照片/场景。"""
    used = manifest[manifest.status == "use"]
    masks = {"合计": used.split.ne("")}
    masks.update({c: used.classes.str.split("+").apply(lambda x, c=c: c in x) for c in CLASSES})
    masks.update({"多类": used.multi, "跨形态": used.mixed, "单类": used.n_class == 1})
    masks.update({t: used.tier == t for t in ("tiny", "mobile", "dslr", "highres")})
    rows = {name: used[m].groupby("split").agg(p=("photo_group", "nunique"), s=("scene_group", "nunique"))
            for name, m in masks.items()}
    return pd.DataFrame({n: (r.p.astype(str) + "/" + r.s.astype(str)) for n, r in rows.items()}).fillna("0/0").T


def main() -> None:
    parser = argparse.ArgumentParser(description="生成 train/dev/eval 源图清单")
    parser.add_argument("--ledger", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    digest = hashlib.sha256(args.ledger.read_bytes()).hexdigest()
    if digest != cfg["ledger_sha256"]:
        raise ValueError(f"台账校验值不符: {digest}")
    manifest = build_manifest(pd.read_csv(args.ledger), cfg)
    check_disjoint(manifest)
    with open(args.output, "x", encoding="utf-8", newline="") as f:  # 已存在则拒绝覆盖
        manifest.to_csv(f)
    print(manifest.status.value_counts().to_dict(), manifest.reason.str.split("，").str[0].value_counts().to_dict())
    print(support_table(manifest).to_string())
    print("sha256", hashlib.sha256(args.output.read_bytes()).hexdigest())


if __name__ == "__main__":
    main()
