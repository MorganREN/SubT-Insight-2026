"""划分清单的规则测试。运行: python -m unittest tests.test_split_manifest"""
import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data_tools"))
from split_manifest import CLASSES, build_manifest, check_disjoint, stratified_group_split

CFG = {"seed": 1, "ratios": {"train": 0.7, "dev": 0.1, "eval": 0.2},
       "exclude": {}, "keep_override": {}, "pending": {}, "same_scene_pairs": []}


def ledger(rows):
    """rows: (编号, 照片组, 场景组, 病害集合[, 宽, 高])"""
    out = []
    for sid, photo, scene, classes, *size in rows:
        w, h = size or (1000, 1000)
        out.append({"source_id": sid, "file": f"{sid}.jpg", "file_sha256": f"f{sid}", "json_sha256": f"j{sid}",
                    "pixel_sha256": f"p{sid}", "width": w, "height": h, "photo_group": photo, "scene_group": scene,
                    "n_class": len(classes), "multi": len(classes) > 1,
                    "mixed": "crack" in classes and len(classes) > 1,
                    **{f"poly_{c}": int(c in classes) for c in CLASSES}})
    return pd.DataFrame(out)


def many(n=200):
    return [(f"S{i}", f"S{i}", f"S{i - i % 3 if i % 5 == 0 else i}", {CLASSES[i % 6]}) for i in range(n)]


class SelectCopies(unittest.TestCase):
    def kept(self, rows, **cfg):
        m = build_manifest(ledger(rows), {**CFG, **cfg})
        return m[m.status == "use"].index.tolist()

    def test_richer_annotation_wins_over_prefix_and_size(self):
        rows = [("L1", "A", "A", {"leakageB"}, 2000, 2000), ("EL2", "A", "A", {"crack", "leakageB"})]
        self.assertEqual(self.kept(rows), ["EL2"])

    def test_tie_prefers_non_e_then_larger(self):
        rows = [("EL1", "A", "A", {"crack"}, 3000, 3000), ("L2", "A", "A", {"crack"}),
                ("L3", "A", "A", {"crack"}, 2000, 2000)]
        self.assertEqual(self.kept(rows), ["L3"])

    def test_override_exclude_and_size_rule(self):
        rows = [("C1", "A", "A", {"crack"}), ("C2", "A", "A", {"crack"}),
                ("C3", "C3", "C3", {"crack"}), ("C4", "C4", "C4", {"crack"}, 192, 188)]
        self.assertEqual(self.kept(rows, keep_override={"A": "C2"}, exclude={"C3": "错标"}), ["C2"])


class Split(unittest.TestCase):
    def test_same_scene_pairs_stay_together(self):
        for seed in range(20):
            m = build_manifest(ledger(many()), {**CFG, "seed": seed, "same_scene_pairs": [["S7", "S8"], ["S8", "S11"]]})
            check_disjoint(m)
            self.assertEqual(m.loc[["S7", "S8", "S11"], "split"].nunique(), 1)

    def test_repeatable_and_ignores_row_order(self):
        a = build_manifest(ledger(many()), CFG)
        b = build_manifest(ledger(many()[::-1]), CFG)
        pd.testing.assert_frame_equal(a, b)

    def test_conflict_choice_does_not_move_split(self):
        rows = many() + [("X1", "X1", "X1", {"leakageB"}), ("X2", "X1", "X1", {"leakageG"})]
        a = build_manifest(ledger(rows), {**CFG, "keep_override": {"X1": "X1"}})
        b = build_manifest(ledger(rows), {**CFG, "keep_override": {"X1": "X2"}})
        self.assertEqual(a.loc["X1", "split"], b.loc["X2", "split"])
        others = a.index.difference(["X1", "X2"])
        pd.testing.assert_series_equal(a.split[others], b.split[others])

    def test_ratio_and_rare_label(self):
        labels = {f"g{i}": {"rare", "common"} if i < 20 else {"common"} for i in range(400)}
        split = pd.Series(stratified_group_split(labels, dict.fromkeys(labels, 1), CFG["ratios"], 3))
        self.assertEqual(split.value_counts().to_dict(), {"train": 280, "eval": 80, "dev": 40})
        rare = split[[f"g{i}" for i in range(20)]].value_counts().to_dict()
        self.assertEqual(rare, {"train": 14, "eval": 4, "dev": 2})

    def test_disjoint_check_rejects_leak(self):
        m = build_manifest(ledger(many()), CFG)
        m.loc["S1", "scene_group"] = m.loc[m.split != m.loc["S1", "split"], "scene_group"].iloc[0]
        with self.assertRaises(ValueError):
            check_disjoint(m)


if __name__ == "__main__":
    unittest.main()
