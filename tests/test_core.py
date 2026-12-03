"""Tests of the functions that can be used with other data.

Run from the repository folder with

    python -m unittest discover tests
"""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.splits import assign_block_splits  # noqa: E402
from src.severity import compute_severity  # noqa: E402
from src.thresholds import balanced_accuracy_at, choose_threshold, reset_threshold  # noqa: E402
from src.xai.metrics import boxes_to_mask, saliency_metrics  # noqa: E402

CONFIG = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))


class ThresholdTests(unittest.TestCase):
    def test_separable_sample(self):
        y = np.array([0, 0, 1, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(choose_threshold(y, p), 0.25)
        ba = balanced_accuracy_at(y, p, np.array([0.5, 0.25]))
        self.assertAlmostEqual(ba[0], 0.5)
        self.assertAlmostEqual(ba[1], 1.0)

    def test_tied_thresholds_give_their_median(self):
        y = np.array([0, 1, 0, 1])
        p = np.array([0.1, 0.2, 0.3, 0.4])
        # the midpoints 0.15 and 0.35 both reach 0.75; the rule returns their
        # median, 0.25, which lies between them
        self.assertAlmostEqual(choose_threshold(y, p), 0.25)

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            reset_threshold([1, 1, 1], [0.2, 0.5, 0.9])
        with self.assertRaises(ValueError):
            reset_threshold([0, 2], [0.2, 0.5])
        with self.assertRaises(ValueError):
            reset_threshold([0, 1], [0.2, 1.5])
        with self.assertRaises(ValueError):
            reset_threshold([0, 1, 1], [0.2, 0.5])
        self.assertAlmostEqual(reset_threshold([0, 1], [0.2, 0.8]), 0.5)


class SplitTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for job in ("A", "B"):
            for counter in range(400):
                rows.append({"job": job, "counter": counter, "label": int(counter % 100 < 45)})
        self.table = pd.DataFrame(rows)
        self.buffer = 3
        self.result = assign_block_splits(self.table, block_size=40, buffer=self.buffer,
                                          label_col="label", n_trials=50)

    def test_every_set_is_present(self):
        self.assertEqual(len(self.result), len(self.table))
        self.assertTrue({"train", "val", "test"} <= set(self.result["split"]))
        self.assertTrue(set(self.result["split"]) <= {"train", "val", "test", "buffer"})

    def test_a_block_belongs_to_one_set(self):
        kept = self.result[self.result["split"] != "buffer"]
        self.assertTrue((kept.groupby("block_id")["split"].nunique() == 1).all())

    def test_buffers_separate_the_sets(self):
        for _, job in self.result.groupby("job"):
            job = job.sort_values("counter")
            kept = job[job["split"] != "buffer"]
            counters = kept["counter"].to_numpy()
            splits = kept["split"].to_numpy()
            for i in range(len(kept) - 1):
                if splits[i] != splits[i + 1]:
                    self.assertGreaterEqual(counters[i + 1] - counters[i] - 1, 2 * self.buffer)

    def test_same_input_gives_same_split(self):
        again = assign_block_splits(self.table, block_size=40, buffer=self.buffer,
                                    label_col="label", n_trials=50)
        self.assertTrue((again["split"] == self.result["split"]).all())

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            assign_block_splits(self.table.drop(columns=["label"]), label_col="label")
        with self.assertRaises(ValueError):
            assign_block_splits(self.table.assign(label=2), label_col="label")
        with self.assertRaises(ValueError):
            assign_block_splits(self.table, label_col="label", fractions=(0.5, 0.2, 0.2))

    def test_jobs_with_too_few_blocks_are_rejected(self):
        short = self.table[self.table["counter"] < 60]
        with self.assertRaises(ValueError):
            assign_block_splits(short, block_size=40, buffer=self.buffer, label_col="label", n_trials=10)

    def test_distributed_index_gives_the_primary_split(self):
        path = REPO / "data" / "processed" / "index.csv"
        if not path.is_file():
            self.skipTest("layer index not present")
        index = pd.read_csv(path)
        settings = CONFIG["splits"]
        result = assign_block_splits(
            index.drop(columns=["block_id", "split"]), block_size=settings["block_size"],
            fractions=tuple(settings["fractions"]), buffer=settings["buffer_layers"],
            seed=settings["seed"], label_col="label_any", n_trials=500)
        self.assertTrue((result["split"].to_numpy() == index["split"].to_numpy()).all())
        self.assertTrue((result["block_id"].to_numpy() == index["block_id"].to_numpy()).all())


class SeverityTests(unittest.TestCase):
    def test_formula(self):
        sev = CONFIG["severity"]
        cap_area, cap_largest = sev["caps"]["total_area_frac"], sev["caps"]["largest_area_frac"]
        base = {"job": "A", "pb_file": "pb", "ot_file": "ot", "split": "train", "block_id": "A:00",
                "paired": True}
        layers = pd.DataFrame([
            {**base, "counter": 1, "label_any": 0, "pb_total_frac": 0.0, "ot_total_frac": 0.0,
             "pb_largest_frac": 0.0, "ot_largest_frac": 0.0, "pb_n_boxes": 0, "ot_n_boxes": 0,
             "pb_defect": False, "ot_defect": False},
            {**base, "counter": 2, "label_any": 1, "pb_total_frac": 0.5 * cap_area,
             "ot_total_frac": 0.1 * cap_area, "pb_largest_frac": 2.0 * cap_largest,
             "ot_largest_frac": 0.0, "pb_n_boxes": 2, "ot_n_boxes": 2,
             "pb_defect": True, "ot_defect": True},
        ])
        out = compute_severity(layers, CONFIG)
        w = sev["weights"]
        expected = 100.0 * (w["total_area"] * 0.5 + w["largest_area"] * 1.0
                            + w["count"] * (1.0 - math.exp(-4.0 / sev["count_scale"]))
                            + w["agreement"] * 1.0)
        self.assertEqual(out["severity"].iloc[0], 0.0)
        self.assertAlmostEqual(out["severity"].iloc[1], round(expected, 3))


class SaliencyTests(unittest.TestCase):
    def setUp(self):
        self.mask = boxes_to_mask([(0, 0, 50, 100)], (100, 100), (8, 8))

    def test_mask(self):
        self.assertEqual(int(self.mask.sum()), 32)
        self.assertTrue(self.mask[:, :4].all())

    def test_uniform_map(self):
        m = saliency_metrics(np.ones((8, 8)), self.mask)
        self.assertAlmostEqual(m["mass_in_boxes"], 0.5)
        self.assertAlmostEqual(m["concentration"], 1.0)

    def test_map_inside_the_box(self):
        m = saliency_metrics(self.mask.astype(float), self.mask)
        self.assertAlmostEqual(m["mass_in_boxes"], 1.0)
        self.assertAlmostEqual(m["concentration"], 2.0)
        self.assertEqual(m["pointing_game"], 1.0)
        self.assertAlmostEqual(m["iou_equal_area"], 1.0)


if __name__ == "__main__":
    unittest.main()
