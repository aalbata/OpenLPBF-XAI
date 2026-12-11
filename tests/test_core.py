"""Tests of the functions that can be used with other data.

Run from the repository folder with

    python -m unittest discover tests
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib.util
import io
import math
from fractions import Fraction
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.data.splits import assign_block_splits  # noqa: E402
from src.severity import compute_severity  # noqa: E402
from src.withheld import (  # noqa: E402
    checksum_key, drop_column, insert_column, keyed_checksum, test_layers)
from src.thresholds import (  # noqa: E402
    balanced_accuracy_at, best_balanced_accuracy, choose_threshold, evaluate_reset,
    reset_threshold)
from src.training.metrics import exact_records  # noqa: E402
from src.xai.metrics import boxes_to_mask, saliency_metrics  # noqa: E402

CONFIG = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))


def exact_best(y, s):
    """Highest balanced accuracy over every threshold, in exact fractions (brute force)."""
    pos, neg = sum(y == 1), sum(y == 0)
    u = sorted(set(s.tolist()))
    thresholds = [-math.inf] + [(a + b) / 2 for a, b in zip(u[:-1], u[1:])] + [math.inf]
    values = []
    for th in thresholds:
        tp = sum(1 for yi, si in zip(y, s) if si >= th and yi == 1)
        tn = sum(1 for yi, si in zip(y, s) if si < th and yi == 0)
        values.append((Fraction(tp, pos) + Fraction(tn, neg)) / 2)
    return max(values), thresholds, values


class ThresholdTests(unittest.TestCase):
    def test_separable_sample(self):
        y = np.array([0, 0, 1, 1])
        s = np.array([0.1, 0.2, 0.3, 0.4])
        self.assertAlmostEqual(choose_threshold(y, s), 0.25)
        ba = balanced_accuracy_at(y, s, np.array([0.5, 0.25]))
        self.assertAlmostEqual(ba[0], 0.5)
        self.assertAlmostEqual(ba[1], 1.0)
        self.assertAlmostEqual(best_balanced_accuracy(y, s), 1.0)

    def test_even_tie_takes_the_lower_central_maximizer(self):
        # the candidates 0.2 and 0.6 reach 0.75 and 0.4 reaches 0.5; the median of
        # the two maximizers (0.4) would not maximize, the rule returns 0.2
        y = np.array([0, 1, 0, 1])
        s = np.array([0.10, 0.30, 0.50, 0.70])
        t = choose_threshold(y, s)
        self.assertAlmostEqual(t, 0.2)
        self.assertAlmostEqual(balanced_accuracy_at(y, s, np.array([t]))[0], 0.75)

    def test_odd_tie_takes_the_central_maximizer(self):
        # every candidate reaches 0.5: minus infinity, 0.5 and plus infinity
        y = np.array([0, 1, 0, 1])
        s = np.array([0.3, 0.3, 0.7, 0.7])
        self.assertAlmostEqual(choose_threshold(y, s), 0.5)

    def test_inverted_ranking_gives_a_constant_decision(self):
        # every threshold between the scores reaches at most 0.25; classifying
        # every layer the same way reaches 0.5
        y = np.array([1, 1, 0, 0])
        s = np.array([0.1, 0.2, 0.3, 0.4])
        t = choose_threshold(y, s)
        self.assertEqual(t, -math.inf)
        self.assertAlmostEqual(balanced_accuracy_at(y, s, np.array([t]))[0], 0.5)
        self.assertAlmostEqual(best_balanced_accuracy(y, s), 0.5)

    def test_constant_scores(self):
        y = np.array([0, 1, 1, 0, 1])
        s = np.full(5, 0.42)
        self.assertEqual(choose_threshold(y, s), -math.inf)
        self.assertAlmostEqual(best_balanced_accuracy(y, s), 0.5)

    def test_returned_threshold_always_maximizes(self):
        rng = np.random.default_rng(20261205)
        for _ in range(1500):
            n = int(rng.integers(2, 25))
            s = np.round(rng.random(n), int(rng.integers(1, 3)))  # rounding creates tied scores
            y = (rng.random(n) < rng.uniform(0.1, 0.9)).astype(int)
            if len(set(y.tolist())) < 2:
                continue
            best, thresholds, values = exact_best(y, s)
            t = choose_threshold(y, s)
            maximizers = [th for th, v in zip(thresholds, values) if v == best]
            self.assertIn(t, maximizers)
            expected = maximizers[(len(maximizers) - 1) // 2]
            self.assertEqual(t, expected)
            self.assertAlmostEqual(best_balanced_accuracy(y, s), float(best))
            # layers with equal scores receive the same decision
            for value in set(s.tolist()):
                self.assertEqual(len(set((s[s == value] >= t).tolist())), 1)

    def test_threshold_uses_only_the_labeled_layers(self):
        rng = np.random.default_rng(7)
        s = rng.random(60)
        y = (rng.random(60) < 0.4).astype(int)
        y[:2] = [0, 1]
        labeled = np.arange(10)
        a = evaluate_reset(y, s, labeled)
        flipped = y.copy()
        flipped[10:] = 1 - flipped[10:]
        b = evaluate_reset(flipped, s, labeled)
        self.assertEqual(a["threshold"], b["threshold"])
        self.assertLessEqual(a["reset_ba"], a["best_ba"] + 1e-12)
        self.assertLessEqual(a["fixed_ba"], a["best_ba"] + 1e-12)

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            reset_threshold([1, 1, 1], [0.2, 0.5, 0.9])
        with self.assertRaises(ValueError):
            reset_threshold([0, 2], [0.2, 0.5])
        with self.assertRaises(ValueError):
            reset_threshold([0, 1], [0.2, 1.5])
        with self.assertRaises(ValueError):
            reset_threshold([0, 1, 1], [0.2, 0.5])
        with self.assertRaises(ValueError):
            choose_threshold(np.array([1, 1]), np.array([0.2, 0.4]))
        with self.assertRaises(ValueError):
            evaluate_reset(np.array([0, 1]), np.array([0.2, 0.4]), np.array([0, 1]))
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


class RecordTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.path = Path(self.tmp.name) / "run.csv"
        pd.DataFrame({"job": ["A"] * 6, "counter": range(6),
                      "y_true": [0, 0, 0, 1, 1, 1],
                      "prob": [0.1, 0.6, 0.2, 0.7, 0.4, 0.9],
                      "sev_true": [0.0, 0.0, 0.0, 10.0, 20.0, 30.0],
                      "sev_pred": [1.0, 2.0, 0.0, 12.0, 15.0, 33.0]}).to_csv(self.path, index=False)

    def tearDown(self):
        self.tmp.cleanup()

    def test_rounded_records_are_replaced_by_exact_values(self):
        # threshold 0.5: two of three layers of each class correct; absolute errors sum to 13
        rec = pd.DataFrame({"run": ["r"], "balanced_accuracy": [0.6667], "sev_mae": [2.1667],
                            "val_sev_mae": [5.0]})
        out = exact_records(rec, [self.path])
        self.assertAlmostEqual(out["balanced_accuracy"].iloc[0], 2 / 3, places=12)
        self.assertAlmostEqual(out["sev_mae"].iloc[0], 13 / 6, places=12)
        self.assertEqual(out["val_sev_mae"].iloc[0], 5.0)
        self.assertEqual(rec["sev_mae"].iloc[0], 2.1667)

    def test_record_that_does_not_match_its_predictions_is_rejected(self):
        rec = pd.DataFrame({"run": ["r"], "balanced_accuracy": [0.7]})
        with self.assertRaises(ValueError):
            exact_records(rec, [self.path])


class ExampleTests(unittest.TestCase):
    """The threshold example of examples/reset_threshold.py on fully labeled builds."""

    def setUp(self):
        spec = importlib.util.spec_from_file_location(
            "reset_threshold_example", REPO / "examples" / "reset_threshold.py")
        self.example = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.example)
        self.score = np.linspace(0.95, 0.05, 20)

    def test_a_class_with_one_layer_is_rejected(self):
        y = np.array([1] + [0] * 19)
        with self.assertRaises(ValueError):
            self.example.fully_labeled(self.score, y, 10, 5, 0)

    def test_draws_with_both_classes_are_completed(self):
        y = np.array([1, 1] + [0] * 18)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.example.fully_labeled(self.score, y, 10, 5, 0)
        self.assertIn("balanced accuracy on the remaining layers at the new threshold", out.getvalue())


class WithheldColumnTests(unittest.TestCase):
    """Removing and inserting again the layer and label columns of a prediction file."""

    TEXT = "build,layer,y_true,prob\n8,120,0,0.25\n9,7,1,1.5e-05\n"

    def test_round_trip_gives_the_same_bytes(self):
        no_label, label_position, labels = drop_column(self.TEXT, "y_true")
        reduced, layer_position, layers = drop_column(no_label, "layer")
        self.assertEqual(reduced, "build,prob\n8,0.25\n9,1.5e-05\n")
        self.assertEqual((label_position, labels, layer_position, layers),
                         (2, ["0", "1"], 1, ["120", "7"]))
        restored = insert_column(insert_column(reduced, "layer", layer_position, layers),
                                 "y_true", label_position, labels)
        self.assertEqual(restored, self.TEXT)

    def test_test_layers_follow_the_order_of_the_layer_table(self):
        layers = pd.DataFrame({"build": [8, 8, 9, 9], "layer": [40, 12, 7, 3],
                               "label": [0, 1, 0, 1], "fold": [1, 0, 0, 1]})
        self.assertEqual(test_layers("build8", layers)["layer"].tolist(), [40, 12])
        self.assertEqual(test_layers("fold0", layers)["layer"].tolist(), [12, 7])
        self.assertEqual(test_layers("fold1", layers)["label"].tolist(), [0, 1])
        for part in ("build", "split1", "1"):
            with self.assertRaises(ValueError):
                test_layers(part, layers)

    def test_input_checks(self):
        with self.assertRaises(ValueError):
            drop_column(self.TEXT.rstrip("\n"), "y_true")
        with self.assertRaises(ValueError):
            drop_column(self.TEXT, "label")
        reduced, position, values = drop_column(self.TEXT, "y_true")
        with self.assertRaises(ValueError):
            insert_column(reduced, "y_true", position, values[:1])
        with self.assertRaises(ValueError):
            insert_column(self.TEXT, "y_true", position, values)

    def test_checksums_are_keyed_with_the_statistics_file(self):
        stats = b"build,layer,powder_pixels\n8,1,0\n"
        key = checksum_key(stats)
        self.assertNotEqual(key, hashlib.sha256(stats).digest())
        digest = keyed_checksum(key, self.TEXT.encode())
        self.assertEqual(len(digest), 64)
        self.assertEqual(digest, keyed_checksum(checksum_key(stats), self.TEXT.encode()))
        self.assertNotEqual(digest, hashlib.sha256(self.TEXT.encode()).hexdigest())
        self.assertNotEqual(digest, keyed_checksum(checksum_key(stats + b"9,1,0\n"), self.TEXT.encode()))


if __name__ == "__main__":
    unittest.main()
