#!/usr/bin/env python3
"""Set the decision threshold of a classifier from a few labeled layers of a build.

The input is a CSV file with one row per layer of a build, a column with the
predicted defect probability and a column with the label (1 defective, 0 not
defective).

If only some layers carry a label, the threshold is set from these layers.
The script reports how well the probabilities rank the labeled layers
(ROC-AUC) and the share of layers flagged at 0.5 and at the new threshold,
and ``--out`` writes the decision for every layer.

    python examples/reset_threshold.py my_build.csv --label-column label --out decisions.csv

If every layer carries a label, the script draws ``--labeled`` layers at
random, sets the threshold from them and measures the balanced accuracy on
the remaining layers at 0.5 and at the new threshold. Without a file, it
does this for the distributed predictions of the PB-only ResNet-18 model on
build job 1, which the model did not see in training.

    python examples/reset_threshold.py
    python examples/reset_threshold.py --labeled 20 --draws 500

All computation is local and no file is uploaded.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.thresholds import balanced_accuracy_at, reset_threshold  # noqa: E402

EXAMPLE = REPO / "results" / "repeated" / "predictions" / "lojo_job1_s17_pb_resnet18.csv"


def partly_labeled(table: pd.DataFrame, prob: np.ndarray, known: np.ndarray, y: np.ndarray,
                   out: Path | None) -> None:
    """Threshold from the labeled layers, applied to all layers of the build."""
    threshold = reset_threshold(y, prob[known])
    print(f"labeled layers: {len(y)} ({int(y.sum())} defective, {int((y == 0).sum())} not defective)")
    print(f"ROC-AUC on the labeled layers: {roc_auc_score(y, prob[known]):.3f} "
          "(0.5 is a random ranking; a threshold cannot repair a ranking that does not hold)")
    print(f"new threshold: {threshold:.4f}")
    print(f"layers flagged at 0.5: {np.mean(prob >= 0.5):.1%}; "
          f"at the new threshold: {np.mean(prob >= threshold):.1%}")
    if out is not None:
        result = table.copy()
        result["flagged"] = (prob >= threshold).astype(int)
        result.to_csv(out, index=False, lineterminator="\n")
        print(f"wrote {out}")


def fully_labeled(prob: np.ndarray, y: np.ndarray, n_labeled: int, draws: int, seed: int) -> None:
    """Threshold from random labeled samples, scored on the remaining layers."""
    if len(np.unique(y)) < 2:
        raise ValueError("the build must hold layers of both classes")
    if not 2 <= n_labeled < len(y):
        raise ValueError("--labeled must be at least 2 and smaller than the number of layers")
    if draws < 1:
        raise ValueError("--draws must be at least 1")
    rng = np.random.default_rng(seed)
    fixed, reset, thresholds = [], [], []
    while len(reset) < draws:
        sample = rng.choice(len(y), size=n_labeled, replace=False)
        if len(np.unique(y[sample])) < 2:
            continue  # a sample with a single class is drawn again
        rest = np.ones(len(y), dtype=bool)
        rest[sample] = False
        threshold = reset_threshold(y[sample], prob[sample])
        ba = balanced_accuracy_at(y[rest], prob[rest], np.array([0.5, threshold]))
        fixed.append(ba[0])
        reset.append(ba[1])
        thresholds.append(threshold)
    print(f"layers: {len(y)} ({int(y.sum())} defective); ROC-AUC of all layers: {roc_auc_score(y, prob):.3f}")
    print(f"threshold set from {n_labeled} labeled layers, {draws} random draw(s), seed {seed}")
    print(f"median new threshold: {np.median(thresholds):.4f}")
    print(f"balanced accuracy on the remaining layers at 0.5: {np.mean(fixed):.3f}")
    print(f"balanced accuracy on the remaining layers at the new threshold: {np.mean(reset):.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", nargs="?", type=Path, help="predictions of one build (default: distributed example)")
    parser.add_argument("--prob-column", default="prob", help="column with the predicted probability")
    parser.add_argument("--label-column", default="y_true", help="column with the label, 1 or 0, empty if unknown")
    parser.add_argument("--labeled", type=int, default=10, help="labeled layers to draw when all layers are labeled")
    parser.add_argument("--draws", type=int, default=1, help="number of random draws when all layers are labeled")
    parser.add_argument("--seed", type=int, default=0, help="seed of the random draws")
    parser.add_argument("--out", type=Path, help="write the decision for every layer to this CSV file (only when some layers are unlabeled)")
    args = parser.parse_args()

    path = args.csv if args.csv is not None else EXAMPLE
    if not path.is_file():
        raise SystemExit(f"file not found: {path}")
    table = pd.read_csv(path)
    for column in (args.prob_column, args.label_column):
        if column not in table.columns:
            raise SystemExit(f"column {column!r} not found; the file has the columns {list(table.columns)}")
    try:
        prob = pd.to_numeric(table[args.prob_column]).to_numpy(dtype=float)
        known = table[args.label_column].notna().to_numpy()
        y = pd.to_numeric(table.loc[known, args.label_column]).to_numpy()
    except (ValueError, TypeError):
        raise SystemExit("the probability column must hold numbers and the label column 1, 0 or "
                         "empty cells") from None
    if np.isnan(prob).any() or (prob < 0).any() or (prob > 1).any():
        raise SystemExit("every layer needs a predicted probability between 0 and 1")
    if not np.isin(y, (0, 1)).all():
        raise SystemExit("the label column must hold 1, 0 or empty cells")
    y = y.astype(int)
    print(f"file: {path}")
    try:
        if known.all():
            fully_labeled(prob, y, args.labeled, args.draws, args.seed)
            if args.out is not None:
                print("--out applies only to a file with unlabeled layers; no file was written")
        else:
            partly_labeled(table, prob, known, y, args.out)
    except ValueError as error:
        raise SystemExit(f"input problem: {error}") from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
