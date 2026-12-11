#!/usr/bin/env python3
"""Set the decision threshold of a classifier from a few labeled layers of a build.

The input is a CSV file with one row per layer of a build, a column with the
defect score of the model (its sigmoid output, between 0 and 1; the column
``prob`` of the distributed prediction files) and a column with the label
(1 defective, 0 not defective). The score ranks the layers; it is not a
calibrated probability that a layer is defective.

If only some layers carry a label, the threshold is set from these layers.
The script reports how well the scores rank the labeled layers (ROC-AUC) and
the share of layers flagged at 0.5 and at the new threshold, and ``--out``
writes the decision for every layer.

    python examples/reset_threshold.py my_build.csv --label-column label --out decisions.csv

If every layer carries a label, the script draws ``--labeled`` layers at
random, sets the threshold from them and measures the balanced accuracy on
the remaining layers at 0.5, at the new threshold and at the best single
threshold for these layers. Without a file, it does this for the distributed
predictions of the PB-only ResNet-18 model on build job 1, which the model
did not see in training.

    python examples/reset_threshold.py
    python examples/reset_threshold.py --labeled 20 --draws 500

The threshold is chosen by src/thresholds.py. It can be a constant decision
(every layer flagged, or none) when no threshold between the scores of the
labeled layers divides them better. All computation is local and no file is
uploaded.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from src.thresholds import evaluate_reset, reset_threshold  # noqa: E402

EXAMPLE = REPO / "results" / "repeated" / "predictions" / "lojo_job1_s17_pb_resnet18.csv"


def describe(threshold: float) -> str:
    """Readable form of a threshold, including the two constant decisions."""
    if threshold == -math.inf:
        return "every layer flagged (no threshold between the scores did better)"
    if threshold == math.inf:
        return "no layer flagged (no threshold between the scores did better)"
    return f"{threshold:.4f}"


def partly_labeled(table: pd.DataFrame, score: np.ndarray, known: np.ndarray, y: np.ndarray,
                   out: Path | None) -> None:
    """Threshold from the labeled layers, applied to all layers of the build."""
    threshold = reset_threshold(y, score[known])
    print(f"labeled layers: {len(y)} ({int(y.sum())} defective, {int((y == 0).sum())} not defective)")
    print(f"ROC-AUC on the labeled layers: {roc_auc_score(y, score[known]):.3f} "
          "(0.5 is a random ranking; a threshold cannot repair a ranking that does not hold)")
    print(f"new threshold: {describe(threshold)}")
    print(f"layers flagged at 0.5: {np.mean(score >= 0.5):.1%}; "
          f"at the new threshold: {np.mean(score >= threshold):.1%}")
    if out is not None:
        result = table.copy()
        result["flagged"] = (score >= threshold).astype(int)
        result.to_csv(out, index=False, lineterminator="\n")
        print(f"wrote {out}")


def fully_labeled(score: np.ndarray, y: np.ndarray, n_labeled: int, draws: int, seed: int,
                  attempts_per_draw: int = 1000) -> None:
    """Threshold from random labeled samples, scored on the remaining layers.

    A draw is kept only if both the labeled sample and the remaining layers hold
    both classes, so each class needs at least two layers. Draws that fail this
    condition are replaced, up to ``attempts_per_draw`` times the number of draws.
    """
    if len(np.unique(y)) < 2:
        raise ValueError("the build must hold layers of both classes")
    if min(int((y == 1).sum()), int((y == 0).sum())) < 2:
        raise ValueError("each class needs at least two layers, so that the labeled sample "
                         "and the remaining layers can both hold both classes")
    if not 2 <= n_labeled < len(y) - 1:
        raise ValueError("--labeled must be at least 2 and leave at least two layers unlabeled")
    if draws < 1:
        raise ValueError("--draws must be at least 1")
    rng = np.random.default_rng(seed)
    rows = []
    attempts = 0
    while len(rows) < draws:
        if attempts >= attempts_per_draw * draws:
            raise ValueError(f"only {len(rows)} of {attempts} random draws held both classes in the "
                             "labeled sample and in the remaining layers; choose another --labeled")
        attempts += 1
        sample = rng.choice(len(y), size=n_labeled, replace=False)
        rest = np.ones(len(y), dtype=bool)
        rest[sample] = False
        if len(np.unique(y[sample])) < 2 or len(np.unique(y[rest])) < 2:
            continue  # a sample, or a remainder, with a single class is drawn again
        rows.append(evaluate_reset(y, score, sample))
    ev = pd.DataFrame(rows)
    constant = np.isinf(ev["threshold"].to_numpy())
    print(f"layers: {len(y)} ({int(y.sum())} defective); ROC-AUC of all layers: {roc_auc_score(y, score):.3f}")
    print(f"threshold set from {n_labeled} labeled layers, {draws} random draw(s), seed {seed}")
    if (~constant).any():
        print(f"median new threshold (draws with a threshold between scores): "
              f"{np.median(ev['threshold'][~constant]):.4f}")
    print(f"draws with a constant decision (every layer flagged, or none): {constant.mean():.1%}")
    print(f"balanced accuracy on the remaining layers at 0.5: {ev['fixed_ba'].mean():.3f}")
    print(f"balanced accuracy on the remaining layers at the new threshold: {ev['reset_ba'].mean():.3f}")
    print(f"balanced accuracy on the remaining layers at the best single threshold "
          f"(an upper bound that uses their labels): {ev['best_ba'].mean():.3f}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("csv", nargs="?", type=Path, help="predictions of one build (default: distributed example)")
    parser.add_argument("--score-column", "--prob-column", dest="score_column", default="prob",
                        help="column with the defect score between 0 and 1 (default: prob)")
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
    for column in (args.score_column, args.label_column):
        if column not in table.columns:
            raise SystemExit(f"column {column!r} not found; the file has the columns {list(table.columns)}")
    try:
        score = pd.to_numeric(table[args.score_column]).to_numpy(dtype=float)
        known = table[args.label_column].notna().to_numpy()
        y = pd.to_numeric(table.loc[known, args.label_column]).to_numpy()
    except (ValueError, TypeError):
        raise SystemExit("the score column must hold numbers and the label column 1, 0 or "
                         "empty cells") from None
    if np.isnan(score).any() or (score < 0).any() or (score > 1).any():
        raise SystemExit("every layer needs a defect score between 0 and 1")
    if not np.isin(y, (0, 1)).all():
        raise SystemExit("the label column must hold 1, 0 or empty cells")
    y = y.astype(int)
    print(f"file: {path}")
    try:
        if known.all():
            fully_labeled(score, y, args.labeled, args.draws, args.seed)
            if args.out is not None:
                print("--out applies only to a file with unlabeled layers; no file was written")
        else:
            partly_labeled(table, score, known, y, args.out)
    except ValueError as error:
        raise SystemExit(f"input problem: {error}") from None
    return 0


if __name__ == "__main__":
    sys.exit(main())
