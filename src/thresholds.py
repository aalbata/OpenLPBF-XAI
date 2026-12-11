"""Decision threshold set from a small labeled sample of a build.

A classifier trained on other builds can rank the layers of a new build well
while its fixed threshold of 0.5 divides them poorly. The functions below
set the threshold from a few labeled layers of the new build, which is the
procedure evaluated by scripts/10_cross_job_analysis.py and
scripts/12_external_builds.py.

A layer is classified as defective when its score (the sigmoid output of the
classification head) is at least the threshold. The candidate thresholds are
the two constant decisions, minus infinity (every layer defective) and plus
infinity (no layer defective), and the midpoints between consecutive distinct
scores of the labeled layers. Together they produce every division of the
labeled layers that a single threshold can make, and layers with equal scores
always receive the same decision.

``choose_threshold`` returns a candidate with the highest balanced accuracy
on the labeled layers. Balanced accuracy is compared exactly, as the integer
TP * N + TN * P (P and N are the numbers of positive and negative layers), so
ties are not decided by rounding. When several candidates reach the highest
value, the function returns their median in increasing order of the
threshold and, for an even number of them, the lower of the two central ones.
The returned threshold is therefore always one of the maximizing candidates,
and an even tie is resolved toward classifying more layers as defective.
"""

from __future__ import annotations

import numpy as np


def _check_both_classes(y: np.ndarray) -> tuple[int, int]:
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("balanced accuracy needs layers of both classes")
    return n_pos, n_neg


def candidate_scores(y: np.ndarray, s: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Candidate thresholds in increasing order and their exact balanced-accuracy scores.

    Returns the thresholds, the integers TP * N + TN * P of every threshold
    (balanced accuracy is this value divided by 2 * P * N), and P and N.
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    n_pos, n_neg = _check_both_classes(y)
    u, inv = np.unique(s, return_inverse=True)
    pos = np.bincount(inv, weights=(y == 1), minlength=len(u)).astype(np.int64)
    neg = np.bincount(inv, weights=(y == 0), minlength=len(u)).astype(np.int64)
    # candidate k (k = 0 .. len(u)) classifies the layers with the k-th smallest
    # distinct score and above as defective; k = len(u) classifies none of them
    tp = np.concatenate((np.cumsum(pos[::-1])[::-1], [0]))
    tn = np.concatenate(([0], np.cumsum(neg)))
    thresholds = np.concatenate(([-np.inf], (u[:-1] + u[1:]) / 2.0, [np.inf]))
    return thresholds, tp * n_neg + tn * n_pos, n_pos, n_neg


def balanced_accuracy_at(y: np.ndarray, s: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Balanced accuracy of the rule s >= t for every threshold in t."""
    y = np.asarray(y)
    s = np.asarray(s, dtype=float)
    n_pos, n_neg = _check_both_classes(y)
    pred = s[None, :] >= np.asarray(t, dtype=float)[:, None]
    tpr = (pred & (y == 1)).sum(1) / n_pos
    tnr = (~pred & (y == 0)).sum(1) / n_neg
    return (tpr + tnr) / 2.0


def best_balanced_accuracy(y: np.ndarray, s: np.ndarray) -> float:
    """Highest balanced accuracy that a single threshold reaches on the labels y."""
    _, score, n_pos, n_neg = candidate_scores(y, s)
    return float(score.max() / (2 * n_pos * n_neg))


def choose_threshold(y: np.ndarray, s: np.ndarray) -> float:
    """Threshold with the highest balanced accuracy on the labels y and scores s.

    Ties are resolved as described in the module docstring. The result can be
    minus infinity (every layer defective) or plus infinity (none defective).
    """
    thresholds, score, _, _ = candidate_scores(y, s)
    best = np.flatnonzero(score == score.max())
    return float(thresholds[best[(len(best) - 1) // 2]])


def evaluate_reset(y: np.ndarray, s: np.ndarray, labeled: np.ndarray, fixed: float = 0.5) -> dict:
    """Threshold set on the labeled layers and scored on the remaining layers.

    ``labeled`` holds the positions of the labeled layers. Only their labels
    enter the choice of the threshold. The remaining layers serve only to
    score the fixed threshold, the new threshold and, as an upper bound that
    uses their labels, the best single threshold for these same layers.
    """
    y = np.asarray(y).astype(int)
    s = np.asarray(s, dtype=float)
    labeled = np.asarray(labeled)
    keep = np.ones(len(y), dtype=bool)
    keep[labeled] = False
    if keep.all() or not keep.any():
        raise ValueError("the labeled layers must be a proper, non-empty subset")
    t = choose_threshold(y[labeled], s[labeled])
    ba = balanced_accuracy_at(y[keep], s[keep], np.array([fixed, t]))
    return {"threshold": t, "fixed_ba": float(ba[0]), "reset_ba": float(ba[1]),
            "best_ba": best_balanced_accuracy(y[keep], s[keep])}


def reset_threshold(labels, scores) -> float:
    """Check the inputs and return the threshold set from a labeled sample.

    ``labels`` holds 0 (not defective) or 1 (defective) for every labeled
    layer and ``scores`` the defect score of the same layers (the sigmoid
    output of the model, between 0 and 1), in the same order. Both classes
    must be present.
    """
    y = np.asarray(labels)
    s = np.asarray(scores, dtype=float)
    if y.ndim != 1 or s.ndim != 1 or len(y) != len(s):
        raise ValueError("labels and scores must be one-dimensional and of equal length")
    if len(y) == 0:
        raise ValueError("no labeled layer was given")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    if np.isnan(s).any() or (s < 0).any() or (s > 1).any():
        raise ValueError("scores must lie between 0 and 1")
    if len(np.unique(y)) < 2:
        raise ValueError("the labeled sample must hold layers of both classes")
    return choose_threshold(y.astype(int), s)
