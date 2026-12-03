"""Decision threshold set from a small labeled sample of a build.

A classifier trained on other builds can rank the layers of a new build well
while its fixed threshold of 0.5 divides them poorly. The functions below
set the threshold from a few labeled layers of the new build, which is the
procedure evaluated by scripts/10_cross_job_analysis.py and
scripts/12_external_builds.py.

The threshold maximizes balanced accuracy on the labeled layers over the
midpoints between consecutive distinct predicted probabilities. When several
midpoints reach the same maximum, their median is returned. For an even
number of tied midpoints this is the mean of the two central ones, which
need not be one of the midpoints.
"""

from __future__ import annotations

import numpy as np


def balanced_accuracy_at(y: np.ndarray, p: np.ndarray, t: np.ndarray) -> np.ndarray:
    """Balanced accuracy of the rule p >= t for every threshold in t."""
    pred = p[None, :] >= t[:, None]
    pos, neg = y == 1, y == 0
    tpr = (pred & pos).sum(1) / max(pos.sum(), 1)
    tnr = (~pred & neg).sum(1) / max(neg.sum(), 1)
    return (tpr + tnr) / 2.0


def choose_threshold(y: np.ndarray, p: np.ndarray) -> float:
    """Threshold with the highest balanced accuracy on the labels y and probabilities p."""
    u = np.unique(p)
    cand = u if len(u) == 1 else (u[:-1] + u[1:]) / 2.0
    ba = balanced_accuracy_at(y, p, cand)
    return float(np.median(cand[ba == ba.max()]))


def reset_threshold(labels, probabilities) -> float:
    """Check the inputs and return the threshold set from a labeled sample.

    ``labels`` holds 0 (not defective) or 1 (defective) for every labeled
    layer and ``probabilities`` the predicted defect probability of the same
    layers, in the same order. Both classes must be present.
    """
    y = np.asarray(labels)
    p = np.asarray(probabilities, dtype=float)
    if y.ndim != 1 or p.ndim != 1 or len(y) != len(p):
        raise ValueError("labels and probabilities must be one-dimensional and of equal length")
    if len(y) == 0:
        raise ValueError("no labeled layer was given")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be 0 or 1")
    if np.isnan(p).any() or (p < 0).any() or (p > 1).any():
        raise ValueError("probabilities must lie between 0 and 1")
    if len(np.unique(y)) < 2:
        raise ValueError("the labeled sample must hold layers of both classes")
    return choose_threshold(y.astype(int), p)
