"""Evaluation metrics.

Classification: accuracy, balanced accuracy, precision, recall, F1,
ROC-AUC, PR-AUC (average precision), confusion matrix.
Severity (continuous 0..100): MAE, RMSE, Spearman rank correlation.
Test metrics of saved runs, recomputed at full precision from their
per-layer prediction files.
"""

from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ConstantInputWarning, spearmanr
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true: np.ndarray, prob: np.ndarray, thr: float = 0.5) -> dict:
    pred = (prob >= thr).astype(int)
    out = {
        "accuracy": accuracy_score(y_true, pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, pred),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred, zero_division=0),
        "f1": f1_score(y_true, pred, zero_division=0),
    }
    if len(np.unique(y_true)) == 2:
        out["roc_auc"] = roc_auc_score(y_true, prob)
        out["pr_auc"] = average_precision_score(y_true, prob)
    else:  # degenerate split, AUCs undefined
        out["roc_auc"] = float("nan")
        out["pr_auc"] = float("nan")
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    out.update({"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)})
    return out


def severity_metrics(y_true: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y_true
    rho = spearmanr(y_true, pred).statistic if len(np.unique(y_true)) > 1 else float("nan")
    return {
        "sev_mae": float(np.mean(np.abs(err))),
        "sev_rmse": float(np.sqrt(np.mean(err**2))),
        "sev_spearman": float(rho),
    }


TEST_METRICS = ("accuracy", "balanced_accuracy", "precision", "recall", "f1", "roc_auc",
                "pr_auc", "sev_mae", "sev_rmse", "sev_spearman")


def prediction_metrics(path: Path) -> dict:
    """Test metrics of one per-layer prediction file.

    The classification metrics need the columns y_true and prob, the severity
    metrics the columns sev_true and sev_pred. The Spearman correlation of a
    constant prediction is not defined (NaN).
    """
    d = pd.read_csv(path)
    out = {}
    if "y_true" in d and "prob" in d:
        out.update(classification_metrics(d["y_true"].to_numpy().astype(int), d["prob"].to_numpy()))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConstantInputWarning)
        out.update(severity_metrics(d["sev_true"].to_numpy(), d["sev_pred"].to_numpy()))
    return {k: float(out[k]) for k in TEST_METRICS if k in out}


def exact_records(records: pd.DataFrame, paths) -> pd.DataFrame:
    """Metric records with the test metrics recomputed from the prediction files.

    The run records of scripts/08_repeated_runs.py and the metric files of
    scripts/09_severity_references.py hold the test metrics rounded to four
    decimals. Means, ranges and differences are formed from the unrounded
    values, which are recomputed here from the per-layer predictions; each must
    agree with its record within 1e-4. `paths` gives the prediction file of
    every row of `records`, in the same order. Validation metrics are kept from
    the records.
    """
    paths = list(paths)
    if len(paths) != len(records):
        raise ValueError(f"{len(paths)} prediction files for {len(records)} records")
    exact = pd.DataFrame([prediction_metrics(p) for p in paths], index=records.index)
    out = records.copy()
    for k in exact.columns:
        if k not in out.columns:
            continue
        ok = np.isclose(exact[k], out[k].astype(float), rtol=0, atol=1e-4, equal_nan=True)
        if not ok.all():
            raise ValueError(f"{k}: recomputed value {exact[k][~ok].iloc[0]} differs from the "
                             f"record {out[k][~ok].iloc[0]}")
        out[k] = exact[k]
    return out
