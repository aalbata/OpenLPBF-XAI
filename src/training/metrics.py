"""Evaluation metrics.

Classification: accuracy, balanced accuracy, precision, recall, F1,
ROC-AUC, PR-AUC (average precision), confusion matrix.
Severity (continuous 0..100): MAE, RMSE, Spearman rank correlation.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr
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
