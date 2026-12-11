"""Training utilities."""

from __future__ import annotations

import csv
import random
from pathlib import Path

import numpy as np
import torch


def set_seed(seed: int) -> None:
    """Seed the Python, NumPy and PyTorch generators.

    The training scripts call it before a model is built and train_model calls
    it again before the first epoch, so one training seed fixes the initial
    weights of the trainable modules, the order of the training batches and
    the dropout masks.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class EarlyStopper:
    """Stop when the monitored value has failed to improve in more than ``patience`` consecutive epochs."""

    def __init__(self, patience: int, mode: str = "max"):
        self.patience = patience
        self.sign = 1.0 if mode == "max" else -1.0
        self.best = -float("inf")
        self.best_epoch = -1
        self.stale = 0

    def step(self, value: float, epoch: int) -> bool:
        v = self.sign * value
        if v > self.best:
            self.best, self.best_epoch, self.stale = v, epoch, 0
            return False
        self.stale += 1
        return self.stale > self.patience


PREDICTION_FLOAT_FORMAT = "%.9g"


def save_predictions(path: Path, columns: dict) -> None:
    """Write per-layer test predictions to a CSV file.

    Floating-point columns keep nine significant digits, which store every
    float32 value exactly, so a metric recomputed from the file equals the
    metric computed when the run finished. Rounding the probabilities more
    coarsely would turn very small probabilities into ties and change ranking
    metrics such as ROC-AUC.
    """
    import pandas as pd

    pd.DataFrame(columns).to_csv(path, index=False, float_format=PREDICTION_FLOAT_FORMAT,
                                 lineterminator="\n")


class CSVLogger:
    def __init__(self, path: Path, fields: list[str], append: bool = False):
        path.parent.mkdir(parents=True, exist_ok=True)
        exists = path.exists()
        self.f = open(path, "a" if append else "w", newline="")
        self.w = csv.DictWriter(self.f, fieldnames=fields, lineterminator="\n")
        if not (append and exists):
            self.w.writeheader()

    def log(self, row: dict) -> None:
        self.w.writerow(row)
        self.f.flush()

    def close(self) -> None:
        self.f.close()
