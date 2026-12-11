"""Losses.

Joint objective: binary cross-entropy on the defect logit (with a
``pos_weight`` computed from the training labels to handle class imbalance)
plus Smooth L1 on severity scaled to [0, 1].
"""

from __future__ import annotations

import torch
import torch.nn as nn


class MultiTaskLoss(nn.Module):
    def __init__(self, pos_weight: float, severity_weight: float = 1.0):
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_weight)))
        self.sev = nn.SmoothL1Loss()
        self.severity_weight = severity_weight

    def forward(self, cls_logit, sev_pred, y_cls, y_sev01):
        return (
            self.bce(cls_logit, y_cls.float())
            + self.severity_weight * self.sev(sev_pred, y_sev01)
        )
