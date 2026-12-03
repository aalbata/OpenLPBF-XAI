"""Shared prediction heads.

Every model in the benchmark ends in a dual-task head of the same design: a
hidden layer followed by a binary defect logit (layer annotated in at least
one modality) and a severity output trained against severity/100. The heads
differ in their input width and in their dropout rate, which is 0.3 except
in the cross-attention model, whose head uses the dropout rate of its
transformer blocks (``xattn.dropout`` in config.yaml).
"""

from __future__ import annotations

import torch
import torch.nn as nn


class DualHead(nn.Module):
    """Small MLP trunk with a classification head and a severity head."""

    def __init__(self, in_dim: int, hidden: int = 256, dropout: float = 0.3):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.cls = nn.Linear(hidden, 1)
        self.sev = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self.trunk(x)
        return self.cls(z).squeeze(-1), self.sev(z).squeeze(-1)
