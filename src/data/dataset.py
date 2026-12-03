"""Datasets.

- ``CachedUnimodalDataset`` and ``CachedFusionDataset`` serve cached encoder
  features (float16 memory maps aligned with the row order of
  ``data/processed/index.csv``). All reported models are trained on them.
- ``ImageDataset`` serves normalized image tensors read from the
  preprocessed JPEG files and is used for feature extraction.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .preprocessing import load_image_tensor

PREP_SUBDIRS = {"pb": "PB_images", "ot": "OT_images"}


def prep_root(repo: Path) -> Path:
    return (
        repo / "data" / "raw" / "Preprocessed Data"
        / "Preprocessed Data for Object Detection"
    )


class ImageDataset(Dataset):
    """(image tensor, row position) pairs for one modality."""

    def __init__(self, repo: Path, index: pd.DataFrame, modality: str,
                 image_size: int = 224):
        col = f"{modality}_file"
        vals = index[col].fillna("").astype(str)
        self.rows = index.index[vals != ""].to_numpy()
        self.files = vals.loc[self.rows].tolist()
        self.dir = prep_root(repo) / PREP_SUBDIRS[modality]
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i: int):
        x = load_image_tensor(self.dir / self.files[i], self.image_size)
        return x, int(self.rows[i])


class _CachedBase(Dataset):
    def __init__(self, positions: np.ndarray, y_cls: np.ndarray, y_sev01: np.ndarray):
        self.positions = positions
        self.y_cls = torch.from_numpy(y_cls.astype(np.float32))
        self.y_sev = torch.from_numpy(y_sev01.astype(np.float32))

    def __len__(self) -> int:
        return len(self.positions)

    def tensors_y_cls(self) -> torch.Tensor:
        return self.y_cls


class CachedUnimodalDataset(_CachedBase):
    def __init__(self, pooled: np.ndarray, positions, y_cls, y_sev01):
        super().__init__(positions, y_cls, y_sev01)
        self.pooled = pooled  # memmap [N, D] fp16

    def __getitem__(self, i: int):
        p = self.positions[i]
        x = torch.from_numpy(np.asarray(self.pooled[p], dtype=np.float32))
        return x, self.y_cls[i], self.y_sev[i]


class CachedFusionDataset(_CachedBase):
    def __init__(self, spat_pb: np.ndarray, spat_ot: np.ndarray,
                 positions, y_cls, y_sev01):
        super().__init__(positions, y_cls, y_sev01)
        self.spat_pb = spat_pb  # memmap [N, C, 7, 7] fp16
        self.spat_ot = spat_ot

    def __getitem__(self, i: int):
        p = self.positions[i]
        pb = torch.from_numpy(np.asarray(self.spat_pb[p], dtype=np.float32))
        ot = torch.from_numpy(np.asarray(self.spat_ot[p], dtype=np.float32))
        return pb, ot, self.y_cls[i], self.y_sev[i]
