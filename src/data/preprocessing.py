"""Image loading and preprocessing.

Both modalities are resized to a square ``image_size`` and normalized with
ImageNet statistics, since all encoders are ImageNet-pretrained. The cropped
images of both modalities are stored as three-channel files; an image with a
single channel is replicated to three channels.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_image_tensor(path: Path, image_size: int = 224) -> torch.Tensor:
    """Load one image as a normalized float tensor of shape (3, H, W)."""
    with Image.open(path) as im:
        im = im.convert("RGB").resize((image_size, image_size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1))
