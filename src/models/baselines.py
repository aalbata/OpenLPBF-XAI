"""Encoders and single-sensor models.

The ImageNet-pretrained encoders are frozen and used as feature extractors;
only the heads and the fusion blocks are trained, on cached features. The
image-to-prediction models are defined here as well, because the
explanation methods need gradients through the frozen encoder.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torchvision

from .heads import DualHead

FEATURE_DIMS = {"resnet18": 512, "efficientnet_b0": 1280}


class SpatialBackbone(nn.Module):
    """Wraps a torchvision encoder to expose the final spatial feature map
    (B, C, 7, 7 at input 224) and its globally pooled vector."""

    def __init__(self, name: str, pretrained: bool = True):
        super().__init__()
        self.name = name
        if name == "resnet18":
            weights = torchvision.models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
            m = torchvision.models.resnet18(weights=weights)
            self.features = nn.Sequential(*list(m.children())[:-2])
        elif name == "efficientnet_b0":
            weights = (
                torchvision.models.EfficientNet_B0_Weights.IMAGENET1K_V1
                if pretrained else None
            )
            m = torchvision.models.efficientnet_b0(weights=weights)
            self.features = m.features
        else:
            raise ValueError(f"unknown backbone {name}")
        self.out_dim = FEATURE_DIMS[name]
        self.pool = nn.AdaptiveAvgPool2d(1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fmap = self.features(x)
        pooled = self.pool(fmap).flatten(1)
        return fmap, pooled


class UnimodalModel(nn.Module):
    """Frozen encoder followed by a DualHead; image in, predictions out.

    Used by the explanation methods. The DualHead is trained on cached
    pooled features and then loaded into this model.
    """

    def __init__(self, backbone: str, freeze: bool = True):
        super().__init__()
        self.backbone = SpatialBackbone(backbone)
        if freeze:
            for p in self.backbone.parameters():
                p.requires_grad_(False)
        self.head = DualHead(self.backbone.out_dim)

    def forward(self, x: torch.Tensor):
        _, pooled = self.backbone(x)
        return self.head(pooled)
