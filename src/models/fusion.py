"""PB+OT fusion models operating on encoder feature maps.

Three fusion strategies, all on top of frozen per-modality encoders:

- ``EarlyFusion``: channel-concatenate the two spatial feature maps and
  process them jointly with a small convolutional block (feature-level
  fusion).
- ``LateFusion``: independent per-modality heads whose defect logits and
  severity outputs are combined with learned scalar weights
  (decision-level fusion).
- ``CrossAttentionFusion``: the 7x7 feature maps of both modalities become
  49+49 tokens; a small transformer with joint self-attention over
  both token sets (plus a CLS token) fuses them. Attention maps are kept
  accessible for attention-rollout explanations.

Input shapes: PB and OT feature maps (B, C, 7, 7) with C = 512 (ResNet18).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .heads import DualHead


class EarlyFusion(nn.Module):
    def __init__(self, in_channels: int = 512, mid: int = 256, dropout: float = 0.3):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(2 * in_channels, mid, kernel_size=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, mid, kernel_size=3, padding=1),
            nn.BatchNorm2d(mid),
            nn.ReLU(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = DualHead(mid, dropout=dropout)

    def forward(self, pb: torch.Tensor, ot: torch.Tensor):
        z = self.mix(torch.cat([pb, ot], dim=1))
        return self.head(self.pool(z).flatten(1))


class LateFusion(nn.Module):
    def __init__(self, in_channels: int = 512, dropout: float = 0.3):
        super().__init__()
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head_pb = DualHead(in_channels, dropout=dropout)
        self.head_ot = DualHead(in_channels, dropout=dropout)
        # learned convex combination per task
        self.w_cls = nn.Parameter(torch.zeros(2))
        self.w_sev = nn.Parameter(torch.zeros(2))

    def forward(self, pb: torch.Tensor, ot: torch.Tensor):
        cp, sp = self.head_pb(self.pool(pb).flatten(1))
        co, so = self.head_ot(self.pool(ot).flatten(1))
        a = torch.softmax(self.w_cls, dim=0)
        b = torch.softmax(self.w_sev, dim=0)
        return a[0] * cp + a[1] * co, b[0] * sp + b[1] * so


class _Block(nn.Module):
    """Pre-norm transformer encoder block that can return attention maps."""

    def __init__(self, dim: int, heads: int, dropout: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(4 * dim, dim), nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor, need_weights: bool = False):
        h = self.norm1(x)
        a, w = self.attn(h, h, h, need_weights=need_weights,
                         average_attn_weights=True)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        return x, w


class CrossAttentionFusion(nn.Module):
    """Attention-fusion transformer over the tokens of both modalities.

    Tokens: [CLS] + 49 PB tokens + 49 OT tokens. Modality embeddings plus a
    shared learned 7x7 positional embedding distinguish token origin and
    location. Joint self-attention lets every PB token attend to every OT
    token and vice versa (cross-modal attention as a special case).
    """

    def __init__(self, in_channels: int = 512, dim: int = 192, heads: int = 4,
                 blocks: int = 2, dropout: float = 0.1, grid: int = 7):
        super().__init__()
        self.grid = grid
        self.proj = nn.Linear(in_channels, dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.mod_emb = nn.Parameter(torch.zeros(2, dim))
        self.pos_emb = nn.Parameter(torch.zeros(1, grid * grid, dim))
        nn.init.trunc_normal_(self.cls_token, std=0.02)
        nn.init.trunc_normal_(self.mod_emb, std=0.02)
        nn.init.trunc_normal_(self.pos_emb, std=0.02)
        self.blocks = nn.ModuleList(_Block(dim, heads, dropout) for _ in range(blocks))
        self.norm = nn.LayerNorm(dim)
        self.head = DualHead(dim, dropout=dropout)
        self.last_attn: list[torch.Tensor] | None = None

    def _tokens(self, fmap: torch.Tensor, mod: int) -> torch.Tensor:
        B, C, H, W = fmap.shape
        t = fmap.flatten(2).transpose(1, 2)          # B, HW, C
        t = self.proj(t) + self.pos_emb[:, : H * W] + self.mod_emb[mod]
        return t

    def forward(self, pb: torch.Tensor, ot: torch.Tensor,
                store_attn: bool = False):
        B = pb.shape[0]
        x = torch.cat(
            [self.cls_token.expand(B, -1, -1), self._tokens(pb, 0), self._tokens(ot, 1)],
            dim=1,
        )
        attns = []
        for blk in self.blocks:
            x, w = blk(x, need_weights=store_attn)
            if store_attn:
                attns.append(w)
        self.last_attn = attns if store_attn else None
        cls = self.norm(x[:, 0])
        return self.head(cls)


class FusedImageModel(nn.Module):
    """Two encoders followed by a fusion module; images in, predictions out.

    Used by the explanation methods, which need gradients through the
    encoders. It applies the fusion module to features computed from the
    images instead of cached features, so fusion weights trained on cached
    features can be loaded into ``self.fusion``."""

    def __init__(self, fusion: nn.Module, backbone: str = "resnet18",
                 freeze: bool = True):
        super().__init__()
        from .baselines import SpatialBackbone

        self.backbone_pb = SpatialBackbone(backbone)
        self.backbone_ot = SpatialBackbone(backbone)
        if freeze:
            for p in list(self.backbone_pb.parameters()) + list(
                self.backbone_ot.parameters()
            ):
                p.requires_grad_(False)
        self.fusion = fusion

    def forward(self, pb_img: torch.Tensor, ot_img: torch.Tensor, **kw):
        fpb, _ = self.backbone_pb(pb_img)
        fot, _ = self.backbone_ot(ot_img)
        return self.fusion(fpb, fot, **kw)


def count_trainable(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
