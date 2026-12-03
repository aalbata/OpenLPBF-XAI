"""Attention rollout (Abnar & Zuidema, 2020) for CrossAttentionFusion.

The fusion transformer attends jointly over [CLS] + 49 PB + 49 OT tokens.
Rollout multiplies the (residual-adjusted, row-normalized) attention
matrices across blocks and reads the CLS row, giving the effective
attention of the prediction token to every spatial token of each modality.
Returned as two 7x7 maps upsampled to input resolution, plus the fraction
of CLS attention mass on each modality.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def attention_rollout(model, pb_img: torch.Tensor, ot_img: torch.Tensor,
                      out_size: int = 224):
    """model: FusedImageModel wrapping CrossAttentionFusion.

    Returns (sal_pb[H,W], sal_ot[H,W], share_pb, share_ot, prob).
    """
    logit, _ = model(pb_img.unsqueeze(0), ot_img.unsqueeze(0), store_attn=True)
    attns = model.fusion.last_attn  # list of (1, T, T), head-averaged
    T = attns[0].shape[-1]
    rollout = torch.eye(T)
    for a in attns:
        a = a[0]
        a = 0.5 * a + 0.5 * torch.eye(T)
        a = a / a.sum(dim=-1, keepdim=True)
        rollout = a @ rollout
    cls_row = rollout[0, 1:]                      # attention to 98 patch tokens
    n = (T - 1) // 2
    pb_map = cls_row[:n].reshape(7, 7)
    ot_map = cls_row[n:].reshape(7, 7)
    share_pb = float(pb_map.sum() / cls_row.sum())
    share_ot = float(ot_map.sum() / cls_row.sum())

    def up(m):
        m = m.view(1, 1, 7, 7)
        m = F.interpolate(m, size=(out_size, out_size), mode="bilinear",
                          align_corners=False)[0, 0]
        m = m.numpy()
        return m / m.max() if m.max() > 0 else m

    return up(pb_map), up(ot_map), share_pb, share_ot, float(torch.sigmoid(logit))
