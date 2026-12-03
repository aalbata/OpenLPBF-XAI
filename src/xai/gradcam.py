"""Grad-CAM (Selvaraju et al., 2017) for the unimodal models.

The composed image-to-prediction model (frozen encoder + trained head) is
differentiable end to end, so Grad-CAM is computed at the final
convolutional feature map (7x7) with respect to the defect logit, then
upsampled to input resolution.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model: torch.nn.Module, target_module: torch.nn.Module):
        self.model = model
        self._fmap = None
        self._grad = None
        target_module.register_forward_hook(self._save_fmap)

    def _save_fmap(self, module, inp, out):
        self._fmap = out
        if out.requires_grad:
            out.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self._grad = grad

    def __call__(self, x: torch.Tensor, out_size: int = 224) -> tuple[np.ndarray, float]:
        """Returns (cam[H,W] in [0,1], defect probability)."""
        self.model.zero_grad(set_to_none=True)
        x = x.unsqueeze(0).clone().requires_grad_(True)
        logit, _ = self.model(x)
        logit.backward()
        w = self._grad.mean(dim=(2, 3), keepdim=True)          # 1,C,1,1
        cam = F.relu((w * self._fmap).sum(dim=1, keepdim=True))  # 1,1,7,7
        cam = F.interpolate(cam, size=(out_size, out_size),
                            mode="bilinear", align_corners=False)
        cam = cam[0, 0].detach().numpy()
        if cam.max() > 0:
            cam = cam / cam.max()
        return cam, float(torch.sigmoid(logit))
