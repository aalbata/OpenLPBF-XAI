"""Integrated Gradients (Sundararajan et al., 2017).

Attribution of the defect logit to input pixels, integrated along the
straight path from a baseline to the input. Baseline: zeros in normalized
space, i.e. the ImageNet mean image. Steps are batched through the network.
The completeness gap
|sum(attr) - (F(x) - F(baseline))| / |F(x) - F(baseline)| is returned, so the
quality of the approximation can be reported.
"""

from __future__ import annotations

import numpy as np
import torch


def _saliency(attr: torch.Tensor) -> np.ndarray:
    """Collapse channel attributions to a nonnegative H x W map."""
    return attr.abs().sum(dim=0).detach().numpy()


def integrated_gradients(model, x: torch.Tensor, steps: int = 24):
    """Unimodal IG. Returns (saliency[H,W], completeness_gap, prob).

    The study calls this function with 64 steps (scripts/04_evaluate_xai.py).
    """
    baseline = torch.zeros_like(x)
    alphas = torch.linspace(1.0 / steps, 1.0, steps).view(-1, 1, 1, 1)
    path = baseline + alphas * (x - baseline)
    path.requires_grad_(True)
    logit, _ = model(path)
    logit.sum().backward()
    avg_grad = path.grad.mean(dim=0)
    attr = (x - baseline) * avg_grad

    with torch.no_grad():
        f_x, _ = model(x.unsqueeze(0))
        f_b, _ = model(baseline.unsqueeze(0))
    delta = float(f_x - f_b)
    gap = abs(float(attr.sum()) - delta) / max(abs(delta), 1e-8)
    return _saliency(attr), gap, float(torch.sigmoid(f_x))

