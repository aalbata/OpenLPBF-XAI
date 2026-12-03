"""Annotation-grounded plausibility metrics for saliency maps.

All metrics compare a nonnegative saliency map (H x W, model input space)
against the ground-truth boxes of the same modality, scaled into the same
space. They quantify whether an explanation concentrates on regions a human
annotator marked, which is a plausibility check, not a proof of causal
faithfulness.

Metrics:
- mass_in_boxes: fraction of total saliency mass inside the box union.
  Reference value under a uniform map = box area fraction, reported
  alongside, plus their ratio (concentration).
- pointing_game: 1 if the saliency argmax falls inside any box.
- iou_equal_area: binarize the map at the threshold that selects exactly as
  many pixels as the box union covers, then IoU with the box union. This
  avoids the arbitrariness of a fixed threshold.
- iou_at_half_max: classic IoU after thresholding at 0.5 * max.
"""

from __future__ import annotations

import numpy as np


def boxes_to_mask(boxes, src_wh, dst_hw) -> np.ndarray:
    """Scale boxes from source image size (w, h) to a (H, W) binary mask."""
    W, H = src_wh
    h, w = dst_hw
    mask = np.zeros((h, w), dtype=bool)
    for (x1, y1, x2, y2) in boxes:
        a = int(np.floor(x1 * w / W))
        b = int(np.floor(y1 * h / H))
        c = int(np.ceil(x2 * w / W))
        d = int(np.ceil(y2 * h / H))
        mask[max(b, 0):min(d, h), max(a, 0):min(c, w)] = True
    return mask


def saliency_metrics(sal: np.ndarray, mask: np.ndarray) -> dict:
    sal = np.asarray(sal, dtype=np.float64)
    sal = np.clip(sal, 0.0, None)
    total = sal.sum()
    area_frac = float(mask.mean())
    out = {"box_area_frac": area_frac}
    if total <= 0 or not mask.any():
        out.update({"mass_in_boxes": np.nan, "concentration": np.nan,
                    "pointing_game": np.nan, "iou_equal_area": np.nan,
                    "iou_at_half_max": np.nan})
        return out

    mass = float(sal[mask].sum() / total)
    out["mass_in_boxes"] = mass
    out["concentration"] = mass / area_frac if area_frac > 0 else np.nan

    iy, ix = np.unravel_index(int(sal.argmax()), sal.shape)
    out["pointing_game"] = float(mask[iy, ix])

    k = int(mask.sum())
    thresh = np.partition(sal.ravel(), sal.size - k)[sal.size - k]
    pred_eq = sal >= thresh
    out["iou_equal_area"] = float(
        (pred_eq & mask).sum() / max((pred_eq | mask).sum(), 1))

    pred_hm = sal >= 0.5 * sal.max()
    out["iou_at_half_max"] = float(
        (pred_hm & mask).sum() / max((pred_hm | mask).sum(), 1))
    return out
