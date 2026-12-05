"""Depth-map quality on foreground pixels (Abs Rel, RMSE, delta thresholds)."""
from __future__ import annotations

import torch

from depth_rfdetr.geometry import bin_values


def depth_map_metrics(depth_map: torch.Tensor, target_bins: torch.Tensor, mask: torch.Tensor, bins: int = 80,
                      depth_min: float = 2.0, depth_max: float = 60.0) -> dict[str, float]:
    """Compare predicted metres [B,h,w] with painted GT bins over foreground (in-range, supervised) pixels.

    The GT is the object-painted LID bin value (bin lower edge), i.e. the same supervision the branch is trained on.
    Returns NaNs when no foreground pixel exists.
    """
    fg = mask & (target_bins < bins)
    if not bool(fg.any()):
        nan = float("nan")
        return {"abs_rel": nan, "rmse": nan, "delta1": nan, "delta2": nan, "delta3": nan, "num_pixels": 0}
    values = bin_values(bins, depth_min, depth_max, depth_map)
    gt = values[target_bins.clamp(max=bins - 1)][fg]
    pred = depth_map[fg]
    ratio = torch.maximum(pred / gt, gt / pred)
    return {
        "abs_rel": float(((pred - gt).abs() / gt).mean()),
        "rmse": float(((pred - gt) ** 2).mean().sqrt()),
        "delta1": float((ratio < 1.25).float().mean()),
        "delta2": float((ratio < 1.25 ** 2).float().mean()),
        "delta3": float((ratio < 1.25 ** 3).float().mean()),
        "num_pixels": int(fg.sum()),
    }
