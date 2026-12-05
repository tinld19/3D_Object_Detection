"""3D prediction heads on decoder hidden states, plus the inverse-variance depth ensemble."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

GEO_REL_SIGMA = 0.15  # relative std of the geometric (pinhole) depth
MAP_REL_SIGMA = 0.10  # relative std of the depth-map depth
_EPS = 1e-6


def _mlp(d_in: int, d_hidden: int, d_out: int) -> nn.Sequential:
    return nn.Sequential(nn.Linear(d_in, d_hidden), nn.ReLU(inplace=True), nn.Linear(d_hidden, d_out))


class Heads3D(nn.Module):
    """Predicts 3D-centre offset, depth (value + uncertainty), per-class dim residuals and multibin yaw."""

    def __init__(self, num_classes: int, mean_dims: torch.Tensor, orient_bins: int = 12, d_model: int = 256):
        super().__init__()
        mean_dims = torch.as_tensor(mean_dims, dtype=torch.float32)
        if mean_dims.shape != (num_classes, 3):
            raise ValueError(f"mean_dims must be [{num_classes}, 3], got {tuple(mean_dims.shape)}")
        self.num_classes, self.orient_bins = num_classes, orient_bins
        self.register_buffer("mean_dims", mean_dims)
        self.center_head = _mlp(d_model, d_model, 2)  # offset of the 3D centre from the 2D box centre (logit space)
        self.depth_head = _mlp(d_model, d_model, 2)  # (d_reg, d_sigma)
        self.dims_head = _mlp(d_model, d_model, num_classes * 3)
        self.orient_head = _mlp(d_model, d_model, orient_bins * 2)
        nn.init.zeros_(self.center_head[-1].weight)
        nn.init.zeros_(self.center_head[-1].bias)

    def forward(self, hidden: torch.Tensor, boxes2d: torch.Tensor, logits: torch.Tensor) -> dict:
        b, n, _ = hidden.shape
        box_xy = boxes2d[..., :2].clamp(1e-4, 1 - 1e-4)
        center3d = torch.sigmoid(torch.logit(box_xy) + self.center_head(hidden))
        depth_raw = self.depth_head(hidden)
        dims_all = self.mean_dims.view(1, 1, -1, 3) + self.dims_head(hidden).view(b, n, self.num_classes, 3)
        cls = logits.argmax(-1)
        dims = dims_all.gather(2, cls[..., None, None].expand(b, n, 1, 3)).squeeze(2)
        orient = self.orient_head(hidden)
        return {
            "center3d": center3d,
            "d_reg": F.softplus(depth_raw[..., 0]) + _EPS,
            "d_sigma": F.softplus(depth_raw[..., 1]) + _EPS,
            "dims": dims, "dims_all": dims_all,
            "orient_bin": orient[..., : self.orient_bins], "orient_res": orient[..., self.orient_bins:],
        }


def depth_ensemble(d_reg, d_geo, d_map, d_sigma):
    """Inverse-variance fusion of regressed, geometric and (optional) depth-map depth. Returns (depth, weights)."""
    sources = {"reg": (d_reg, d_sigma), "geo": (d_geo, GEO_REL_SIGMA * d_geo)}
    if d_map is not None:
        sources["map"] = (d_map, MAP_REL_SIGMA * d_map)
    inv = {k: 1.0 / (s.clamp_min(_EPS) ** 2) for k, (_, s) in sources.items()}
    total = sum(inv.values())
    weights = {k: v / total for k, v in inv.items()}
    return sum(weights[k] * sources[k][0] for k in sources), weights
