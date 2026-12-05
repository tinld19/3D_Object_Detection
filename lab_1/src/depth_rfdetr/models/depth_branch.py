"""Foreground-aware depth branch operating on RF-DETR projector features (MonoDETR-style LID bins)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from depth_rfdetr.geometry import bin_values


def soft_argmax_depth(logits: torch.Tensor, bins: int, depth_min: float, depth_max: float) -> torch.Tensor:
    """Expected depth over foreground bins (background channel dropped): [B,bins+1,h,w] -> [B,h,w]."""
    probs = logits.narrow(1, 0, bins).softmax(dim=1)
    values = bin_values(bins, depth_min, depth_max, probs).view(1, bins, 1, 1)
    return (probs * values).sum(dim=1)


def sine_depth_embed(depth: torch.Tensor, channels: int) -> torch.Tensor:
    """Sinusoidal encoding of metric depth: [B,h,w] -> [B,channels,h,w]."""
    half = channels // 2
    omega = 1.0 / (10000 ** (torch.arange(half, device=depth.device, dtype=depth.dtype) / half))
    angles = depth.unsqueeze(1) * omega.view(1, half, 1, 1)
    return torch.cat([angles.sin(), angles.cos()], dim=1)


class DepthBranch(nn.Module):
    """Predict a depth-bin distribution and derive depth features from it.

    Returns ``logits`` [B,bins+1,h,w], ``depth_map`` [B,h,w] (metres) and ``depth_feat`` [B,C,h,w], which is
    the conv trunk plus a refined sinusoidal embedding of the predicted depth.
    """

    def __init__(self, channels: int = 256, bins: int = 80, depth_min: float = 2.0, depth_max: float = 60.0):
        super().__init__()
        self.channels, self.bins, self.depth_min, self.depth_max = channels, bins, depth_min, depth_max
        self.trunk = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1), nn.GroupNorm(32, channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1), nn.GroupNorm(32, channels), nn.ReLU(inplace=True),
        )
        self.logits_head = nn.Conv2d(channels, bins + 1, 1)
        self.embed_refine = nn.Conv2d(channels, channels, 1)

    def forward(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        trunk = self.trunk(feat)
        logits = self.logits_head(trunk)
        depth_map = soft_argmax_depth(logits, self.bins, self.depth_min, self.depth_max)
        depth_feat = trunk + self.embed_refine(sine_depth_embed(depth_map, self.channels))
        return {"logits": logits, "depth_map": depth_map, "depth_feat": depth_feat}


def sample_depth_at(depth_map: torch.Tensor, points: torch.Tensor) -> torch.Tensor:
    """Bilinearly sample depth_map [B,h,w] at normalised (x,y) points [B,N,2] -> [B,N]."""
    grid = (points * 2.0 - 1.0).unsqueeze(2)
    out = F.grid_sample(depth_map.unsqueeze(1), grid, mode="bilinear", padding_mode="border",
                        align_corners=False)
    return out.view(depth_map.shape[0], -1)
