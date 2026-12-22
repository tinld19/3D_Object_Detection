"""RGB-depth feature fusion strategies compared in the proposal (all map ([B,C,h,w], [B,C,h,w]) -> [B,C,h,w])."""
import torch
import torch.nn as nn


class AddFusion(nn.Module):
    """RF-DETR + Depth variant: project depth features and add them to the RGB features."""

    def __init__(self, channels: int):
        super().__init__()
        self.proj = nn.Conv2d(channels, channels, 1)
        self.norm = nn.GroupNorm(32, channels)

    def forward(self, rgb, depth):
        return self.norm(rgb + self.proj(depth))


class ConcatConvFusion(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(2 * channels, channels, 1), nn.GroupNorm(32, channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, channels, 3, padding=1), nn.GroupNorm(32, channels),
        )

    def forward(self, rgb, depth):
        return rgb + self.conv(torch.cat([rgb, depth], dim=1))


class CrossAttnFusion(nn.Module):
    """RGB tokens (queries) attend to depth tokens (keys/values)."""

    def __init__(self, channels: int, heads: int = 8):
        super().__init__()
        self.attn = nn.MultiheadAttention(channels, heads, batch_first=True)
        self.norm = nn.LayerNorm(channels)

    def forward(self, rgb, depth):
        b, c, h, w = rgb.shape
        q = rgb.flatten(2).transpose(1, 2)
        kv = depth.flatten(2).transpose(1, 2)
        out = self.norm(q + self.attn(q, kv, kv, need_weights=False)[0])
        return out.transpose(1, 2).reshape(b, c, h, w)


class GatedFusion(nn.Module):
    """Adaptive gate g in (0,1) per channel and position: out = g*rgb + (1-g)*depth."""

    def __init__(self, channels: int):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(2 * channels, channels, 3, padding=1), nn.Sigmoid())
        self.proj = nn.Conv2d(channels, channels, 1)
        self.norm = nn.GroupNorm(32, channels)

    def forward(self, rgb, depth):
        g = self.gate(torch.cat([rgb, depth], dim=1))
        return self.norm(g * rgb + (1 - g) * self.proj(depth))


class GatedResidualFusion(nn.Module):
    """Residual gated fusion: out = rgb + g * proj(depth), with ``proj`` zero-initialised.

    ``GatedFusion`` replaces the pretrained RF-DETR features by a normalised 50/50 mix with randomly initialised depth
    features, so training starts away from the pretrained solution. Here the module is the identity on the RGB
    features at initialisation and learns how much depth to add, and where.
    """

    def __init__(self, channels: int):
        super().__init__()
        self.gate = nn.Sequential(nn.Conv2d(2 * channels, channels, 3, padding=1), nn.Sigmoid())
        self.proj = nn.Conv2d(channels, channels, 1)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, rgb, depth):
        g = self.gate(torch.cat([rgb, depth], dim=1))
        return rgb + g * self.proj(depth)


_FUSIONS = {"add": AddFusion, "concat_conv": ConcatConvFusion, "cross_attn": CrossAttnFusion,
            "gated": GatedFusion, "gated_res": GatedResidualFusion}


def build_fusion(name: str, channels: int) -> nn.Module:
    if name not in _FUSIONS:
        raise ValueError(f"fusion must be one of {tuple(_FUSIONS)}, got {name!r}")
    return _FUSIONS[name](channels)
