"""Linear-increasing discretisation (LID) of metric depth, as used by MonoDETR/CaDDN."""
import math

import torch


def _delta(depth_min: float, depth_max: float, bins: int) -> float:
    return 2 * (depth_max - depth_min) / (bins * (bins + 1))


def bin_value(index: int, depth_min: float = 2.0, depth_max: float = 60.0, bins: int = 80) -> float:
    """Lower depth edge of bin ``index``."""
    return depth_min + _delta(depth_min, depth_max, bins) * index * (index + 1) / 2


def depth_bin(depth: float, depth_min: float = 2.0, depth_max: float = 60.0, bins: int = 80) -> int | None:
    """LID bin of a metric depth, or None when outside [depth_min, depth_max]."""
    if not depth_min <= depth <= depth_max:
        return None
    index = math.floor(-0.5 + 0.5 * math.sqrt(1 + 8 * (depth - depth_min) / _delta(depth_min, depth_max, bins)))
    return min(bins - 1, max(0, index))


def bin_values(bins: int, depth_min: float, depth_max: float, like: torch.Tensor) -> torch.Tensor:
    """All bin values as a tensor matching ``like``'s dtype/device."""
    return torch.tensor([bin_value(i, depth_min, depth_max, bins) for i in range(bins)],
                        dtype=like.dtype, device=like.device)
