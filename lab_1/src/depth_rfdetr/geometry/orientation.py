"""Observation angle / yaw conversions and multibin orientation coding."""
import math


def wrap_to_pi(angle: float) -> float:
    """Wrap to [-pi, pi)."""
    return (angle + math.pi) % (2 * math.pi) - math.pi


def ray_angle(x: float, z: float) -> float:
    return math.atan2(x, z)


def alpha_from_ry(ry: float, x: float, z: float) -> float:
    return wrap_to_pi(ry - ray_angle(x, z))


def ry_from_alpha(alpha: float, x: float, z: float) -> float:
    return wrap_to_pi(alpha + ray_angle(x, z))


def multibin_target(alpha: float, bins: int = 12) -> tuple[int, float]:
    """(bin index, residual relative to the bin centre)."""
    width = 2 * math.pi / bins
    alpha = wrap_to_pi(alpha)
    index = min(bins - 1, int((alpha + math.pi) // width))
    center = -math.pi + (index + 0.5) * width
    return index, alpha - center


def multibin_decode(bin_index: int, residual: float, bins: int = 12) -> float:
    width = 2 * math.pi / bins
    return wrap_to_pi(-math.pi + (bin_index + 0.5) * width + residual)
