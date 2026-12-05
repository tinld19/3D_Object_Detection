"""Camera projection helpers using the KITTI 3x4 P2 matrix stored as a 12-value row-major list."""


def rescale_p2(p2: list[float], orig_size: tuple[int, int], in_size: tuple[int, int]) -> list[float]:
    """Rescale P2 for an image resize; sizes are (width, height)."""
    sx = in_size[0] / orig_size[0]
    sy = in_size[1] / orig_size[1]
    out = list(p2)
    for i in (0, 1, 2, 3):
        out[i] *= sx
    for i in (4, 5, 6, 7):
        out[i] *= sy
    return out


def geometric_depth(f_y: float, phys_height: float, box_height_px: float) -> float:
    """Pinhole depth from object height: z = f_y * H / h_px."""
    return f_y * phys_height / max(box_height_px, 1.0)


def project_center(x: float, y: float, z: float, p2: list[float]) -> tuple[float, float]:
    w = p2[8] * x + p2[9] * y + p2[10] * z + p2[11]
    u = (p2[0] * x + p2[1] * y + p2[2] * z + p2[3]) / w
    v = (p2[4] * x + p2[5] * y + p2[6] * z + p2[7]) / w
    return u, v


def backproject_center(u: float, v: float, z: float, p2: list[float]) -> tuple[float, float]:
    """Solve camera-frame (x, y) from pixel (u, v) and depth z under P2."""
    a11, a12 = p2[0] - u * p2[8], p2[1] - u * p2[9]
    a21, a22 = p2[4] - v * p2[8], p2[5] - v * p2[9]
    b1 = -(p2[2] - u * p2[10]) * z - (p2[3] - u * p2[11])
    b2 = -(p2[6] - v * p2[10]) * z - (p2[7] - v * p2[11])
    det = a11 * a22 - a12 * a21
    return (b1 * a22 - a12 * b2) / det, (a11 * b2 - a21 * b1) / det
