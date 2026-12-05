"""Draw predicted 3D cuboids / 2D boxes and the predicted depth map on an image."""
from __future__ import annotations

import math

import numpy as np
from PIL import Image, ImageDraw

from depth_rfdetr.constants import TARGET_CLASSES
from depth_rfdetr.geometry import project_center

COLORS = {"Car": (255, 80, 60), "Pedestrian": (60, 200, 90), "Cyclist": (70, 140, 255)}
# Cuboid edges over the 8 corners from cuboid_corners(): bottom face, top face, verticals.
_EDGES = [(0, 1), (1, 2), (2, 3), (3, 0), (4, 5), (5, 6), (6, 7), (7, 4), (0, 4), (1, 5), (2, 6), (3, 7)]
_FRONT = [(0, 1), (1, 5), (5, 4), (4, 0)]  # face the object is heading towards (+x' in its own frame)
_MIN_DEPTH = 0.1


def cuboid_corners(box: tuple[float, ...]) -> np.ndarray:
    """8 corners [8,3] in camera coordinates of a KITTI box (h, w, l, x, y, z, ry); (x,y,z) is the bottom centre."""
    h, w, l, x, y, z, ry = box
    xs = np.array([l / 2, l / 2, -l / 2, -l / 2, l / 2, l / 2, -l / 2, -l / 2])
    ys = np.array([0, 0, 0, 0, -h, -h, -h, -h])
    zs = np.array([w / 2, -w / 2, -w / 2, w / 2, w / 2, -w / 2, -w / 2, w / 2])
    c, s = math.cos(ry), math.sin(ry)
    return np.stack([c * xs + s * zs + x, ys + y, -s * xs + c * zs + z], axis=1)


def project_corners(corners: np.ndarray, p2: list[float]) -> np.ndarray:
    """Pixel coordinates [8,2] of the corners; NaN for corners at or behind the camera plane."""
    out = np.full((len(corners), 2), np.nan)
    for i, (x, y, z) in enumerate(corners):
        if z > _MIN_DEPTH:
            out[i] = project_center(float(x), float(y), float(z), p2)
    return out


def draw_detections(image: Image.Image, detections: list[dict], p2_orig: list[float], scale: tuple[float, float],
                    classes=TARGET_CLASSES, draw_2d: bool = True) -> Image.Image:
    """Return a copy of ``image`` with each detection's cuboid (projected with the *original* P2) and label.

    ``scale`` = (original_w / input_w, original_h / input_h) maps the model's 2D boxes back to the original image.
    """
    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for det in detections:
        name = classes[det["class"]]
        color = COLORS.get(name, (255, 255, 0))
        pts = project_corners(cuboid_corners(det["box"]), p2_orig)
        for a, b in _EDGES:
            if not (np.isnan(pts[a]).any() or np.isnan(pts[b]).any()):
                width = 3 if (a, b) in _FRONT or (b, a) in _FRONT else 1
                draw.line([tuple(pts[a]), tuple(pts[b])], fill=color, width=width)
        if draw_2d:
            x1, y1, x2, y2 = det["box2d"]
            draw.rectangle([x1 * scale[0], y1 * scale[1], x2 * scale[0], y2 * scale[1]], outline=color, width=1)
        valid = pts[~np.isnan(pts).any(axis=1)]
        if len(valid):
            top = valid[:, 1].min()
            tx = float(valid[:, 0].min())
            draw.text((tx, max(0.0, top - 12)), f"{name} {det['score']:.2f} {det['box'][5]:.1f}m", fill=color)
    return canvas


def depth_heatmap(depth_map: np.ndarray, size: tuple[int, int], depth_min: float, depth_max: float) -> Image.Image:
    """Colour a [h,w] depth map (metres) with a near=red -> far=blue ramp and resize to ``size`` = (W, H)."""
    t = np.clip((depth_map - depth_min) / max(depth_max - depth_min, 1e-6), 0.0, 1.0)
    rgb = np.stack([255 * (1 - t), 255 * (1 - np.abs(2 * t - 1)), 255 * t], axis=-1).astype(np.uint8)
    return Image.fromarray(rgb).resize(size, Image.BILINEAR)
