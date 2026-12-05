"""KITTI monocular 3D dataset: native non-square resize, DETR-style normalised targets, foreground depth maps."""
from __future__ import annotations

import math
import random
from pathlib import Path

import torch
from torch.utils.data import Dataset

from depth_rfdetr.constants import CLASS_TO_ID, TARGET_CLASSES
from depth_rfdetr.geometry import (alpha_from_ry, depth_bin, multibin_target, project_center,
                                   rescale_p2)

from .kitti_io import read_image_size, read_labels, read_p2, read_split
from .transforms import horizontal_flip

TARGET_KEYS = ("labels", "boxes2d", "center3d", "depth", "dims", "alpha", "orient_bin", "orient_res")
_LONG_KEYS = ("labels", "orient_bin")


_TARGET_SHAPES = {"labels": (0,), "boxes2d": (0, 4), "center3d": (0, 2), "depth": (0,), "dims": (0, 3),
                  "alpha": (0,), "orient_bin": (0,), "orient_res": (0,)}


def empty_targets() -> dict:
    return {k: torch.zeros(_TARGET_SHAPES[k], dtype=torch.long if k in _LONG_KEYS else torch.float32)
            for k in TARGET_KEYS}


def foreground_depth_targets(objects: list[dict], image_size: tuple[int, int], feature_size: tuple[int, int],
                             depth_min: float, depth_max: float, bins: int):
    """Paint object-wise foreground LID bins (background = ``bins``) and the supervision mask.

    ``image_size`` is (width, height), ``feature_size`` is (height, width). Nearer objects are painted last so
    they occlude farther ones. Boxes whose depth is out of range are masked out of the loss.
    """
    img_w, img_h = image_size
    fh, fw = feature_size
    target = torch.full((fh, fw), bins, dtype=torch.long)
    mask = torch.ones((fh, fw), dtype=torch.bool)
    for obj in sorted(objects, key=lambda o: o["location"][2], reverse=True):
        x, y, w, h = obj["bbox"]
        left = max(0, min(fw - 1, math.floor(x * fw / img_w)))
        top = max(0, min(fh - 1, math.floor(y * fh / img_h)))
        right = max(left + 1, min(fw, math.ceil((x + w) * fw / img_w)))
        bottom = max(top + 1, min(fh, math.ceil((y + h) * fh / img_h)))
        index = depth_bin(obj["location"][2], depth_min, depth_max, bins)
        if index is None:
            mask[top:bottom, left:right] = False
        else:
            target[top:bottom, left:right] = index
            mask[top:bottom, left:right] = True
    return target, mask


def compute_mean_dims(samples: list[dict]) -> torch.Tensor:
    """Per-class mean (h, w, l) over training labels, ordered as TARGET_CLASSES -> [C, 3]."""
    sums = {c: [0.0, 0.0, 0.0] for c in TARGET_CLASSES}
    counts = {c: 0 for c in TARGET_CLASSES}
    for s in samples:
        for o in s["labels"]:
            counts[o["class_name"]] += 1
            for i, v in enumerate(o["dimensions"]):
                sums[o["class_name"]][i] += v
    rows = [[v / counts[c] for v in sums[c]] if counts[c] else [1.0, 1.0, 1.0] for c in TARGET_CLASSES]
    return torch.tensor(rows, dtype=torch.float32)


class KittiMono3DDataset(Dataset):
    """One sample per KITTI image; images without valid objects yield empty targets."""

    def __init__(self, image_dir, label_dir, calib_dir, stems: list[str] | None = None,
                 image_size: tuple[int, int] = (384, 1280), feature_size: tuple[int, int] = (24, 80),
                 flip_prob: float = 0.0, depth_min: float = 2.0, depth_max: float = 60.0,
                 depth_bins: int = 80, orient_bins: int = 12) -> None:
        self.image_size = tuple(image_size)
        self.feature_size = tuple(feature_size)
        self.flip_prob, self.orient_bins = flip_prob, orient_bins
        self.depth_cfg = (depth_min, depth_max, depth_bins)
        image_dir, label_dir, calib_dir = Path(image_dir), Path(label_dir), Path(calib_dir)
        stems = stems if stems is not None else sorted(p.stem for p in image_dir.glob("*.png"))
        self.samples = []
        for stem in stems:
            paths = (image_dir / f"{stem}.png", label_dir / f"{stem}.txt", calib_dir / f"{stem}.txt")
            if not all(p.exists() for p in paths):
                continue
            width, height = read_image_size(paths[0])
            self.samples.append({
                "stem": stem, "image": paths[0], "width": width, "height": height,
                "p2": read_p2(paths[2]), "labels": read_labels(paths[1], width, height),
            })
        if not self.samples:
            raise FileNotFoundError("No valid KITTI samples were found.")

    def __len__(self) -> int:
        return len(self.samples)

    def _targets(self, s: dict) -> dict:
        w, h = s["width"], s["height"]
        if not s["labels"]:
            return empty_targets()
        rows = {k: [] for k in TARGET_KEYS}
        for o in s["labels"]:
            x, y, z = o["location"]
            bx, by, bw, bh = o["bbox"]
            u, v = project_center(x, y, z, s["p2"])
            alpha = alpha_from_ry(o["rotation_y"], x, z)
            b, r = multibin_target(alpha, self.orient_bins)
            rows["labels"].append(CLASS_TO_ID[o["class_name"]])
            rows["boxes2d"].append([(bx + bw / 2) / w, (by + bh / 2) / h, bw / w, bh / h])
            rows["center3d"].append([u / w, v / h])
            rows["depth"].append(z)
            rows["dims"].append(o["dimensions"])
            rows["alpha"].append(alpha)
            rows["orient_bin"].append(b)
            rows["orient_res"].append(r)
        return {k: torch.tensor(rows[k], dtype=torch.long if k in _LONG_KEYS else torch.float32)
                for k in TARGET_KEYS}

    def __getitem__(self, index: int) -> dict:
        from PIL import Image

        s = self.samples[index]
        w, h = s["width"], s["height"]
        size_h, size_w = self.image_size
        with Image.open(s["image"]) as source:
            pixels = source.convert("RGB").resize((size_w, size_h))
            image = torch.frombuffer(bytearray(pixels.tobytes()), dtype=torch.uint8).view(size_h, size_w, 3)
        image = image.permute(2, 0, 1).float() / 255.0
        depth_target, depth_mask = foreground_depth_targets(
            s["labels"], (w, h), self.feature_size, *self.depth_cfg)
        sample = {
            "stem": s["stem"], "image": image,
            "p2": torch.tensor(rescale_p2(s["p2"], (w, h), (size_w, size_h)), dtype=torch.float32),
            "orig_size": torch.tensor([w, h]), "targets": self._targets(s),
            "depth_map_target": depth_target, "depth_map_mask": depth_mask, "flip": False,
        }
        if self.flip_prob > 0 and random.random() < self.flip_prob:
            sample = horizontal_flip(sample, self.orient_bins)
        return sample
