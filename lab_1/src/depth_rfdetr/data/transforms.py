"""Geometry-consistent augmentation."""
import math

import torch

from depth_rfdetr.geometry import multibin_target, wrap_to_pi


def horizontal_flip(sample: dict, bins: int = 12) -> dict:
    """Mirror a sample (returns a new dict); applying it twice restores the original.

    x -> -x maps yaw ry -> pi - ry and so alpha -> pi - alpha. P2's principal point becomes W - cx and its
    x-translation flips sign, so a mirrored 3D point projects onto the mirrored pixel.
    """
    t = dict(sample["targets"])
    boxes, center = t["boxes2d"].clone(), t["center3d"].clone()
    boxes[:, 0] = 1.0 - boxes[:, 0]
    center[:, 0] = 1.0 - center[:, 0]
    alpha = torch.tensor([wrap_to_pi(math.pi - a) for a in t["alpha"].tolist()], dtype=torch.float32)
    coded = [multibin_target(a, bins) for a in alpha.tolist()]
    t.update(
        boxes2d=boxes, center3d=center, alpha=alpha,
        orient_bin=torch.tensor([b for b, _ in coded], dtype=torch.long),
        orient_res=torch.tensor([r for _, r in coded], dtype=torch.float32),
    )
    p2 = sample["p2"].clone()
    p2[2] = float(sample["image"].shape[-1]) - p2[2]
    p2[3] = -p2[3]
    out = dict(sample)
    out.update(
        image=sample["image"].flip(-1), p2=p2, targets=t, flip=not sample["flip"],
        depth_map_target=sample["depth_map_target"].flip(-1), depth_map_mask=sample["depth_map_mask"].flip(-1),
    )
    return out
