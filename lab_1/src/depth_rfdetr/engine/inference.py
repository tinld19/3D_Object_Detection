"""Decode the last decoder layer into KITTI-style 3D boxes."""
from __future__ import annotations

import torch

from depth_rfdetr.geometry import backproject_center, multibin_decode, ry_from_alpha


def _iou_xyxy(a, b) -> float:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def nms_2d(detections: list[dict], iou_threshold: float) -> list[dict]:
    """Per-class greedy 2D NMS; each detection needs 'class', 'score' and 'box2d' (x1,y1,x2,y2)."""
    by_class: dict[int, list[dict]] = {}
    for d in detections:
        by_class.setdefault(d["class"], []).append(d)
    kept = []
    for items in by_class.values():
        chosen: list[dict] = []
        for item in sorted(items, key=lambda d: d["score"], reverse=True):
            if all(_iou_xyxy(item["box2d"], c["box2d"]) <= iou_threshold for c in chosen):
                chosen.append(item)
        kept.extend(chosen)
    return kept


@torch.no_grad()
def decode_predictions(outputs: dict, p2: torch.Tensor, image_size: tuple[int, int], score_thr: float = 0.05,
                       max_det: int = 50, nms_iou: float | None = None) -> list[list[dict]]:
    """Per image: list of {score, class, box=(h,w,l,x,y,z,ry), box2d} sorted by score.

    ``p2`` [B,12] and ``image_size`` (H, W) must refer to the same (resized) image the model saw.
    """
    img_h, img_w = image_size
    layer = outputs["aux"][-1]
    score, cls = layer["logits"].sigmoid().max(-1)
    bin_idx = layer["orient_bin"].argmax(-1)
    bin_res = layer["orient_res"].gather(-1, bin_idx[..., None]).squeeze(-1)
    bins = layer["orient_bin"].shape[-1]
    results = []
    for b in range(score.shape[0]):
        p2_b = [float(v) for v in p2[b]]
        dets = []
        for n in torch.nonzero(score[b] >= score_thr).flatten().tolist():
            z = float(layer["depth"][b, n])
            u, v = float(layer["center3d"][b, n, 0]) * img_w, float(layer["center3d"][b, n, 1]) * img_h
            x, y = backproject_center(u, v, z, p2_b)
            alpha = multibin_decode(int(bin_idx[b, n]), float(bin_res[b, n]), bins)
            h, w, l = (float(t) for t in layer["dims"][b, n])
            cx, cy, bw, bh = (float(t) for t in layer["boxes2d"][b, n])
            dets.append({
                "score": float(score[b, n]), "class": int(cls[b, n]), "box": (h, w, l, x, y, z, ry_from_alpha(alpha, x, z)),
                "box2d": ((cx - bw / 2) * img_w, (cy - bh / 2) * img_h, (cx + bw / 2) * img_w, (cy + bh / 2) * img_h),
            })
        if nms_iou is not None:
            dets = nms_2d(dets, nms_iou)
        dets.sort(key=lambda d: d["score"], reverse=True)
        results.append(dets[:max_det])
    return results
