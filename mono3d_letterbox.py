"""Letterbox wrapper for the frozen RF-DETR/DINOv2 branch.

RF-DETR/DINOv2 only accepts square input. These helpers pad a (possibly
non-square) image batch to a centered square before handing it to the frozen
backbone/proposal source, then crop/un-letterbox the result back to the
input's true aspect ratio. Always applied unconditionally: mathematically a
no-op whenever the input is already square (top=left=0, scale=1).
"""

import torch
import torch.nn.functional as F


def letterbox_to_square(images):
    """Pad a [B,3,H,W] batch to a centered square [B,3,S,S] (S=max(H,W)), zero-padded.

    Returns (padded, (top, left, H, W)) so crop_from_letterbox can invert it.
    """
    b, c, h, w = images.shape
    s = max(h, w)
    top, left = (s - h) // 2, (s - w) // 2
    out = images.new_zeros(b, c, s, s)
    out[:, :, top:top + h, left:left + w] = images
    return out, (top, left, h, w)


def crop_from_letterbox(feature_map, orig_hw, feature_size):
    """Crop a square feature map back to the true (H, W) region, then resample to feature_size."""
    top, left, h, w = orig_hw
    s = feature_map.shape[-1]
    scale = s / max(h, w)
    ft, fl = round(top * scale), round(left * scale)
    fh_crop, fw_crop = max(1, round(h * scale)), max(1, round(w * scale))
    cropped = feature_map[:, :, ft:ft + fh_crop, fl:fl + fw_crop]
    return F.interpolate(cropped, size=feature_size, mode="bilinear", align_corners=False)


def unletterbox_boxes(boxes_cxcywh_norm, orig_hw):
    """Convert normalized cxcywh boxes from the padded square frame to the true (H, W) frame."""
    top, left, h, w = orig_hw
    s = max(h, w)
    cx, cy, bw, bh = boxes_cxcywh_norm.unbind(-1)
    px, py, pw, ph = cx * s, cy * s, bw * s, bh * s
    out_cx, out_cy = (px - left) / w, (py - top) / h
    out_w, out_h = pw / w, ph / h
    return torch.stack([out_cx, out_cy, out_w, out_h], dim=-1)


def wrap_feature_fn(feature_fn):
    """Pad to square before calling a frozen square-only feature extractor; crop the
    returned square feature grid back to the input's true (proportional) aspect ratio.
    A no-op whenever the input is already square."""
    def wrapped(images):
        padded, orig_hw = letterbox_to_square(images)
        square_feat = feature_fn(padded)
        top, left, h, w = orig_hw
        s = max(h, w)
        side = square_feat.shape[-1]
        feature_size = (max(1, round(side * h / s)), max(1, round(side * w / s)))
        return crop_from_letterbox(square_feat, orig_hw, feature_size)
    return wrapped


def wrap_proposal_fn(proposal_fn):
    """Pad to square before calling a frozen square-only proposal source; un-letterbox
    each returned detection's boxes2d back to the input's true frame. A no-op whenever
    the input is already square."""
    def wrapped(images):
        padded, orig_hw = letterbox_to_square(images)
        detections = proposal_fn(padded)
        out = []
        for det in detections:
            det = dict(det)
            det["boxes2d"] = unletterbox_boxes(det["boxes2d"], orig_hw)
            out.append(det)
        return out
    return wrapped
