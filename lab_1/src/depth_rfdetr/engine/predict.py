"""Single-image inference: load image + calibration, run the model, return KITTI-style 3D detections."""
from __future__ import annotations

from pathlib import Path

import torch
from PIL import Image

from depth_rfdetr.config import ExperimentConfig
from depth_rfdetr.data.kitti_io import read_p2
from depth_rfdetr.geometry import rescale_p2

from .inference import decode_predictions


@torch.no_grad()
def predict_image(model, cfg: ExperimentConfig, image_path: str | Path, calib_path: str | Path, device: str,
                  score_thr: float = 0.3, nms_iou: float | None = None, max_det: int = 50) -> dict:
    """Returns {"image": PIL original, "p2": original P2, "detections": [...], "depth_map": ndarray|None, "scale"}.

    Each detection: score, class (index into TARGET_CLASSES), box=(h,w,l,x,y,z,ry) in camera metres/radians and
    box2d in *model-input* pixels. ``scale`` maps model-input pixels back to the original image.
    """
    size_h, size_w = cfg.data.image_size
    image = Image.open(image_path).convert("RGB")
    orig_w, orig_h = image.size
    p2_orig = read_p2(Path(calib_path))
    p2_in = torch.tensor(rescale_p2(p2_orig, (orig_w, orig_h), (size_w, size_h)), dtype=torch.float32)[None]
    pixels = torch.frombuffer(bytearray(image.resize((size_w, size_h)).tobytes()), dtype=torch.uint8)
    pixels = pixels.view(size_h, size_w, 3).permute(2, 0, 1).float().div(255.0)[None]
    model.eval()
    out = model(pixels.to(device), p2_in.to(device))
    dets = decode_predictions(out, p2_in, (size_h, size_w), score_thr, max_det, nms_iou)[0]
    depth = out["depth_map"][0].float().cpu().numpy() if out["depth_map"] is not None else None
    return {"image": image, "p2": p2_orig, "detections": dets, "depth_map": depth,
            "scale": (orig_w / size_w, orig_h / size_h)}
