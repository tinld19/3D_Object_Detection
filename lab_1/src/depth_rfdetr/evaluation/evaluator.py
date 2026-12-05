"""End-to-end KITTI AP40 (3D and BEV) evaluation of a trained model on a split."""
from __future__ import annotations

import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from depth_rfdetr.config import ExperimentConfig
from depth_rfdetr.constants import TARGET_CLASSES
from depth_rfdetr.data import KittiMono3DDataset, collate_mono3d
from depth_rfdetr.data.kitti_io import read_labels, read_split
from depth_rfdetr.engine.inference import decode_predictions

from . import kitti_metrics
from .depth_metrics import depth_map_metrics

IOU_THRESHOLDS = {"Car": [0.7, 0.5], "Pedestrian": [0.5], "Cyclist": [0.5]}
LIMITATIONS = [
    "DontCare regions are not suppressed via 2D-IoU overlap; detections there count as false positives.",
    "Matching is single-pass score-greedy, not the devkit's per-threshold overlap-greedy matching.",
    "Evaluated on the held-out Chen val split, not the KITTI test server.",
]


def assemble_gt(label_path: Path, width: int, height: int) -> list[dict]:
    """Ground truth with raw (un-remapped) class names so neighbour/DontCare rules in the evaluator apply."""
    gts = []
    for label in read_labels(label_path, width, height, remap=False):
        h, w, l = label["dimensions"]
        x, y, z = label["location"]
        gts.append({
            "box": (h, w, l, x, y, z, label["rotation_y"]), "class": label["class_name"],
            "difficulty": kitti_metrics.object_difficulty(
                label["bbox_height_raw"], label["occlusion"], label["truncation"]),
        })
    return gts


@torch.no_grad()
def evaluate_model(model, cfg: ExperimentConfig, device: str, split: str = "val", limit: int | None = None,
                   batch_size: int = 4, score_thr: float = 0.05, nms_iou: float | None = None) -> dict:
    """Run the model over a split and return AP tables plus depth-map metrics (when a depth branch exists)."""
    d = cfg.data
    stems = read_split(Path(d.split_dir) / f"{split}.txt")
    stems = stems[:limit] if limit else stems
    ds = KittiMono3DDataset(d.image_dir, d.label_dir, d.calib_dir, stems=stems, image_size=d.image_size,
                            feature_size=model.feature_size(d.image_size), flip_prob=0.0, depth_min=d.depth_min,
                            depth_max=d.depth_max, depth_bins=d.depth_bins, orient_bins=d.orient_bins)
    loader = DataLoader(ds, batch_size=batch_size, collate_fn=collate_mono3d, num_workers=d.num_workers)
    model.eval()
    classes = list(TARGET_CLASSES)
    images, depth_stats = [], []
    start = time.time()
    for step, batch in enumerate(loader, 1):
        if step == 1 or step % 50 == 0 or step == len(loader):
            print(f"  [eval] inference batch {step}/{len(loader)} ({time.time() - start:.0f}s)", flush=True)
        out = model(batch["image"].to(device), batch["p2"].to(device))
        preds = decode_predictions(out, batch["p2"], d.image_size, score_thr, nms_iou=nms_iou)
        if out["depth_map"] is not None:
            depth_stats.append(depth_map_metrics(out["depth_map"].cpu(), batch["depth_map_target"],
                                                 batch["depth_map_mask"], d.depth_bins, d.depth_min, d.depth_max))
        for stem, orig, pred in zip(batch["stem"], batch["orig_size"].tolist(), preds):
            gts = assemble_gt(Path(d.label_dir) / f"{stem}.txt", orig[0], orig[1])
            images.append({"preds": [{"score": p["score"], "box": p["box"], "class": classes[p["class"]]}
                                     for p in pred], "gts": gts})
    print(f"  [eval] computing AP over {len(images)} images ...", flush=True)
    ap_start = time.time()
    result = kitti_metrics.evaluate(images, classes, {c: IOU_THRESHOLDS[c] for c in classes}, ["3d", "bev"])
    print(f"  [eval] AP computed in {time.time() - ap_start:.0f}s", flush=True)
    report = {"split": split, "num_images": len(images), "result": result, "limitations": LIMITATIONS,
              "table": kitti_metrics.format_table(result, cfg.model.fusion)}
    valid = [s for s in depth_stats if s["num_pixels"] > 0]
    if valid:
        total = sum(s["num_pixels"] for s in valid)
        report["depth"] = {k: sum(s[k] * s["num_pixels"] for s in valid) / total
                           for k in ("abs_rel", "rmse", "delta1", "delta2", "delta3")}
    return report
