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

from . import devkit_metrics, kitti_metrics, kitti_txt
from .depth_metrics import depth_map_metrics

IOU_THRESHOLDS = {"Car": [0.7, 0.5], "Pedestrian": [0.5], "Cyclist": [0.5]}
LIMITATIONS = {
    "devkit": [
        "Matching follows the KITTI devkit procedure (per-threshold, overlap-greedy over ground truths); it is a port,"
        " not the devkit itself, and is cross-checked against it on KITTI txt result files.",
        "DontCare suppression is applied only when requested (the devkit uses it for the 2D-box metric, not 3D/BEV).",
        "Evaluated on the held-out Chen val split, not the KITTI test server.",
    ],
    "legacy": [
        "DontCare regions are not suppressed via 2D-IoU overlap; detections there count as false positives.",
        "Matching is single-pass score-greedy, not the devkit's per-threshold overlap-greedy matching.",
        "Evaluated on the held-out Chen val split, not the KITTI test server.",
    ],
}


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
                   batch_size: int = 4, score_thr: float = 0.05, nms_iou: float | None = None,
                   matching: str = "devkit", dontcare: bool = False, dump_dir: Path | None = None) -> dict:
    """Run the model over a split and return AP tables plus depth-map metrics (when a depth branch exists).

    ``matching`` is "devkit" (default) or "legacy" (the original score-greedy matcher). ``dump_dir`` writes every
    frame's detections as a KITTI result txt (original-image pixels) for scoring with the official devkit.
    """
    if matching not in LIMITATIONS:
        raise ValueError(f"matching must be one of {sorted(LIMITATIONS)}")
    if dump_dir is not None:
        Path(dump_dir).mkdir(parents=True, exist_ok=True)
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
        net_h, net_w = d.image_size
        for stem, orig, pred in zip(batch["stem"], batch["orig_size"].tolist(), preds):
            sx, sy = orig[0] / net_w, orig[1] / net_h  # the network input is a plain resize of the original image
            dets = [{"score": p["score"], "box": p["box"], "class": classes[p["class"]],
                     "box2d": (p["box2d"][0] * sx, p["box2d"][1] * sy, p["box2d"][2] * sx, p["box2d"][3] * sy)}
                    for p in pred]
            if dump_dir is not None:
                kitti_txt.write_predictions(Path(dump_dir) / f"{stem}.txt", dets)
            for det in dets:
                det["bbox"] = det["box2d"]
            label_path = Path(d.label_dir) / f"{stem}.txt"
            if matching == "devkit":
                gts, dontcare_boxes = kitti_txt.read_ground_truth(label_path)
                images.append({"preds": dets, "gts": gts, "dontcare": dontcare_boxes})
            else:
                images.append({"preds": dets, "gts": assemble_gt(label_path, orig[0], orig[1])})
    print(f"  [eval] computing AP over {len(images)} images ...", flush=True)
    ap_start = time.time()
    result = score_images(images, classes, matching, dontcare)
    print(f"  [eval] AP computed in {time.time() - ap_start:.0f}s", flush=True)
    report = {"split": split, "num_images": len(images), "result": result, "matching": matching, "dontcare": dontcare,
              "limitations": LIMITATIONS[matching],
              "table": kitti_metrics.format_table(result, cfg.model.fusion)}
    valid = [s for s in depth_stats if s["num_pixels"] > 0]
    if valid:
        total = sum(s["num_pixels"] for s in valid)
        report["depth"] = {k: sum(s[k] * s["num_pixels"] for s in valid) / total
                           for k in ("abs_rel", "rmse", "delta1", "delta2", "delta3")}
    return report


def score_images(images: list[dict], classes, matching: str = "devkit", dontcare: bool = False) -> dict:
    """AP tables for prepared images (see ``devkit_metrics.evaluate`` / ``kitti_metrics.evaluate`` for the format)."""
    thresholds = {c: IOU_THRESHOLDS[c] for c in classes}
    if matching == "devkit":
        return devkit_metrics.evaluate(images, classes, thresholds, ["3d", "bev"], dontcare=dontcare)
    return kitti_metrics.evaluate(images, classes, thresholds, ["3d", "bev"])


def evaluate_kitti_dirs(pred_dir: Path, label_dir: Path, stems: list[str], dontcare: bool = False) -> dict:
    """Score KITTI result txt files against label_2 with the in-repo devkit port (no model needed)."""
    images = [kitti_txt.load_image(Path(label_dir) / f"{s}.txt", Path(pred_dir) / f"{s}.txt") for s in stems]
    return score_images(images, list(TARGET_CLASSES), "devkit", dontcare)
