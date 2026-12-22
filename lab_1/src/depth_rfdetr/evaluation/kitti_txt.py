"""KITTI txt label/result files: write predictions, read raw ground truth (incl. DontCare) and re-score a result dir.

Writing predictions in the official format lets the same detections be scored by the KITTI devkit, which is the
reference the in-repo evaluator is cross-checked against.
"""
import math
from pathlib import Path

from depth_rfdetr.constants import TARGET_CLASSES
from depth_rfdetr.geometry import wrap_to_pi


def format_prediction(det: dict, class_name: str) -> str:
    """One KITTI result line; ``det`` has box=(h,w,l,x,y,z,ry), box2d=(x1,y1,x2,y2) in original pixels, score."""
    h, w, l, x, y, z, ry = det["box"]
    alpha = wrap_to_pi(ry - math.atan2(x, z))
    x1, y1, x2, y2 = det["box2d"]
    return (f"{class_name} -1 -1 {alpha:.4f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
            f"{h:.2f} {w:.2f} {l:.2f} {x:.2f} {y:.2f} {z:.2f} {ry:.4f} {det['score']:.6f}")


def write_predictions(path: Path, dets: list[dict], class_names=TARGET_CLASSES) -> None:
    """Write one frame (an empty file when there are no detections, as the devkit expects)."""
    lines = [format_prediction(d, class_names[d["class"]] if isinstance(d["class"], int) else d["class"])
             for d in dets]
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def _parse(line: str):
    f = line.split()
    if len(f) < 15:
        return None
    return {
        "class": f[0], "truncation": float(f[1]), "occlusion": int(float(f[2])),
        "bbox": tuple(float(v) for v in f[4:8]),
        "box": (float(f[8]), float(f[9]), float(f[10]), float(f[11]), float(f[12]), float(f[13]), float(f[14])),
        "score": float(f[15]) if len(f) > 15 else 1.0,
    }


def read_ground_truth(path: Path) -> tuple[list[dict], list[tuple]]:
    """(gts, dontcare_bboxes) with raw class names and unclipped 2D boxes, as the devkit reads them."""
    gts, dontcare = [], []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        rec = _parse(line)
        if rec is None:
            continue
        if rec["class"] == "DontCare":
            dontcare.append(rec["bbox"])
        else:
            gts.append(rec)
    return gts, dontcare


def read_predictions(path: Path, classes=TARGET_CLASSES) -> list[dict]:
    """Detections of the evaluated classes from a KITTI result file (a missing file means no detections)."""
    path = Path(path)
    if not path.exists():
        return []
    dets = []
    for line in path.read_text(encoding="utf-8").splitlines():
        rec = _parse(line)
        if rec is not None and rec["class"] in classes:
            dets.append(rec)
    return dets


def load_image(label_path: Path, pred_path: Path) -> dict:
    gts, dontcare = read_ground_truth(label_path)
    return {"preds": read_predictions(pred_path), "gts": gts, "dontcare": dontcare}
