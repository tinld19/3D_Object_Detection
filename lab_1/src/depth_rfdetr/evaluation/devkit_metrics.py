"""KITTI AP40 following the official devkit procedure (evaluate_object_3d_offline / the SECOND python port).

Differences from the legacy ``kitti_metrics.evaluate`` (one score-greedy pass over detections):

* the devkit loops over **ground truths** and, for every score threshold, picks the unassigned detection with the
  highest overlap (``compute_fp=True``); the thresholds themselves come from a first pass that picks the
  highest-score candidate (``compute_fp=False``);
* every ignored ground truth (neighbour class, or an eval-class object harder than the level) consumes **at most one**
  detection;
* an unmatched detection whose 2D box is shorter than the level's minimum height is ignored, not a false positive;
* DontCare suppression (2D overlap over detection area) is optional, see ``dontcare``.

This is a port written from the devkit's algorithm, not the devkit itself: cross-check it against the official
evaluator on the same KITTI txt files (``scripts/evaluate.py --dump-kitti`` / ``--from-kitti``).
"""
import numpy as np

from .kitti_metrics import bev_iou, iou_3d

MIN_HEIGHT = (40.0, 25.0, 25.0)
MAX_OCCLUSION = (0, 1, 2)
MAX_TRUNCATION = (0.15, 0.30, 0.50)
LEVELS = {"easy": 0, "moderate": 1, "hard": 2}
# Raw label classes that are "don't care" when evaluating the key class (neither TP nor FP).
NEIGHBOUR_CLASS = {"Car": "Van", "Pedestrian": "Person_sitting"}
NO_DETECTION = -10000000.0
N_SAMPLE_PTS = 41


def _box_to_bev(box7):
    h, w, l, x, y, z, ry = box7
    return (x, z, l, w, ry)


def clean_data(cls, gts, dets, level):
    """Devkit ``cleanData``: (ignored_gt, ignored_det, num_valid_gt).

    ignored_gt: 0 valid, 1 ignored (neighbour class / too hard), -1 not relevant to ``cls``.
    ignored_det: 0 valid, 1 ignored when unmatched (2D box shorter than the level's minimum height).
    """
    neighbour = NEIGHBOUR_CLASS.get(cls)
    ignored_gt, num_valid = [], 0
    for g in gts:
        height = g["bbox"][3] - g["bbox"][1]
        if g["class"] == cls:
            too_hard = (g["occlusion"] > MAX_OCCLUSION[level] or g["truncation"] > MAX_TRUNCATION[level]
                        or height <= MIN_HEIGHT[level])
            ignored_gt.append(1 if too_hard else 0)
            num_valid += 0 if too_hard else 1
        elif neighbour is not None and g["class"] == neighbour:
            ignored_gt.append(1)
        else:
            ignored_gt.append(-1)
    ignored_det = [1 if (d["bbox"][3] - d["bbox"][1]) < MIN_HEIGHT[level] else 0 for d in dets]
    return ignored_gt, ignored_det, num_valid


def compute_statistics(overlaps, scores, ignored_gt, ignored_det, min_overlap, thresh=0.0, compute_fp=False,
                       dc_overlaps=None):
    """Devkit ``computeStatistics`` for one image. Returns (tp, fp, fn, tp_scores).

    overlaps: [num_det, num_gt] overlap matrix; scores: [num_det]; dc_overlaps: [num_det, num_dontcare] or None.
    """
    num_det, num_gt = len(scores), len(ignored_gt)
    assigned = [False] * num_det
    below_thresh = [bool(compute_fp and scores[j] < thresh) for j in range(num_det)]
    tp = fp = fn = 0
    tp_scores = []
    for i in range(num_gt):
        if ignored_gt[i] == -1:
            continue
        det_idx, valid, max_overlap, assigned_ignored = -1, NO_DETECTION, 0.0, False
        for j in range(num_det):
            if ignored_det[j] == -1 or assigned[j] or below_thresh[j]:
                continue
            ov = overlaps[j][i]
            if not compute_fp and ov > min_overlap and scores[j] > valid:
                det_idx, valid = j, scores[j]
            elif compute_fp and ov > min_overlap and (ov > max_overlap or assigned_ignored) and ignored_det[j] == 0:
                max_overlap, det_idx, valid, assigned_ignored = ov, j, 1.0, False
            elif compute_fp and ov > min_overlap and valid == NO_DETECTION and ignored_det[j] == 1:
                det_idx, valid, assigned_ignored = j, 1.0, True
        if valid == NO_DETECTION and ignored_gt[i] == 0:
            fn += 1
        elif valid != NO_DETECTION and (ignored_gt[i] == 1 or ignored_det[det_idx] == 1):
            assigned[det_idx] = True  # an ignored GT / ignored detection pair: consumed, counted as nothing
        elif valid != NO_DETECTION:
            tp += 1
            tp_scores.append(scores[det_idx])
            assigned[det_idx] = True
    if compute_fp:
        fp = sum(1 for j in range(num_det)
                 if not (assigned[j] or ignored_det[j] in (-1, 1) or below_thresh[j]))
        if dc_overlaps is not None:
            stuff = 0
            for k in range(len(dc_overlaps[0]) if num_det else 0):
                for j in range(num_det):
                    if assigned[j] or ignored_det[j] in (-1, 1) or below_thresh[j]:
                        continue
                    if dc_overlaps[j][k] > min_overlap:
                        assigned[j] = True
                        stuff += 1
            fp -= stuff
    return tp, fp, fn, tp_scores


def get_thresholds(scores, num_gt, num_sample_pts=N_SAMPLE_PTS):
    """Score thresholds at (roughly) evenly spaced recall levels, as in the devkit."""
    scores = sorted(scores, reverse=True)
    thresholds, current_recall = [], 0.0
    for i, score in enumerate(scores):
        l_recall = (i + 1) / num_gt
        r_recall = (i + 2) / num_gt if i < len(scores) - 1 else l_recall
        if (r_recall - current_recall) < (current_recall - l_recall) and i < len(scores) - 1:
            continue
        thresholds.append(score)
        current_recall += 1.0 / (num_sample_pts - 1)
    return thresholds


def ap40_from_precisions(precisions):
    """Devkit R40: precision envelope over the threshold list, mean of samples 1..40 (recall 0 dropped)."""
    prec = list(precisions) + [0.0] * (N_SAMPLE_PTS - len(precisions))
    for i in range(len(prec) - 1, -1, -1):
        if i + 1 < len(prec):
            prec[i] = max(prec[i], prec[i + 1])
    return sum(prec[1:]) / (N_SAMPLE_PTS - 1)


def _overlap_matrix(iou_fn, dets, gts):
    return [[iou_fn(d, g) for g in gts] for d in dets]


def _dc_overlap(det_bbox, dc_bbox):
    """Intersection over *detection* area (devkit criterion 0)."""
    iw = min(det_bbox[2], dc_bbox[2]) - max(det_bbox[0], dc_bbox[0])
    ih = min(det_bbox[3], dc_bbox[3]) - max(det_bbox[1], dc_bbox[1])
    area = (det_bbox[2] - det_bbox[0]) * (det_bbox[3] - det_bbox[1])
    if iw <= 0 or ih <= 0 or area <= 0:
        return 0.0
    return iw * ih / area


def evaluate(images, classes, iou_thresholds, metrics, dontcare=False):
    """result[class][metric][iou_thr][difficulty_name] = AP40 in [0, 1].

    images: list of {"preds": [{score, box (h,w,l,x,y,z,ry), bbox (x1,y1,x2,y2) in original pixels, class}],
                     "gts": [{box, bbox, class, occlusion, truncation}], "dontcare": [bbox, ...]}
    dontcare: also suppress unmatched detections that fall in DontCare regions (devkit applies this to the 2D-box
    metric only, so it is off by default for 3D/BEV; enable it to measure how much it would matter).
    """
    result = {}
    for cls in classes:
        result[cls] = {}
        per_image = []
        for im in images:
            dets = [p for p in im["preds"] if p["class"] == cls]
            gts = [g for g in im["gts"] if g["class"] == cls or g["class"] == NEIGHBOUR_CLASS.get(cls)]
            per_image.append((dets, gts, im.get("dontcare", [])))
        for metric in metrics:
            if metric == "3d":
                iou_fn, conv = iou_3d, (lambda b: b)
            elif metric == "bev":
                iou_fn, conv = bev_iou, _box_to_bev
            else:
                raise ValueError(f"unknown metric {metric}")
            overlaps = [_overlap_matrix(iou_fn, [conv(d["box"]) for d in dets], [conv(g["box"]) for g in gts])
                        for dets, gts, _ in per_image]
            dc = [[[_dc_overlap(d["bbox"], b) for b in dcs] for d in dets] if (dontcare and dcs and dets) else None
                  for dets, _, dcs in per_image]
            result[cls][metric] = {}
            for thr in iou_thresholds[cls]:
                result[cls][metric][thr] = {}
                for name, level in LEVELS.items():
                    cleaned = [clean_data(cls, gts, dets, level) for dets, gts, _ in per_image]
                    total_gt = sum(c[2] for c in cleaned)
                    if total_gt == 0:
                        result[cls][metric][thr][name] = float("nan")
                        continue
                    scores = [[d["score"] for d in dets] for dets, _, _ in per_image]
                    pooled = []
                    for k in range(len(per_image)):
                        pooled.extend(compute_statistics(overlaps[k], scores[k], cleaned[k][0], cleaned[k][1],
                                                         thr, compute_fp=False)[3])
                    precisions = []
                    for t in get_thresholds(pooled, total_gt):
                        tp = fp = 0
                        for k in range(len(per_image)):
                            a, b, _, _ = compute_statistics(overlaps[k], scores[k], cleaned[k][0], cleaned[k][1],
                                                            thr, thresh=t, compute_fp=True, dc_overlaps=dc[k])
                            tp += a
                            fp += b
                        precisions.append(tp / (tp + fp) if tp + fp > 0 else 0.0)
                    result[cls][metric][thr][name] = ap40_from_precisions(precisions)
    return result
