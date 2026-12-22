import math
import tempfile
import unittest
from pathlib import Path

from depth_rfdetr.evaluation import devkit_metrics, evaluate_kitti_dirs, kitti_metrics, kitti_txt

N = 50  # AP40 needs well over 40 ground truths to reach 1.0 (the devkit samples 41 recall points)
THR = {"Car": [0.7], "Pedestrian": [0.5], "Cyclist": [0.5]}
BBOX = (100.0, 100.0, 150.0, 200.0)  # 2D height 100: valid at every difficulty
SMALL_BBOX = (300.0, 100.0, 310.0, 120.0)  # 2D height 20: below every minimum height


def box(x=0.0, z=20.0):
    return (1.7, 0.6, 0.8, x, 1.7, z, 0.0)


def gt(cls="Pedestrian", x=0.0, z=20.0, bbox=BBOX):
    return {"class": cls, "box": box(x, z), "bbox": bbox, "occlusion": 0, "truncation": 0.0}


def det(cls="Pedestrian", x=0.0, z=20.0, score=0.9, bbox=BBOX):
    return {"class": cls, "box": box(x, z), "bbox": bbox, "score": score}


def score(images, cls="Pedestrian", level="moderate", **kw):
    result = devkit_metrics.evaluate(images, [cls], THR, ["3d"], **kw)
    return result[cls]["3d"][THR[cls][0]][level]


def legacy_score(images, cls="Pedestrian", level="moderate"):
    legacy = []
    for im in images:
        gts = [{"box": g["box"], "class": g["class"],
                "difficulty": kitti_metrics.object_difficulty(g["bbox"][3] - g["bbox"][1], g["occlusion"],
                                                              g["truncation"])} for g in im["gts"]]
        legacy.append({"preds": im["preds"], "gts": gts})
    return kitti_metrics.evaluate(legacy, [cls], THR, ["3d"])[cls]["3d"][THR[cls][0]][level]


class TestDevkitAP(unittest.TestCase):
    def test_perfect_predictions_give_full_ap(self):
        images = [{"preds": [det(score=0.9 - i * 0.001)], "gts": [gt()]} for i in range(N)]
        for level in ("easy", "moderate", "hard"):
            self.assertAlmostEqual(score(images, level=level), 1.0)

    def test_no_ground_truth_is_nan(self):
        self.assertTrue(math.isnan(score([{"preds": [det()], "gts": []}])))

    def test_person_sitting_single_detection_is_not_a_false_positive(self):
        images = [{"preds": [det(score=0.9 - i * 0.001), det(x=5.0, score=0.95)],
                   "gts": [gt(), gt("Person_sitting", x=5.0)]} for i in range(N)]
        self.assertAlmostEqual(score(images), 1.0)

    def test_person_sitting_duplicate_detection_is_a_false_positive(self):
        """The devkit lets an ignored GT absorb one detection; the second is a false positive."""
        images = [{"preds": [det(score=0.9 - i * 0.001), det(x=5.0, score=0.95), det(x=5.0, score=0.94)],
                   "gts": [gt(), gt("Person_sitting", x=5.0)]} for i in range(N)]
        self.assertAlmostEqual(legacy_score(images), 1.0)  # the legacy matcher swallows both
        self.assertLess(score(images), 0.9)

    def test_small_unmatched_detection_is_ignored_but_tall_one_is_not(self):
        base = [{"preds": [det(score=0.9 - i * 0.001)], "gts": [gt()]} for i in range(N)]
        small = [{"preds": im["preds"] + [det(x=8.0, score=0.95, bbox=SMALL_BBOX)], "gts": im["gts"]} for im in base]
        tall = [{"preds": im["preds"] + [det(x=8.0, score=0.95)], "gts": im["gts"]} for im in base]
        self.assertAlmostEqual(score(small), 1.0)
        self.assertLess(score(tall), 0.9)

    def test_dontcare_only_suppresses_when_enabled(self):
        dc_box = (400.0, 100.0, 500.0, 300.0)
        extra = det(x=8.0, score=0.95, bbox=(410.0, 120.0, 480.0, 280.0))
        images = [{"preds": [det(score=0.9 - i * 0.001), extra], "gts": [gt()], "dontcare": [dc_box]}
                  for i in range(N)]
        self.assertLess(score(images), 0.9)
        self.assertAlmostEqual(score(images, dontcare=True), 1.0)

    def test_hard_gt_does_not_count_as_missed_at_easy(self):
        hard = {**gt(x=5.0), "occlusion": 2}
        images = [{"preds": [det(score=0.9 - i * 0.001)], "gts": [gt(), hard]} for i in range(N)]
        self.assertAlmostEqual(score(images, level="easy"), 1.0)
        self.assertLess(score(images, level="hard"), 1.0)  # at hard the second GT is valid and missed


class TestMatching(unittest.TestCase):
    OVERLAPS = [[0.65, 0.55], [0.70, 0.0]]  # det A (0.9) overlaps P1 and P2, det B (0.8) overlaps only P1

    def test_devkit_assigns_per_ground_truth_by_overlap(self):
        tp, fp, fn, _ = devkit_metrics.compute_statistics(
            self.OVERLAPS, [0.9, 0.8], [0, 0], [0, 0], 0.5, thresh=0.0, compute_fp=True)
        self.assertEqual((tp, fp, fn), (2, 0, 0))

    def test_legacy_score_greedy_loses_one_match(self):
        table = {("A", "P1"): 0.65, ("A", "P2"): 0.55, ("B", "P1"): 0.70, ("B", "P2"): 0.0}
        gts = [{"box": "P1", "class": "Pedestrian", "difficulty": 0}, {"box": "P2", "class": "Pedestrian", "difficulty": 0}]
        preds = [{"box": "A", "score": 0.9}, {"box": "B", "score": 0.8}]
        flags, _ = kitti_metrics.match_image(preds, gts, lambda p, g: table[(p, g)], 0.5, 0, "Pedestrian",
                                             kitti_metrics.NEIGHBOURS)
        self.assertEqual(sum(1 for _, ok in flags if ok), 1)

    def test_thresholds_follow_recall_steps(self):
        scores = [0.99 - 0.01 * i for i in range(80)]
        thresholds = devkit_metrics.get_thresholds(scores, 80)
        self.assertEqual(len(thresholds), 41)
        self.assertEqual(thresholds[0], scores[0])


class TestKittiTxt(unittest.TestCase):
    def test_round_trip_and_dir_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            label_dir, pred_dir = Path(tmp) / "label", Path(tmp) / "pred"
            label_dir.mkdir()
            pred_dir.mkdir()
            stems = []
            for i in range(N):
                stem = f"{i:06d}"
                stems.append(stem)
                (label_dir / f"{stem}.txt").write_text(
                    "Car 0.00 0 -1.57 100.00 100.00 200.00 180.00 1.60 1.70 4.00 1.00 1.60 20.00 0.10\n"
                    "Pedestrian 0.00 0 0.20 300.00 100.00 340.00 200.00 1.70 0.60 0.80 -3.00 1.70 15.00 0.30\n"
                    "DontCare -1 -1 -10 500.00 100.00 600.00 200.00 -1 -1 -1 -1000 -1000 -1000 -10\n")
                dets = [{"class": 0, "box": (1.6, 1.7, 4.0, 1.0, 1.6, 20.0, 0.1), "box2d": (100.0, 100.0, 200.0, 180.0),
                         "score": 0.9 - i * 0.001},
                        {"class": 1, "box": (1.7, 0.6, 0.8, -3.0, 1.7, 15.0, 0.3), "box2d": (300.0, 100.0, 340.0, 200.0),
                         "score": 0.9 - i * 0.001}]
                kitti_txt.write_predictions(pred_dir / f"{stem}.txt", dets)
            gts, dontcare = kitti_txt.read_ground_truth(label_dir / "000000.txt")
            self.assertEqual([g["class"] for g in gts], ["Car", "Pedestrian"])
            self.assertEqual(dontcare, [(500.0, 100.0, 600.0, 200.0)])
            result = evaluate_kitti_dirs(pred_dir, label_dir, stems)
        self.assertAlmostEqual(result["Car"]["3d"][0.7]["moderate"], 1.0, places=5)
        self.assertAlmostEqual(result["Pedestrian"]["bev"][0.5]["hard"], 1.0, places=5)

    def test_alpha_is_consistent_with_rotation_y(self):
        line = kitti_txt.format_prediction({"box": (1.5, 1.6, 3.9, 2.0, 1.0, 10.0, 0.5), "box2d": (0, 0, 10, 10),
                                           "score": 0.8}, "Car")
        fields = line.split()
        self.assertAlmostEqual(float(fields[3]), 0.5 - math.atan2(2.0, 10.0), places=3)
        self.assertEqual(fields[-1], "0.800000")


if __name__ == "__main__":
    unittest.main()
