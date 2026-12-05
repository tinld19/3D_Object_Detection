import tempfile
import unittest
from pathlib import Path

import torch

from depth_rfdetr.config import ExperimentConfig
from depth_rfdetr.evaluation import benchmark_latency, count_flops, depth_map_metrics, evaluate_model, kitti_metrics
from depth_rfdetr.evaluation.evaluator import assemble_gt
from depth_rfdetr.geometry import bin_values
from depth_rfdetr.models import DepthRFDETR

from .helpers import make_kitti

SIZE = (128, 416)


class TestKittiMetrics(unittest.TestCase):
    def test_perfect_predictions_give_full_ap(self):
        box = (1.5, 1.6, 3.9, 0.0, 1.7, 20.0, 0.0)
        images = [{"preds": [{"score": 0.9, "box": box, "class": "Car"}],
                   "gts": [{"box": box, "class": "Car", "difficulty": 0}]}] * 3
        res = kitti_metrics.evaluate(images, ["Car"], {"Car": [0.7]}, ["3d", "bev"])
        self.assertGreater(res["Car"]["3d"][0.7]["easy"], 0.99)
        self.assertGreater(res["Car"]["bev"][0.7]["easy"], 0.99)
        self.assertIn("100.00", kitti_metrics.format_table(res, "x"))

    def test_missed_objects_give_zero_ap(self):
        box = (1.5, 1.6, 3.9, 0.0, 1.7, 20.0, 0.0)
        images = [{"preds": [], "gts": [{"box": box, "class": "Car", "difficulty": 0}]}]
        res = kitti_metrics.evaluate(images, ["Car"], {"Car": [0.7]}, ["3d"])
        self.assertEqual(res["Car"]["3d"][0.7]["easy"], 0.0)

    def test_difficulty_levels(self):
        self.assertEqual(kitti_metrics.object_difficulty(41, 0, 0.1), 0)
        self.assertEqual(kitti_metrics.object_difficulty(30, 1, 0.2), 1)
        self.assertIsNone(kitti_metrics.object_difficulty(24, 0, 0.0))


class TestEvaluateEquivalence(unittest.TestCase):
    """The IoU cache and distance shortcut must not change any AP value."""

    def test_matches_uncached_reference(self):
        import random
        rng = random.Random(0)

        def box():
            return (1.5, rng.uniform(1.4, 1.9), rng.uniform(3.5, 4.5), rng.uniform(-6, 6), 1.7,
                    rng.uniform(8, 40), rng.uniform(-3, 3))

        images = []
        for _ in range(12):
            gts = [{"box": box(), "class": "Car", "difficulty": rng.choice([0, 1, 2, None])} for _ in range(4)]
            preds = [{"score": rng.random(), "class": "Car",
                      "box": (g["box"][:3] + tuple(v + rng.uniform(-0.5, 0.5) for v in g["box"][3:6]) + (g["box"][6],))}
                     for g in gts] + [{"score": rng.random(), "class": "Car", "box": box()} for _ in range(6)]
            images.append({"preds": preds, "gts": gts})
        got = kitti_metrics.evaluate(images, ["Car"], {"Car": [0.5, 0.7]}, ["3d", "bev"])
        for metric, fn, conv in (("3d", kitti_metrics.iou_3d, lambda b: b), ("bev", kitti_metrics.bev_iou, kitti_metrics._to_bev)):
            for thr in (0.5, 0.7):
                for name, level in (("easy", 0), ("moderate", 1), ("hard", 2)):
                    flags, n = [], 0
                    for im in images:
                        f, ng = kitti_metrics.match_image(
                            [{"score": p["score"], "box": conv(p["box"])} for p in im["preds"]],
                            [{"box": conv(g["box"]), "class": g["class"], "difficulty": g["difficulty"]} for g in im["gts"]],
                            fn, thr, level, "Car", kitti_metrics.NEIGHBOURS)
                        flags += f
                        n += ng
                    self.assertAlmostEqual(got["Car"][metric][thr][name], kitti_metrics.ap40(flags, n), places=9)

    def test_far_boxes_have_zero_iou(self):
        a = (1.5, 1.6, 3.9, 0.0, 1.7, 10.0, 0.0)
        b = (1.5, 1.6, 3.9, 30.0, 1.7, 10.0, 0.0)
        self.assertEqual(kitti_metrics.iou_3d(a, b), 0.0)
        self.assertEqual(kitti_metrics.bev_iou(kitti_metrics._to_bev(a), kitti_metrics._to_bev(b)), 0.0)


class TestDepthMetrics(unittest.TestCase):
    def test_exact_prediction_has_zero_error(self):
        target = torch.full((1, 4, 4), 80)
        target[:, 1:3, 1:3] = 20
        values = bin_values(80, 2.0, 60.0, torch.zeros(1))
        pred = values[target.clamp(max=79)]
        m = depth_map_metrics(pred, target, torch.ones(1, 4, 4, dtype=torch.bool))
        self.assertAlmostEqual(m["abs_rel"], 0.0, places=6)
        self.assertAlmostEqual(m["delta1"], 1.0)
        self.assertEqual(m["num_pixels"], 4)

    def test_no_foreground_returns_nan(self):
        m = depth_map_metrics(torch.ones(1, 2, 2), torch.full((1, 2, 2), 80), torch.ones(1, 2, 2, dtype=torch.bool))
        self.assertTrue(m["abs_rel"] != m["abs_rel"])


class TestEvaluator(unittest.TestCase):
    def test_assemble_gt_keeps_raw_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_kitti(Path(tmp))
            gts = assemble_gt(Path(d["label_dir"]) / "000000.txt", 1242, 375)
        self.assertEqual([g["class"] for g in gts], ["Car", "Pedestrian", "Van"])

    def test_evaluate_model_end_to_end_on_untrained_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_kitti(Path(tmp))
            cfg = ExperimentConfig.from_dict({"data": {**d, "image_size": list(SIZE), "num_workers": 0},
                                              "model": {"fusion": "add", "num_queries": 10}})
            model = DepthRFDETR(cfg.model, cfg.data, torch.ones(3, 3))
            report = evaluate_model(model, cfg, "cpu", "val", batch_size=2, score_thr=0.0)
        self.assertEqual(report["num_images"], 2)
        self.assertIn("Car", report["result"])
        self.assertIn("abs_rel", report["depth"])
        self.assertIn("3D AP", report["table"])


class TestProfiling(unittest.TestCase):
    def test_latency_and_flops(self):
        from depth_rfdetr.config import DataConfig, ModelConfig
        model = DepthRFDETR(ModelConfig(num_queries=10), DataConfig(), torch.ones(3, 3))
        out = benchmark_latency(model, SIZE, "cpu", warmup=1, iters=2)
        self.assertGreater(out["latency_ms"], 0)
        self.assertGreater(out["fps"], 0)
        self.assertGreater(count_flops(model, SIZE), 0)


if __name__ == "__main__":
    unittest.main()
