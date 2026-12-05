import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from depth_rfdetr.config import ExperimentConfig
from depth_rfdetr.engine import predict_image
from depth_rfdetr.engine.visualize import cuboid_corners, depth_heatmap, draw_detections, project_corners
from depth_rfdetr.geometry import project_center
from depth_rfdetr.models import DepthRFDETR

from .helpers import make_kitti

P2 = [721.5, 0, 609.5, 44.8, 0, 721.5, 172.8, 0.2, 0, 0, 1, 0.003]
BOX = (1.5, 1.6, 3.9, -2.0, 1.7, 20.0, 0.3)


class TestCuboid(unittest.TestCase):
    def test_dimensions_are_preserved(self):
        c = cuboid_corners(BOX)
        self.assertAlmostEqual(float(np.linalg.norm(c[0] - c[1])), 1.6, places=5)  # width
        self.assertAlmostEqual(float(np.linalg.norm(c[0] - c[3])), 3.9, places=5)  # length
        self.assertAlmostEqual(float(np.linalg.norm(c[0] - c[4])), 1.5, places=5)  # height

    def test_bottom_centre_is_box_location(self):
        c = cuboid_corners(BOX)
        self.assertTrue(np.allclose(c[:4].mean(axis=0), BOX[3:6], atol=1e-6))

    def test_top_is_above_bottom(self):
        c = cuboid_corners(BOX)
        self.assertTrue((c[4:, 1] < c[:4, 1]).all())  # KITTI y points down

    def test_projection_matches_centre_projection(self):
        pts = project_corners(cuboid_corners(BOX), P2)
        u, v = project_center(*BOX[3:6], P2)
        self.assertAlmostEqual(float(pts[:4, 0].mean()), u, delta=40)
        self.assertAlmostEqual(float(pts[:4, 1].mean()), v, delta=20)

    def test_corners_behind_camera_are_nan(self):
        pts = project_corners(cuboid_corners((1.5, 1.6, 3.9, 0.0, 1.7, -5.0, 0.0)), P2)
        self.assertTrue(np.isnan(pts).all())


class TestDrawing(unittest.TestCase):
    def test_draw_changes_pixels_and_keeps_input(self):
        img = Image.new("RGB", (1242, 375), (0, 0, 0))
        det = {"score": 0.9, "class": 0, "box": BOX, "box2d": (600, 160, 700, 230)}
        out = draw_detections(img, [det], P2, (1.0, 1.0))
        self.assertGreater(np.asarray(out).sum(), 0)
        self.assertEqual(np.asarray(img).sum(), 0)

    def test_heatmap_size_and_extremes(self):
        h = depth_heatmap(np.array([[2.0, 60.0]]), (10, 4), 2.0, 60.0)
        self.assertEqual(h.size, (10, 4))
        arr = np.asarray(h)
        self.assertGreater(arr[0, 0, 0], arr[0, 0, 2])   # near end is red
        self.assertGreater(arr[0, -1, 2], arr[0, -1, 0])  # far end is blue


class TestPredictImage(unittest.TestCase):
    def test_end_to_end_on_untrained_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = make_kitti(Path(tmp))
            cfg = ExperimentConfig.from_dict({"data": {**d, "image_size": [128, 416]},
                                              "model": {"fusion": "add", "num_queries": 10}})
            model = DepthRFDETR(cfg.model, cfg.data, torch.ones(3, 3))
            res = predict_image(model, cfg, Path(d["image_dir"]) / "000000.png",
                                Path(d["calib_dir"]) / "000000.txt", "cpu", score_thr=0.0)
        self.assertEqual(res["image"].size, (1242, 375))
        self.assertEqual(len(res["detections"]), 10)
        self.assertEqual(res["depth_map"].ndim, 2)
        self.assertAlmostEqual(res["scale"][0], 1242 / 416)
        draw_detections(res["image"], res["detections"], res["p2"], res["scale"])


if __name__ == "__main__":
    unittest.main()
