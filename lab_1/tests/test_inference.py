import unittest

import torch

from depth_rfdetr.engine import decode_predictions, nms_2d
from depth_rfdetr.geometry import project_center

P2 = [721.5, 0, 208, 0, 0, 721.5, 64, 0, 0, 0, 1, 0]


def fake_outputs(depth=20.0, x=2.0, y=1.0, alpha_bin=3):
    u, v = project_center(x, y, depth, P2)
    n = 3
    layer = {
        "logits": torch.full((1, n, 3), -10.0), "boxes2d": torch.tensor([[[0.5, 0.5, 0.1, 0.2]] * n]),
        "center3d": torch.tensor([[[u / 416, v / 128]] * n]), "depth": torch.full((1, n), depth),
        "dims": torch.tensor([[[1.5, 1.6, 3.9]] * n]), "orient_bin": torch.zeros(1, n, 12),
        "orient_res": torch.zeros(1, n, 12),
    }
    layer["logits"][0, 0, 0] = 5.0
    layer["logits"][0, 1, 1] = 2.0
    layer["orient_bin"][..., alpha_bin] = 1.0
    return {"aux": [layer]}


class TestDecode(unittest.TestCase):
    def test_backprojects_to_ground_truth_location(self):
        dets = decode_predictions(fake_outputs(), torch.tensor([P2]), (128, 416))[0]
        h, w, l, x, y, z, _ = dets[0]["box"]
        self.assertAlmostEqual(x, 2.0, places=3)
        self.assertAlmostEqual(y, 1.0, places=3)
        self.assertAlmostEqual(z, 20.0, places=3)
        for got, want in zip((h, w, l), (1.5, 1.6, 3.9)):
            self.assertAlmostEqual(got, want, places=5)

    def test_score_threshold_and_sorting(self):
        dets = decode_predictions(fake_outputs(), torch.tensor([P2]), (128, 416), score_thr=0.5)[0]
        self.assertEqual([d["class"] for d in dets], [0, 1])
        self.assertGreater(dets[0]["score"], dets[1]["score"])

    def test_max_det(self):
        dets = decode_predictions(fake_outputs(), torch.tensor([P2]), (128, 416), score_thr=0.0, max_det=1)[0]
        self.assertEqual(len(dets), 1)


class TestNMS(unittest.TestCase):
    def test_suppresses_same_class_duplicates_only(self):
        a = {"class": 0, "score": 0.9, "box2d": (0, 0, 10, 10)}
        b = {"class": 0, "score": 0.8, "box2d": (1, 1, 10, 10)}
        c = {"class": 1, "score": 0.7, "box2d": (0, 0, 10, 10)}
        kept = nms_2d([a, b, c], 0.5)
        self.assertEqual(sorted((d["class"], d["score"]) for d in kept), [(0, 0.9), (1, 0.7)])


if __name__ == "__main__":
    unittest.main()
