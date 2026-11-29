import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest


class ArchBDispatchTest(unittest.TestCase):
    def _patch(self, fake_predict):
        import eval_3d
        import torch
        from mono3d_model import MonoDetr3D

        original_predict, original_make = MonoDetr3D.predict, eval_3d._make_b_fns
        MonoDetr3D.predict = fake_predict
        eval_3d._make_b_fns = lambda args, dev: (
            lambda x: torch.zeros(1, 256, 4, 4), lambda x: [{"boxes2d": torch.zeros(0, 4)}])

        def restore():
            MonoDetr3D.predict = original_predict
            eval_3d._make_b_fns = original_make

        return restore

    def test_predict_arch_b_returns_dims_location_yaw_score_name(self):
        import argparse
        from PIL import Image
        from mono3d_model import MonoDetr3D

        def fake_predict(self, f0, proposals, p2, image_size, score_thr=0.05, mode=None):
            return [[{"score": 0.9, "class": 0, "box": (1.5, 1.6, 3.9, 1.0, 1.7, 20.0, 0.1)}]]

        restore = self._patch(fake_predict)
        try:
            mean_dims = [[1.5, 1.6, 3.9], [1.7, 0.6, 0.8]]
            model = MonoDetr3D(2, mean_dims, feature_mode="fusion", num_queries=4, decoder_layers=1)
            state = {
                "arch": "b", "classes": ["Car", "Pedestrian"], "mean_dims": mean_dims,
                "feature_mode": "fusion", "image_size": (32, 32), "num_queries": 4,
                "decoder_layers": 1, "state_dict": model.state_dict(),
            }
            args = argparse.Namespace(rfdetr_checkpoint=Path("rf.pth"), confidence=0.5)
            image = Image.new("RGB", (64, 32))
            p2 = [700.0, 0.0, 32.0, 0.0, 0.0, 700.0, 16.0, 0.0, 0.0, 0.0, 1.0, 0.0]

            from infer_3d import _predict_arch_b
            out = _predict_arch_b(args, state, "cpu", image, p2, 64, 32)
        finally:
            restore()

        self.assertEqual(1, len(out))
        dims, location, yaw, score, name = out[0]
        self.assertEqual((1.5, 1.6, 3.9), dims)
        self.assertEqual((1.0, 1.7, 20.0), location)
        self.assertAlmostEqual(0.1, yaw)
        self.assertAlmostEqual(0.9, score)
        self.assertEqual("Car", name)

    def test_predict_arch_b_normalizes_dict_mean_dims(self):
        import argparse
        from PIL import Image
        from mono3d_model import MonoDetr3D

        def fake_predict(self, f0, proposals, p2, image_size, score_thr=0.05, mode=None):
            return [[]]

        restore = self._patch(fake_predict)
        try:
            md = {"Car": [1.5, 1.6, 3.9], "Pedestrian": [1.7, 0.6, 0.8]}
            model = MonoDetr3D(2, [md["Car"], md["Pedestrian"]], feature_mode="fusion",
                               num_queries=4, decoder_layers=1)
            state = {
                "arch": "b", "classes": ["Car", "Pedestrian"], "mean_dims": md,
                "feature_mode": "fusion", "image_size": (32, 32), "num_queries": 4,
                "decoder_layers": 1, "state_dict": model.state_dict(),
            }
            args = argparse.Namespace(rfdetr_checkpoint=Path("rf.pth"), confidence=0.5)
            image = Image.new("RGB", (64, 32))
            p2 = [700.0, 0.0, 32.0, 0.0, 0.0, 700.0, 16.0, 0.0, 0.0, 0.0, 1.0, 0.0]

            from infer_3d import _predict_arch_b
            out = _predict_arch_b(args, state, "cpu", image, p2, 64, 32)
        finally:
            restore()
        self.assertEqual([], out)

    def test_predict_arch_b_rejects_pre_refinement_embed_head_checkpoint_before_load_state_dict(self):
        import argparse
        import torch
        from PIL import Image
        from mono3d_model import MonoDetr3D

        def fake_predict(self, f0, proposals, p2, image_size, score_thr=0.05, mode=None):
            return [[]]

        restore = self._patch(fake_predict)
        load_calls = []
        original_load = MonoDetr3D.load_state_dict
        MonoDetr3D.load_state_dict = lambda self, *a, **k: load_calls.append(True)
        try:
            state = {
                "classes": ["Car", "Pedestrian"], "mean_dims": [[1.5, 1.6, 3.9], [1.7, 0.6, 0.8]],
                "feature_mode": "fusion", "image_size": (32, 32), "num_queries": 4,
                "decoder_layers": 1,
                "state_dict": {"depth_predictor.embed_head.weight": torch.zeros(1)},
            }
            args = argparse.Namespace(rfdetr_checkpoint=Path("rf.pth"), confidence=0.5)
            image = Image.new("RGB", (64, 32))
            p2 = [700.0, 0.0, 32.0, 0.0, 0.0, 700.0, 16.0, 0.0, 0.0, 0.0, 1.0, 0.0]

            from infer_3d import _predict_arch_b
            with self.assertRaises(SystemExit) as ctx:
                _predict_arch_b(args, state, "cpu", image, p2, 64, 32)
        finally:
            MonoDetr3D.load_state_dict = original_load
            restore()
        self.assertEqual(load_calls, [])
        message = str(ctx.exception)
        self.assertIn("embed_head", message)
        self.assertIn("pre-refinement", message)

    def test_main_draws_cuboid_for_arch_b_checkpoint(self):
        import sys
        import torch
        from PIL import Image
        from mono3d_model import MonoDetr3D

        def fake_predict(self, f0, proposals, p2, image_size, score_thr=0.05, mode=None):
            return [[{"score": 0.9, "class": 0, "box": (1.5, 1.6, 3.9, 1.0, 1.7, 20.0, 0.1)}]]

        restore = self._patch(fake_predict)
        try:
            with TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                image_path, calib_path = tmp / "image.png", tmp / "calib.txt"
                Image.new("RGB", (64, 32)).save(image_path)
                calib_path.write_text("P2: 700 0 32 0 0 700 16 0 0 0 1 0\n")
                rfdetr_path, output_path = tmp / "rf.pth", tmp / "out.png"
                rfdetr_path.touch()

                mean_dims = [[1.5, 1.6, 3.9], [1.7, 0.6, 0.8]]
                model = MonoDetr3D(2, mean_dims, feature_mode="fusion", num_queries=4, decoder_layers=1)
                three_d_path = tmp / "b.pt"
                torch.save({"arch": "b", "classes": ["Car", "Pedestrian"], "mean_dims": mean_dims,
                           "feature_mode": "fusion", "image_size": (32, 32), "num_queries": 4,
                           "decoder_layers": 1, "state_dict": model.state_dict()}, three_d_path)

                import infer_3d
                argv = ["infer_3d.py", "--image", str(image_path), "--calib", str(calib_path),
                       "--rfdetr-checkpoint", str(rfdetr_path), "--3d-checkpoint", str(three_d_path),
                       "--output", str(output_path), "--device", "cpu"]
                original_argv = sys.argv
                sys.argv = argv
                try:
                    infer_3d.main()
                finally:
                    sys.argv = original_argv
                self.assertTrue(output_path.is_file())
        finally:
            restore()


class CuboidProjectionTest(unittest.TestCase):
    def test_project_cuboid_returns_eight_finite_points_for_kitti_bottom_centre_box(self):
        from infer_3d import project_cuboid

        points = project_cuboid(
            [2.0, 2.0, 4.0],
            [0.0, 2.0, 10.0],
            0.25,
            [100.0, 0.0, 50.0, 0.0, 0.0, 100.0, 50.0, 0.0, 0.0, 0.0, 1.0, 0.0],
        )

        self.assertEqual(8, len(points))
        self.assertTrue(all(math.isfinite(value) for point in points for value in point))

    def test_checkpoint_match_detects_a_different_rfdetr_artifact(self):
        from infer_3d import checkpoint_matches

        with TemporaryDirectory() as directory:
            first, second = Path(directory) / "first.pth", Path(directory) / "second.pth"
            first.touch()
            second.touch()

            self.assertTrue(checkpoint_matches(str(first), first))
            self.assertFalse(checkpoint_matches(str(first), second))


if __name__ == "__main__":
    unittest.main()
