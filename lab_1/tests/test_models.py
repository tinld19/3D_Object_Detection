import unittest

import torch

from depth_rfdetr.config import DataConfig, ModelConfig
from depth_rfdetr.evaluation import count_parameters
from depth_rfdetr.models import DepthRFDETR
from depth_rfdetr.models.depth_branch import DepthBranch, sample_depth_at, soft_argmax_depth
from depth_rfdetr.models.fusion import build_fusion
from depth_rfdetr.models.heads import Heads3D, depth_ensemble

SIZE = (128, 416)
P2 = torch.tensor([[721.5, 0, 208, 0, 0, 721.5, 64, 0, 0, 0, 1, 0]] * 2)


class TestFusion(unittest.TestCase):
    def test_all_strategies_preserve_shape_and_backprop(self):
        for name in ("add", "concat_conv", "cross_attn", "gated", "gated_res"):
            rgb = torch.randn(2, 256, 6, 10, requires_grad=True)
            depth = torch.randn(2, 256, 6, 10, requires_grad=True)
            out = build_fusion(name, 256)(rgb, depth)
            self.assertEqual(out.shape, rgb.shape, name)
            out.sum().backward()
            self.assertIsNotNone(depth.grad, name)

    def test_unknown_strategy(self):
        with self.assertRaises(ValueError):
            build_fusion("nope", 256)


class TestDepthBranch(unittest.TestCase):
    def test_outputs_and_range(self):
        out = DepthBranch(256, 80, 2.0, 60.0)(torch.randn(2, 256, 6, 10))
        self.assertEqual(out["logits"].shape, (2, 81, 6, 10))
        self.assertEqual(out["depth_map"].shape, (2, 6, 10))
        self.assertEqual(out["depth_feat"].shape, (2, 256, 6, 10))
        self.assertTrue(((out["depth_map"] >= 2.0) & (out["depth_map"] <= 60.0)).all())

    def test_soft_argmax_ignores_background_channel(self):
        logits = torch.zeros(1, 81, 2, 2)
        logits[:, 80] = 100.0
        self.assertTrue(torch.isfinite(soft_argmax_depth(logits, 80, 2.0, 60.0)).all())

    def test_sample_depth_at_centre(self):
        dm = torch.full((1, 4, 4), 7.0)
        self.assertAlmostEqual(float(sample_depth_at(dm, torch.tensor([[[0.5, 0.5]]]))), 7.0, places=5)


class TestDepthMapEnsembleSwitch(unittest.TestCase):
    def test_switch_drops_only_the_map_source(self):
        torch.manual_seed(0)
        model = DepthRFDETR(ModelConfig(fusion="add", num_queries=10), DataConfig(image_size=SIZE),
                            torch.ones(3, 3)).eval()
        images, p2 = torch.rand(1, 3, *SIZE), P2[:1]
        with torch.no_grad():
            with_map = model(images, p2)
            model.depth_map_in_ensemble = False
            without = model(images, p2)
        self.assertIn("map", with_map["aux"][-1]["depth_weights"])
        self.assertEqual(set(without["aux"][-1]["depth_weights"]), {"reg", "geo"})
        torch.testing.assert_close(without["depth_map"], with_map["depth_map"])
        torch.testing.assert_close(without["aux"][-1]["logits"], with_map["aux"][-1]["logits"])


class TestHeads(unittest.TestCase):
    def test_shapes(self):
        heads = Heads3D(3, torch.ones(3, 3), 12)
        out = heads(torch.randn(2, 5, 256), torch.rand(2, 5, 4), torch.randn(2, 5, 3))
        self.assertEqual(out["center3d"].shape, (2, 5, 2))
        self.assertEqual(out["dims_all"].shape, (2, 5, 3, 3))
        self.assertEqual(out["orient_bin"].shape, (2, 5, 12))
        self.assertTrue((out["d_sigma"] > 0).all())

    def test_center_starts_at_box_centre(self):
        heads = Heads3D(3, torch.ones(3, 3), 12)
        boxes = torch.rand(1, 4, 4) * 0.8 + 0.1
        out = heads(torch.randn(1, 4, 256), boxes, torch.randn(1, 4, 3))
        self.assertTrue(torch.allclose(out["center3d"], boxes[..., :2], atol=1e-5))

    def test_ensemble_weights_sum_to_one(self):
        d = torch.full((2, 3), 20.0)
        depth, w = depth_ensemble(d, d, d, torch.full((2, 3), 2.0))
        self.assertTrue(torch.allclose(sum(w.values()), torch.ones(2, 3)))
        self.assertTrue(torch.allclose(depth, d, atol=1e-4))

    def test_ensemble_without_depth_map_has_two_sources(self):
        d = torch.full((1, 2), 10.0)
        _, w = depth_ensemble(d, d, None, torch.ones(1, 2))
        self.assertEqual(set(w), {"reg", "geo"})


class TestDetector(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {f: DepthRFDETR(ModelConfig(fusion=f, num_queries=20), DataConfig(), torch.ones(3, 3))
                      for f in ("none", "gated")}

    def test_non_square_forward_baseline(self):
        out = self.models["none"].eval()(torch.rand(2, 3, *SIZE), P2)
        self.assertIsNone(out["depth_logits"])
        layer = out["aux"][-1]
        self.assertEqual(layer["logits"].shape, (2, 20, 3))
        self.assertEqual(layer["depth"].shape, (2, 20))
        self.assertIn("enc", out)

    def test_forward_with_depth_branch(self):
        m = self.models["gated"].eval()
        out = m(torch.rand(2, 3, *SIZE), P2)
        self.assertEqual(out["depth_logits"].shape[:2], (2, 81))
        self.assertEqual(out["depth_logits"].shape[-2:], m.feature_size(SIZE))
        self.assertIn("map", out["aux"][-1]["depth_weights"])

    def test_one_aux_output_per_decoder_layer(self):
        m = self.models["none"]
        self.assertEqual(len(m(torch.rand(1, 3, *SIZE), P2[:1])["aux"]), m.detr.transformer.decoder.num_layers)

    def test_parameter_accounting(self):
        counts = count_parameters(self.models["gated"])
        self.assertGreater(counts["depth_branch"], 0)
        self.assertEqual(count_parameters(self.models["none"])["depth_branch"], 0)
        self.assertGreater(counts["total"], counts["backbone"])

    def test_freeze_backbone(self):
        m = DepthRFDETR(ModelConfig(freeze_backbone=True, num_queries=10), DataConfig(), torch.ones(3, 3))
        self.assertFalse(any(p.requires_grad for p in m.detr.backbone.parameters()))


if __name__ == "__main__":
    unittest.main()
