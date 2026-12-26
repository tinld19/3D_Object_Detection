import unittest

import torch

from depth_rfdetr.config import DataConfig, ModelConfig
from depth_rfdetr.models import DepthRFDETR

SIZE = (128, 416)
P2 = torch.tensor([[721.5, 0, 208, 0, 0, 721.5, 64, 0, 0, 0, 1, 0]] * 2)
FULL = dict(depth_queries=True, depth_reference=True, uncertainty_sampling=True)


def build(**kwargs) -> DepthRFDETR:
    torch.manual_seed(0)
    return DepthRFDETR(ModelConfig(num_queries=20, **kwargs), DataConfig(), torch.ones(3, 3))


class TestConfig(unittest.TestCase):
    def test_phase5_flags_enable_the_depth_branch(self):
        self.assertFalse(ModelConfig().use_depth)
        for flag in ("depth_queries", "uncertainty_sampling"):
            self.assertTrue(ModelConfig(**{flag: True}).use_depth, flag)

    def test_depth_reference_needs_depth_queries(self):
        with self.assertRaises(ValueError):
            ModelConfig(depth_reference=True)


class TestDepthDecoder(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.base = build().eval()
        cls.model = build(**FULL).eval()
        cls.model.detr.load_state_dict(cls.base.detr.state_dict())
        cls.model.heads3d.load_state_dict(cls.base.heads3d.state_dict())
        cls.images = torch.rand(2, 3, *SIZE)

    def test_no_fusion_module_without_fusion(self):
        self.assertIsNone(self.model.fusion)
        self.assertIsNotNone(self.model.depth_branch)
        self.assertIsNone(self.base.depth_decoder)

    def test_identical_to_rf_detr_at_initialisation(self):
        with torch.no_grad():
            a, b = self.base(self.images, P2), self.model(self.images, P2)
        for la, lb in zip(a["aux"], b["aux"]):
            for key in ("logits", "boxes2d", "d_reg", "center3d"):
                self.assertTrue(torch.allclose(la[key], lb[key], atol=1e-5), key)

    def test_each_part_changes_the_output_and_receives_gradient(self):
        model = build(**FULL)
        model.load_state_dict(self.model.state_dict())
        dec = model.depth_decoder
        with torch.no_grad():
            before = model.eval()(self.images, P2)["aux"][-1]["d_reg"]
        for part in ("out_proj", "ref_offset", "alpha"):
            state = {k: v.clone() for k, v in dec.state_dict().items()}
            with torch.no_grad():
                for name, p in dec.named_parameters():
                    if part in name:
                        p.add_(0.5)
                after = model(self.images, P2)["aux"][-1]["d_reg"]
            self.assertFalse(torch.allclose(before, after), part)
            dec.load_state_dict(state)
        with torch.no_grad():
            # zero-initialised last layers block the gradient to what feeds them until their first update
            for module in (dec.out_proj, dec.ref_offset):
                for p in module.parameters():
                    p.add_(1e-3)  # small, so the tanh on the offset does not saturate
        out = model.train()(self.images, P2)
        sum(layer["d_reg"].sum() + layer["logits"].sum() for layer in out["aux"]).backward()
        for name, p in dec.named_parameters():
            if name.startswith(("queries", "attn", "out_proj", "ref_offset", "alpha")):
                self.assertIsNotNone(p.grad, name)
                self.assertGreater(float(p.grad.abs().sum()), 0.0, name)

    def test_state_does_not_leak_between_forwards(self):
        with torch.no_grad():
            first = self.model(self.images, P2)["aux"][-1]["d_reg"]
            self.model(self.images[:1], P2[:1])
            second = self.model(self.images, P2)["aux"][-1]["d_reg"]
        self.assertTrue(torch.allclose(first, second))
        self.assertIsNone(self.model.depth_decoder.context)

    def test_high_uncertainty_widens_the_sampling_window(self):
        dec = self.model.depth_decoder
        ref = torch.tensor([[[[0.5, 0.5, 0.2, 0.2]]]])
        flat, peaked = torch.zeros(1, 81, 4, 4), torch.zeros(1, 81, 4, 4)
        peaked[:, 10] = 20.0
        with torch.no_grad():
            dec.alpha.fill_(0.5)
            wide = dec.sampling_window(ref, flat)
            narrow = dec.sampling_window(ref, peaked)
            dec.alpha.zero_()
        self.assertGreater(float(wide[..., 2]), float(narrow[..., 2]))
        self.assertTrue(torch.allclose(wide[..., :2], ref[..., :2]))


if __name__ == "__main__":
    unittest.main()
