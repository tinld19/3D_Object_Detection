import unittest

import torch

from depth_rfdetr.config import DataConfig, LossConfig, ModelConfig
from depth_rfdetr.losses import SetCriterion, hungarian_match
from depth_rfdetr.models import DepthRFDETR

SIZE = (128, 416)
P2 = torch.tensor([[721.5, 0, 208, 0, 0, 721.5, 64, 0, 0, 0, 1, 0]] * 2)


def targets():
    full = {"labels": torch.tensor([0, 1]), "boxes2d": torch.tensor([[.5, .5, .1, .2], [.3, .6, .05, .1]]),
            "center3d": torch.tensor([[.5, .5], [.3, .6]]), "depth": torch.tensor([20., 10.]),
            "dims": torch.ones(2, 3), "alpha": torch.zeros(2), "orient_bin": torch.tensor([3, 4]),
            "orient_res": torch.zeros(2)}
    return [full, {k: v[:0] for k, v in full.items()}]


class TestLosses(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.models = {f: DepthRFDETR(ModelConfig(fusion=f, num_queries=20), DataConfig(), torch.ones(3, 3))
                      for f in ("none", "add")}

    def _maps(self, model):
        fs = model.feature_size(SIZE)
        target = torch.full((2, *fs), 80)
        target[:, 2:5, 3:8] = 12
        return target, torch.ones((2, *fs), dtype=torch.bool)

    def test_baseline_loss_finite_and_backprops(self):
        m = self.models["none"].train()
        m.zero_grad()
        out = m(torch.rand(2, 3, *SIZE), P2)
        loss = SetCriterion(LossConfig())(out, targets())
        self.assertTrue(torch.isfinite(loss["total"]))
        self.assertNotIn("loss_depthmap", loss)
        loss["total"].backward()
        self.assertIsNotNone(m.heads3d.depth_head[0].weight.grad)

    def test_depth_loss_trains_the_depth_branch(self):
        m = self.models["add"].train()
        m.zero_grad()
        out = m(torch.rand(2, 3, *SIZE), P2)
        crit = SetCriterion(LossConfig())
        loss = crit(out, targets(), *self._maps(m))
        loss["total"].backward()
        self.assertIn("loss_depthmap", loss)
        self.assertGreater(float(m.depth_branch.logits_head.weight.grad.abs().sum()), 0)

    def test_missing_depth_targets_raises(self):
        m = self.models["add"].train()
        out = m(torch.rand(2, 3, *SIZE), P2)
        with self.assertRaises(ValueError):
            SetCriterion(LossConfig())(out, targets())

    def test_warmup_scale_zero_removes_depthmap_term(self):
        m = self.models["add"].train()
        out = m(torch.rand(2, 3, *SIZE), P2)
        crit = SetCriterion(LossConfig())
        maps = self._maps(m)
        on = float(crit(out, targets(), *maps)["total"])
        crit.depthmap_scale = 0.0
        off = float(crit(out, targets(), *maps)["total"])
        self.assertGreater(on, off)

    def test_all_empty_targets(self):
        m = self.models["none"].train()
        out = m(torch.rand(2, 3, *SIZE), P2)
        empty = [{k: v[:0] for k, v in targets()[0].items()} for _ in range(2)]
        self.assertTrue(torch.isfinite(SetCriterion(LossConfig())(out, empty)["total"]))

    def test_matcher_is_one_to_one(self):
        out = self.models["none"].eval()(torch.rand(2, 3, *SIZE), P2)
        weights = SetCriterion(LossConfig()).weights
        qi, gi = hungarian_match(out["aux"][-1], targets(), weights)[0]
        self.assertEqual(len(set(qi.tolist())), 2)
        self.assertEqual(sorted(gi.tolist()), [0, 1])


if __name__ == "__main__":
    unittest.main()
