import json
import tempfile
import unittest
from pathlib import Path

import torch

from depth_rfdetr.config import ExperimentConfig, TrainConfig
from depth_rfdetr.engine import Trainer
from depth_rfdetr.engine.trainer import selection_score
from depth_rfdetr.models.fusion import GatedFusion, GatedResidualFusion, build_fusion
from depth_rfdetr.utils import load_checkpoint

from .test_trainer import config


def fake_ap(scores):
    """A periodic_ap stand-in that returns moderate AP = the next value of ``scores`` for every class."""
    it = iter(scores)

    def periodic_ap():
        v = next(it)
        return {"ap": {"Car_3d_0.7_moderate": v, "Pedestrian_3d_0.5_moderate": v, "Cyclist_3d_0.5_moderate": v},
                "depth": None}
    return periodic_ap


class TestSelectionScore(unittest.TestCase):
    def test_mean_of_moderate_cells_skips_nan(self):
        ap = {"Car_3d_0.7_moderate": 0.3, "Pedestrian_3d_0.5_moderate": 0.0, "Cyclist_3d_0.5_moderate": float("nan")}
        self.assertAlmostEqual(selection_score(ap), 0.15)
        self.assertEqual(selection_score({}), 0.0)

    def test_ap_selection_requires_periodic_eval(self):
        with self.assertRaises(ValueError):
            TrainConfig(select_by="ap", eval_every=0)
        with self.assertRaises(ValueError):
            TrainConfig(select_by="bogus")


class TestApSelection(unittest.TestCase):
    def run_fit(self, tmp, scores, **train):
        trainer = Trainer(config(Path(tmp), "none", epochs=len(scores), select_by="ap", eval_every=1, **train))
        trainer.periodic_ap = fake_ap(scores)
        best = trainer.fit()
        lines = (Path(tmp) / "out" / "metrics.jsonl").read_text().strip().splitlines()
        return best, [json.loads(line) for line in lines]

    def test_best_checkpoint_follows_ap_and_stops_after_patience(self):
        with tempfile.TemporaryDirectory() as tmp:
            best, records = self.run_fit(tmp, [0.1, 0.3, 0.2, 0.2, 0.5, 0.6], patience=2)
            self.assertAlmostEqual(best, 0.3)
            self.assertEqual(len(records), 4)  # no improvement at epochs 3 and 4 -> stop
            self.assertEqual(load_checkpoint(Path(tmp) / "out" / "best.pt")["epoch"], 2)
            self.assertTrue((Path(tmp) / "out" / "best_loss.pt").exists())
            self.assertEqual([r["improved"] for r in records], [True, True, False, False])

    def test_min_epochs_delays_early_stopping(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, records = self.run_fit(tmp, [0.3, 0.2, 0.2, 0.2, 0.2, 0.2, 0.9], patience=2, min_epochs=5)
            self.assertEqual(len(records), 5)

    def test_ap_only_counts_on_evaluation_epochs(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(config(Path(tmp), "none", epochs=4, select_by="ap", eval_every=2, patience=4))
            trainer.periodic_ap = fake_ap([0.2, 0.1])
            trainer.fit()
            records = [json.loads(l) for l in (Path(tmp) / "out" / "metrics.jsonl").read_text().splitlines()]
            self.assertNotIn("ap", records[0])
            self.assertEqual([r["since_improve"] for r in records], [0, 0, 0, 2])

    def test_real_ap_end_to_end(self):
        with tempfile.TemporaryDirectory() as tmp:
            Trainer(config(Path(tmp), "add", epochs=1, select_by="ap", eval_every=1)).fit()
            rec = json.loads((Path(tmp) / "out" / "metrics.jsonl").read_text().splitlines()[0])
            self.assertIn("select_score", rec)
            self.assertTrue((Path(tmp) / "out" / "best.pt").exists())

    def test_old_configs_keep_loss_selection(self):
        cfg = ExperimentConfig.from_dict({"train": {"epochs": 2}})
        self.assertEqual(cfg.train.select_by, "loss")


class TestGatedResidual(unittest.TestCase):
    def test_identity_on_rgb_at_init(self):
        rgb, depth = torch.randn(2, 64, 6, 10), torch.randn(2, 64, 6, 10)
        self.assertTrue(torch.equal(GatedResidualFusion(64)(rgb, depth), rgb))
        self.assertFalse(torch.allclose(GatedFusion(64)(rgb, depth), rgb, atol=1e-1))

    def test_depth_gets_gradient_and_changes_output_after_a_step(self):
        rgb, depth = torch.randn(1, 64, 4, 4), torch.randn(1, 64, 4, 4)
        module = GatedResidualFusion(64)
        module(rgb, depth).sum().backward()
        self.assertGreater(module.proj.weight.grad.abs().sum().item(), 0)
        with torch.no_grad():
            module.proj.weight += 0.1 * module.proj.weight.grad.sign()
        self.assertFalse(torch.equal(module(rgb, depth), rgb))

    def test_registered(self):
        self.assertIsInstance(build_fusion("gated_res", 64), GatedResidualFusion)
        self.assertIsInstance(build_fusion("gated", 64), GatedFusion)


if __name__ == "__main__":
    unittest.main()
