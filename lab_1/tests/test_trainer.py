import json
import tempfile
import unittest
from pathlib import Path

import torch

from depth_rfdetr.config import ExperimentConfig
from depth_rfdetr.engine import Trainer, build_model_from_checkpoint
from depth_rfdetr.utils import load_checkpoint

from .helpers import make_kitti


def config(tmp: Path, fusion: str, epochs: int = 1, **train) -> ExperimentConfig:
    d = make_kitti(tmp / "kitti")
    return ExperimentConfig.from_dict({
        "name": "t", "data": {**d, "image_size": [128, 416], "num_workers": 0, "flip_prob": 0.5},
        "model": {"fusion": fusion, "num_queries": 10},
        "train": {"epochs": epochs, "batch_size": 2, "output_dir": str(tmp / "out"), "device": "cpu",
                  "log_every": 0, **train},
    })


class TestTrainer(unittest.TestCase):
    def test_fit_writes_checkpoints_and_logs(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg = config(Path(tmp), "gated")
            best = Trainer(cfg).fit()
            out = Path(tmp) / "out"
            self.assertTrue(torch.isfinite(torch.tensor(best)))
            for name in ("best.pt", "last.pt", "config.json", "metrics.jsonl"):
                self.assertTrue((out / name).exists(), name)

    def test_metrics_record_has_components_lr_and_periodic_ap(self):
        with tempfile.TemporaryDirectory() as tmp:
            Trainer(config(Path(tmp), "gated", eval_every=1)).fit()
            rec = json.loads((Path(tmp) / "out" / "metrics.jsonl").read_text().splitlines()[0])
            for key in ("train_loss", "val_loss", "best_val_loss", "lr", "since_improve", "epoch_time_s"):
                self.assertIn(key, rec)
            for part in ("loss_class", "loss_depth", "loss_depthmap", "total"):
                self.assertIn(part, rec["val_parts"])
            self.assertIn("Car_3d_0.7_moderate", rec["ap"])
            self.assertIn("abs_rel", rec["depth"])

    def test_checkpoint_rebuilds_identical_model(self):
        with tempfile.TemporaryDirectory() as tmp:
            Trainer(config(Path(tmp), "add")).fit()
            model, cfg = build_model_from_checkpoint(Path(tmp) / "out" / "best.pt")
            ckpt = load_checkpoint(Path(tmp) / "out" / "best.pt")
            self.assertEqual(cfg.model.fusion, "add")
            self.assertTrue(torch.equal(model.heads3d.mean_dims, ckpt["mean_dims"]))
            out = model(torch.rand(1, 3, 128, 416), torch.tensor([[721.5, 0, 208, 0, 0, 721.5, 64, 0, 0, 0, 1, 0]]))
            self.assertTrue(torch.isfinite(out["aux"][-1]["depth"]).all())

    def test_resume_continues_from_next_epoch(self):
        with tempfile.TemporaryDirectory() as tmp:
            Trainer(config(Path(tmp), "none", epochs=1)).fit()
            cfg = config(Path(tmp), "none", epochs=2, resume=str(Path(tmp) / "out" / "last.pt"))
            trainer = Trainer(cfg)
            self.assertEqual(trainer.start_epoch, 2)
            trainer.fit()
            lines = (Path(tmp) / "out" / "metrics.jsonl").read_text().strip().splitlines()
            self.assertEqual(len(lines), 2)

    def test_early_stopping(self):
        with tempfile.TemporaryDirectory() as tmp:
            trainer = Trainer(config(Path(tmp), "none", epochs=5, patience=1))
            trainer.best = -1.0  # nothing can beat it -> stops after the first epoch
            trainer.fit()
            lines = (Path(tmp) / "out" / "metrics.jsonl").read_text().strip().splitlines()
            self.assertEqual(len(lines), 1)


if __name__ == "__main__":
    unittest.main()
