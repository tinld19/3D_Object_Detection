import json
import tempfile
import unittest
from pathlib import Path

from depth_rfdetr.config import ExperimentConfig, ModelConfig


class TestConfig(unittest.TestCase):
    def test_partial_json_overrides_defaults(self):
        cfg = ExperimentConfig.from_dict({"name": "x", "model": {"fusion": "gated"}, "train": {"epochs": 3}})
        self.assertEqual(cfg.model.fusion, "gated")
        self.assertTrue(cfg.model.use_depth)
        self.assertEqual(cfg.train.epochs, 3)
        self.assertEqual(cfg.data.image_size, (384, 1280))

    def test_roundtrip_through_json(self):
        cfg = ExperimentConfig.from_dict({"model": {"fusion": "add"}, "data": {"image_size": [192, 640]}})
        with tempfile.TemporaryDirectory() as d:
            cfg.save(Path(d) / "c.json")
            again = ExperimentConfig.from_json(Path(d) / "c.json")
        self.assertEqual(again.to_dict(), cfg.to_dict())
        self.assertEqual(again.data.image_size, (192, 640))

    def test_unknown_key_rejected(self):
        with self.assertRaises(ValueError):
            ExperimentConfig.from_dict({"model": {"nope": 1}})

    def test_invalid_fusion_rejected(self):
        with self.assertRaises(ValueError):
            ModelConfig(fusion="magic")

    def test_shipped_configs_load(self):
        for path in (Path(__file__).resolve().parents[1] / "configs").glob("*.json"):
            json.loads(path.read_text())
            ExperimentConfig.from_json(path)


if __name__ == "__main__":
    unittest.main()
