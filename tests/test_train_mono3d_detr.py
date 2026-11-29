import contextlib
import io
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import mock

import torch
from torch.utils.data import DataLoader

import train_mono3d_detr as T
from mono3d_data import Mono3DDetrDataset, collate_mono3d
from mono3d_loss import SetCriterion
from mono3d_model import MonoDetr3D
from tests.test_mono3d_data import CAR, PED, build

FS = (12, 12)


def stub_feature_fn(images):
    return torch.randn(images.shape[0], 256, *FS)


def stub_proposal_fn(images):
    box = torch.tensor([[0.4, 0.5, 0.3, 0.4], [0.7, 0.5, 0.2, 0.4]])
    return [{"boxes2d": box, "scores": torch.tensor([0.9, 0.8]), "classes": torch.tensor([0, 1])}
            for _ in range(images.shape[0])]


def make_root(root):
    build(root, {"000000": [CAR, PED], "000001": [CAR], "000002": [PED]})
    (root / "val.txt").write_text("000002\n")
    return root


class EarlyStopDecisionTest(unittest.TestCase):
    def test_stops_after_patience_epochs_without_improvement(self):
        losses = [1.0, 1.1, 1.2, 1.3, 1.1, 1.2, 1.3, 1.4, 1.5]  # improves once (epoch 1), then plateaus
        stop_epoch = None
        best, since_improve = float("inf"), 0
        for epoch, loss in enumerate(losses, start=1):
            if loss < best:
                best, since_improve = loss, 0
            else:
                since_improve += 1
                if since_improve >= 2:  # small patience for a fast test
                    stop_epoch = epoch
                    break
        self.assertEqual(3, stop_epoch)


class ArgsTest(unittest.TestCase):
    def test_defaults(self):
        a = T.parse_args(["--rfdetr-checkpoint", "c.pth"])
        self.assertEqual(a.split_dir, Path("kitti_imagesets"))
        self.assertEqual(a.batch_size, 8)
        self.assertEqual(a.grad_accum, 1)
        self.assertEqual(a.feature_mode, "fusion")
        self.assertEqual(a.output, Path("runs/mono3d-detr/fusion.pt"))
        self.assertIsNone(a.limit)
        self.assertEqual(a.log_every, 1)

    def test_limit_parses(self):
        a = T.parse_args(["--rfdetr-checkpoint", "c.pth", "--limit", "5"])
        self.assertEqual(a.limit, 5)

    def test_early_stopping_patience_default(self):
        a = T.parse_args(["--rfdetr-checkpoint", "c.pth"])
        self.assertEqual(a.early_stopping_patience, 7)

    def test_early_stopping_patience_parses(self):
        a = T.parse_args(["--rfdetr-checkpoint", "c.pth", "--early-stopping-patience", "2"])
        self.assertEqual(a.early_stopping_patience, 2)

    def test_output_per_mode(self):
        a = T.parse_args(["--rfdetr-checkpoint", "c.pth", "--feature-mode", "rgb"])
        self.assertEqual(a.output, Path("runs/mono3d-detr/rgb.pt"))

    def test_checkpoint_required(self):
        with self.assertRaises(SystemExit):
            T.parse_args([])

    def test_default_image_size_is_height_384_width_1280(self):
        args = T.parse_args(["--rfdetr-checkpoint", "x"])
        self.assertEqual((384, 1280), args.image_size)

    def test_image_height_width_flags_override(self):
        args = T.parse_args(["--rfdetr-checkpoint", "x", "--image-height", "288", "--image-width", "960"])
        self.assertEqual((288, 960), args.image_size)

    def test_resume_default_is_none(self):
        args = T.parse_args(["--rfdetr-checkpoint", "x"])
        self.assertIsNone(args.resume)

    def test_resume_parses(self):
        args = T.parse_args(["--rfdetr-checkpoint", "x", "--resume", "ckpt.pt"])
        self.assertEqual(Path("ckpt.pt"), args.resume)


class SaveTest(unittest.TestCase):
    def test_save_checkpoint(self):
        model = MonoDetr3D(2, torch.ones(2, 3), feature_mode="rgb", num_queries=5, decoder_layers=1)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        with TemporaryDirectory() as d:
            path = Path(d) / "sub" / "m.pt"
            T.save_checkpoint(path, model, opt, 3, 1.25, 0,
                              {"classes": ["Car", "Pedestrian"], "class_ids": {"Car": 0, "Pedestrian": 1},
                               "mean_dims": {"Car": [1.5, 1.6, 3.9]}, "feature_mode": "rgb"})
            ck = torch.load(path, weights_only=False)
        self.assertEqual(ck["arch"], "b")
        self.assertEqual(ck["classes"], ["Car", "Pedestrian"])
        self.assertIn("Car", ck["mean_dims"])
        self.assertIn("state_dict", ck)

    def test_save_checkpoint_includes_resume_state(self):
        model = MonoDetr3D(2, torch.ones(2, 3), feature_mode="rgb", num_queries=5, decoder_layers=1)
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        with TemporaryDirectory() as d:
            path = Path(d) / "m.pt"
            T.save_checkpoint(path, model, opt, 3, 1.25, 2, {"classes": ["Car"]})
            ck = torch.load(path, weights_only=False)
        self.assertEqual(ck["epoch"], 3)
        self.assertEqual(ck["best_valid_loss"], 1.25)
        self.assertEqual(ck["epochs_since_improve"], 2)
        self.assertEqual(ck["optimizer_state_dict"].keys(), opt.state_dict().keys())
        self.assertIsNone(ck["scaler_state_dict"])


class TrainTest(unittest.TestCase):
    def test_one_step_smoke(self):
        with TemporaryDirectory() as d:
            root = make_root(Path(d))
            ds = Mono3DDetrDataset(root / "image", root / "label", root / "calib", FS, image_size=48)
            loader = DataLoader(ds, batch_size=2, collate_fn=collate_mono3d)
            torch.manual_seed(0)
            model = MonoDetr3D(len(ds.classes), torch.tensor([ds.mean_dims[c] for c in ds.classes]),
                               num_queries=5, decoder_layers=1)
            before = [p.detach().clone() for p in model.parameters()]
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
            loss = T.train_epoch(model, SetCriterion(len(ds.classes)), loader, opt,
                                 stub_feature_fn, stub_proposal_fn, "cpu")
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertTrue(any(not torch.equal(a, p) for a, p in zip(before, model.parameters())))

    def test_log_every_prints_train_and_valid_progress(self):
        with TemporaryDirectory() as d:
            root = make_root(Path(d))
            ds = Mono3DDetrDataset(root / "image", root / "label", root / "calib", FS, image_size=48)
            loader = DataLoader(ds, batch_size=len(ds), collate_fn=collate_mono3d)
            torch.manual_seed(0)
            model = MonoDetr3D(len(ds.classes), torch.tensor([ds.mean_dims[c] for c in ds.classes]),
                               num_queries=5, decoder_layers=1)
            opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
            criterion = SetCriterion(len(ds.classes))

            train_out = io.StringIO()
            with contextlib.redirect_stdout(train_out):
                T.train_epoch(model, criterion, loader, opt, stub_feature_fn, stub_proposal_fn, "cpu",
                              log_every=1)
            self.assertIn("iter 1/1", train_out.getvalue())

            valid_out = io.StringIO()
            with contextlib.redirect_stdout(valid_out):
                T.evaluate(model, criterion, loader, stub_feature_fn, stub_proposal_fn, "cpu", log_every=1)
            self.assertIn("[valid] iter 1/1", valid_out.getvalue())

    def test_run_training_uses_dataset_mean_dims(self):
        with TemporaryDirectory() as d:
            root = make_root(Path(d))
            out = root / "out" / "m.pt"
            args = T.parse_args(["--rfdetr-checkpoint", "c", "--image-dir", str(root / "image"),
                                 "--label-dir", str(root / "label"), "--calib-dir", str(root / "calib"),
                                 "--split-dir", str(root), "--epochs", "1", "--batch-size", "2",
                                 "--output", str(out), "--device", "cpu"])
            args.image_size, args.num_queries, args.decoder_layers = 48, 5, 1
            (root / "val.txt").write_text("000002\n")
            T.run_training(args, stub_feature_fn, stub_proposal_fn)
            ck = torch.load(out, weights_only=False)
            ds = Mono3DDetrDataset(root / "image", root / "label", root / "calib", FS, image_size=48)
        self.assertEqual(ck["arch"], "b")
        self.assertEqual(ck["mean_dims"], ds.mean_dims)
        self.assertEqual(ck["classes"], ds.classes)
        self.assertEqual(tuple(ck["feature_size"]), FS)

    def test_run_training_stops_early_and_keeps_best_checkpoint(self):
        # Stub out evaluate() to return a scripted, never-improving-after-epoch-1 sequence of
        # validation losses so the stop decision is deterministic, independent of real training
        # dynamics on tiny random data. --epochs is set far above patience(2) + first-improvement
        # epoch(1), so stopping early (not the epoch budget) is what ends the loop.
        with TemporaryDirectory() as d:
            root = make_root(Path(d))
            out = root / "out" / "m.pt"
            args = T.parse_args(["--rfdetr-checkpoint", "c", "--image-dir", str(root / "image"),
                                 "--label-dir", str(root / "label"), "--calib-dir", str(root / "calib"),
                                 "--split-dir", str(root), "--epochs", "10", "--batch-size", "2",
                                 "--output", str(out), "--device", "cpu",
                                 "--early-stopping-patience", "2"])
            args.image_size, args.num_queries, args.decoder_layers = 48, 5, 1
            (root / "val.txt").write_text("000002\n")

            scripted_losses = iter([1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7, 1.8, 1.9])
            real_save_checkpoint = T.save_checkpoint
            saved_params = {}

            def spy_save_checkpoint(path, model, optimizer, epoch, best, epochs_since_improve, meta, scaler=None):
                saved_params["snapshot"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
                real_save_checkpoint(path, model, optimizer, epoch, best, epochs_since_improve, meta, scaler)

            with mock.patch.object(T, "evaluate", side_effect=lambda *a, **k: next(scripted_losses)) as mock_eval, \
                 mock.patch.object(T, "save_checkpoint", side_effect=spy_save_checkpoint):
                best = T.run_training(args, stub_feature_fn, stub_proposal_fn)

            # Only 3 epochs ran (improve at 1, no-improve at 2 and 3 >= patience 2), well short
            # of the --epochs 10 budget.
            self.assertEqual(mock_eval.call_count, 3)
            self.assertAlmostEqual(best, 1.0)

            ck = torch.load(out, weights_only=False)
        self.assertEqual(set(saved_params["snapshot"]), set(ck["state_dict"]))
        for key, snap_p in saved_params["snapshot"].items():
            self.assertTrue(torch.equal(snap_p, ck["state_dict"][key]))

    def test_resume_continues_from_the_saved_epoch(self):
        with TemporaryDirectory() as d:
            root = make_root(Path(d))
            out = root / "out" / "m.pt"
            base_args = ["--rfdetr-checkpoint", "c", "--image-dir", str(root / "image"),
                         "--label-dir", str(root / "label"), "--calib-dir", str(root / "calib"),
                         "--split-dir", str(root), "--batch-size", "2", "--output", str(out), "--device", "cpu"]
            (root / "val.txt").write_text("000002\n")

            args1 = T.parse_args(base_args + ["--epochs", "1"])
            args1.image_size, args1.num_queries, args1.decoder_layers = 48, 5, 1
            T.run_training(args1, stub_feature_fn, stub_proposal_fn)
            ck_first = torch.load(out, weights_only=False)
            self.assertEqual(ck_first["epoch"], 1)

            args2 = T.parse_args(base_args + ["--epochs", "3", "--resume", str(out)])
            args2.image_size, args2.num_queries, args2.decoder_layers = 48, 5, 1

            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                T.run_training(args2, stub_feature_fn, stub_proposal_fn)

        output = printed.getvalue()
        self.assertNotIn("epoch=1 ", output)
        self.assertIn("epoch=2 ", output)
        self.assertIn("epoch=3 ", output)

    def test_resume_rejects_checkpoint_without_resume_state(self):
        with TemporaryDirectory() as d:
            root = make_root(Path(d))
            legacy_ckpt = root / "legacy.pt"
            torch.save({"arch": "b", "state_dict": {}}, legacy_ckpt)
            (root / "val.txt").write_text("000002\n")
            args = T.parse_args(["--rfdetr-checkpoint", "c", "--image-dir", str(root / "image"),
                                 "--label-dir", str(root / "label"), "--calib-dir", str(root / "calib"),
                                 "--split-dir", str(root), "--epochs", "1", "--batch-size", "2",
                                 "--device", "cpu", "--resume", str(legacy_ckpt)])
            args.image_size, args.num_queries, args.decoder_layers = 48, 5, 1
            with self.assertRaises(SystemExit):
                T.run_training(args, stub_feature_fn, stub_proposal_fn)


if __name__ == "__main__":
    unittest.main()
