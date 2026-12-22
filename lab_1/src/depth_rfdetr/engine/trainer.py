"""Training loop: AdamW + cosine schedule, depth-loss warm-up, AMP, early stopping, resumable checkpoints.

``train.select_by`` picks what "best" means: the validation loss (default) or the KITTI AP measured every
``train.eval_every`` epochs (``best.pt`` and early stopping then follow the AP; ``best_loss.pt`` keeps the lowest
validation loss for comparison).
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from depth_rfdetr.config import ExperimentConfig
from depth_rfdetr.constants import TARGET_CLASSES
from depth_rfdetr.data import KittiMono3DDataset, collate_mono3d, compute_mean_dims
from depth_rfdetr.data.kitti_io import read_split
from depth_rfdetr.losses import SetCriterion
from depth_rfdetr.models import DepthRFDETR
from depth_rfdetr.utils import load_checkpoint, save_checkpoint, select_device, set_seed


def build_model_from_checkpoint(path: str | Path, device: str = "cpu") -> tuple[DepthRFDETR, ExperimentConfig]:
    """Rebuild a trained model (and its config) from a self-describing checkpoint."""
    ckpt = load_checkpoint(path, map_location="cpu")
    cfg = ExperimentConfig.from_dict(ckpt["config"])
    cfg.model.pretrained_weights = None  # weights come from the checkpoint itself
    model = DepthRFDETR(cfg.model, cfg.data, ckpt["mean_dims"])
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), cfg


# AP cells averaged into the selection score: moderate 3D AP of each class at its benchmark IoU.
SELECTION_KEYS = ("Car_3d_0.7_moderate", "Pedestrian_3d_0.5_moderate", "Cyclist_3d_0.5_moderate")


def selection_score(ap: dict) -> float:
    """Mean moderate 3D AP over the classes (NaN cells, i.e. a class without ground truth, are skipped); 0 if none."""
    vals = [ap[k] for k in SELECTION_KEYS if k in ap and ap[k] == ap[k]]
    return sum(vals) / len(vals) if vals else 0.0


class Trainer:
    def __init__(self, cfg: ExperimentConfig) -> None:
        self.cfg = cfg
        t, d = cfg.train, cfg.data
        set_seed(t.seed)
        self.device = select_device(t.device)
        if self.device.startswith("cuda"):
            torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = t.tf32
            torch.backends.cudnn.benchmark = t.cudnn_benchmark
        self.out_dir = Path(t.output_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

        split_dir = Path(d.split_dir)
        train_stems, val_stems = read_split(split_dir / "train.txt"), read_split(split_dir / "val.txt")
        if t.limit:
            train_stems, val_stems = train_stems[: t.limit], val_stems[: max(1, t.limit // 4)]
        paths = (d.image_dir, d.label_dir, d.calib_dir)
        common = dict(image_size=d.image_size, depth_min=d.depth_min, depth_max=d.depth_max,
                      depth_bins=d.depth_bins, orient_bins=d.orient_bins)
        self.train_ds = KittiMono3DDataset(*paths, stems=train_stems, flip_prob=d.flip_prob, **common)
        self.val_ds = KittiMono3DDataset(*paths, stems=val_stems, flip_prob=0.0, **common)

        self.mean_dims = compute_mean_dims(self.train_ds.samples)
        self.model = DepthRFDETR(cfg.model, d, self.mean_dims).to(self.device)
        feature_size = self.model.feature_size(d.image_size)
        self.train_ds.feature_size = self.val_ds.feature_size = feature_size
        if self.model.load_report:
            print(f"pretrained weights: {self.model.load_report}")

        self.criterion = SetCriterion(cfg.loss, d.depth_bins, d.depth_min, d.depth_max)
        self.optimizer = self._make_optimizer()
        epochs = t.epochs
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda e: 0.5 * (1 + math.cos(math.pi * min(e, epochs) / epochs)))
        self.use_amp = t.amp and self.device.startswith("cuda")
        self.scaler = torch.amp.GradScaler("cuda") if self.use_amp else None
        loader = dict(collate_fn=collate_mono3d, num_workers=d.num_workers, batch_size=t.batch_size)
        self.train_loader = DataLoader(self.train_ds, shuffle=True, drop_last=len(self.train_ds) > t.batch_size,
                                       **loader)
        self.val_loader = DataLoader(self.val_ds, shuffle=False, **loader)
        # ``best`` is always "lower is better": the val loss, or minus the AP selection score.
        self.start_epoch, self.best, self.since_improve = 1, float("inf"), 0
        self.best_val_loss = float("inf")
        self.best_score = float("nan")
        if t.resume:
            self._resume(t.resume)

    # ------------------------------------------------------------------ setup helpers
    def _make_optimizer(self):
        m, t = self.model, self.cfg.train
        backbone = [p for p in m.detr.backbone.parameters() if p.requires_grad]
        ids = {id(p) for p in backbone}
        rest = [p for p in m.parameters() if p.requires_grad and id(p) not in ids]
        groups = [{"params": rest, "lr": t.lr}]
        if backbone:
            groups.append({"params": backbone, "lr": t.lr * self.cfg.model.backbone_lr_scale})
        return torch.optim.AdamW(groups, lr=t.lr, weight_decay=t.weight_decay)

    def _resume(self, path: str) -> None:
        ckpt = load_checkpoint(path, map_location=self.device)
        if ckpt.get("optimizer") is None:
            raise SystemExit(f"{path} has no optimizer state and cannot be resumed.")
        self.model.load_state_dict(ckpt["state_dict"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        if ckpt.get("scheduler"):
            self.scheduler.load_state_dict(ckpt["scheduler"])
        if self.scaler is not None and ckpt.get("scaler"):
            self.scaler.load_state_dict(ckpt["scaler"])
        self.start_epoch = ckpt["epoch"] + 1
        self.best, self.since_improve = ckpt["best_loss"], ckpt["epochs_since_improve"]
        if self.cfg.train.select_by == "ap":
            self.best_score = -self.best
        else:
            self.best_val_loss = self.best

    # ------------------------------------------------------------------ steps
    def _step(self, batch: dict) -> dict:
        images = batch["image"].to(self.device)
        targets = [{k: v.to(self.device) for k, v in t.items()} for t in batch["targets"]]
        with torch.autocast(device_type="cuda", enabled=self.use_amp):
            outputs = self.model(images, batch["p2"].to(self.device))
        outputs = _to_float(outputs)
        return self.criterion(outputs, targets, batch["depth_map_target"].to(self.device),
                              batch["depth_map_mask"].to(self.device))

    def train_epoch(self, epoch: int) -> float:
        self.model.train()
        t = self.cfg.train
        warm = max(self.cfg.loss.depthmap_warmup_epochs, 1)
        self.criterion.depthmap_scale = min(1.0, epoch / warm)
        total, count, start = 0.0, 0, time.time()
        parts: dict[str, float] = {}
        self.optimizer.zero_grad()
        for i, batch in enumerate(self.train_loader):
            losses = self._step(batch)
            loss = losses["total"]
            _accumulate(parts, losses)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} iter {i}")
            (self.scaler.scale(loss / t.grad_accum) if self.scaler else loss / t.grad_accum).backward()
            if (i + 1) % t.grad_accum == 0 or i + 1 == len(self.train_loader):
                if self.scaler:
                    self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), t.grad_clip)
                if self.scaler:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                self.optimizer.zero_grad()
            total, count = total + loss.item(), count + 1
            if t.log_every and (i + 1) % t.log_every == 0:
                print(f"  [train] {i + 1}/{len(self.train_loader)} loss={total / count:.4f} "
                      f"({(time.time() - start) / count:.2f}s/it)")
        self.train_parts = {k: v / max(count, 1) for k, v in parts.items()}
        return total / max(count, 1)

    @torch.no_grad()
    def validate(self) -> float:
        self.model.eval()
        self.criterion.depthmap_scale = 1.0
        parts: dict[str, float] = {}
        n = 0
        for b in self.val_loader:
            _accumulate(parts, self._step(b))
            n += 1
        self.val_parts = {k: v / max(n, 1) for k, v in parts.items()}
        return self.val_parts.get("total", 0.0)

    def periodic_ap(self) -> dict:
        """KITTI AP (devkit-style matching) and depth-map metrics on the val split."""
        from depth_rfdetr.evaluation import evaluate_model

        t = self.cfg.train
        report = evaluate_model(self.model, self.cfg, self.device, "val", t.eval_limit, batch_size=t.batch_size)
        ap = {f"{cls}_{metric}_{thr}_{lvl}": vals[lvl]
              for cls, metrics in report["result"].items() for metric, by_thr in metrics.items()
              for thr, vals in by_thr.items() for lvl in ("easy", "moderate", "hard")}
        return {"ap": ap, "depth": report.get("depth")}

    # ------------------------------------------------------------------ main loop
    def _save(self, name: str, epoch: int) -> None:
        save_checkpoint(self.out_dir / name, self.model, self.cfg.to_dict(), self.mean_dims, epoch, self.best,
                        self.since_improve, self.optimizer, self.scheduler, self.scaler)

    def fit(self) -> float:
        t = self.cfg.train
        self.cfg.save(self.out_dir / "config.json")
        for epoch in range(self.start_epoch, t.epochs + 1):
            epoch_start = time.time()
            if self.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            train_loss = self.train_epoch(epoch)
            val_loss = self.validate()
            lr = self.optimizer.param_groups[0]["lr"]
            self.scheduler.step()
            loss_improved = val_loss < self.best_val_loss
            if loss_improved:
                self.best_val_loss = val_loss
            record = {"epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
                      "best_val_loss": self.best_val_loss, "lr": lr,
                      "train_parts": self.train_parts, "val_parts": self.val_parts}
            if self.device.startswith("cuda"):
                record["peak_vram_mb"] = round(torch.cuda.max_memory_allocated() / 2 ** 20)
                record["reserved_vram_mb"] = round(torch.cuda.max_memory_reserved() / 2 ** 20)
            evaluated = bool(t.eval_every) and epoch % t.eval_every == 0
            if evaluated:
                record.update(self.periodic_ap())
                record["select_score"] = selection_score(record["ap"])
            if t.select_by == "ap":
                # AP is measured only on evaluation epochs; other epochs neither improve nor count towards patience
                if evaluated:
                    improved = -record["select_score"] < self.best
                    if improved:
                        self.best, self.best_score, self.since_improve = -record["select_score"], record["select_score"], 0
                    else:
                        self.since_improve += t.eval_every
                else:
                    improved = False
            else:
                improved = val_loss < self.best
                if improved:
                    self.best, self.since_improve = val_loss, 0
                else:
                    self.since_improve += 1
            record.update({"improved": improved, "since_improve": self.since_improve, "best_select_score": self.best_score,
                           "epoch_time_s": round(time.time() - epoch_start, 1)})
            print(_epoch_summary(record))
            with (self.out_dir / "metrics.jsonl").open("a") as f:
                f.write(json.dumps(record) + "\n")
            if improved:
                self._save("best.pt", epoch)
            if t.select_by == "ap" and loss_improved:
                self._save("best_loss.pt", epoch)
            self._save("last.pt", epoch)
            if self.since_improve >= t.patience and epoch >= t.min_epochs:
                print(f"Early stopping at epoch {epoch} (no improvement for {self.since_improve} epochs)")
                break
        return -self.best if t.select_by == "ap" else self.best


def _accumulate(parts: dict[str, float], losses: dict) -> None:
    for k, v in losses.items():
        parts[k] = parts.get(k, 0.0) + float(v.detach())


def _epoch_summary(r: dict) -> str:
    """One compact, greppable line per epoch."""
    comp = " ".join(f"{k.removeprefix('loss_')}={v:.3f}" for k, v in r["val_parts"].items() if k != "total")
    line = (f"epoch={r['epoch']} train={r['train_loss']:.4f} val={r['val_loss']:.4f} best={r['best_val_loss']:.4f}"
            f"{' *' if r['improved'] else ''} lr={r['lr']:.2e} patience={r['since_improve']} "
            f"time={r['epoch_time_s']}s" + (f" vram={r['peak_vram_mb']}MB (reserved {r['reserved_vram_mb']}MB)" if "peak_vram_mb" in r else ""))
    line += f"\n  val parts: {comp}"
    if "ap" in r:
        ap = r["ap"]
        line += (f"\n  AP3D moderate Car@0.7={100 * ap.get('Car_3d_0.7_moderate', float('nan')):.2f} "
                 f"Ped@0.5={100 * ap.get('Pedestrian_3d_0.5_moderate', float('nan')):.2f} "
                 f"Cyc@0.5={100 * ap.get('Cyclist_3d_0.5_moderate', float('nan')):.2f} "
                 f"score={100 * r.get('select_score', float('nan')):.2f} (best {100 * r.get('best_select_score', float('nan')):.2f})")
        if r.get("depth"):
            line += f" | depth abs_rel={r['depth']['abs_rel']:.3f} delta1={r['depth']['delta1']:.3f}"
    return line


def _to_float(outputs: dict) -> dict:
    """Cast (possibly autocast half) outputs to fp32 so loss maths is stable."""
    def cast(x):
        if isinstance(x, torch.Tensor):
            return x.float() if x.is_floating_point() else x
        if isinstance(x, dict):
            return {k: cast(v) for k, v in x.items()}
        if isinstance(x, list):
            return [cast(v) for v in x]
        return x
    return cast(outputs)
