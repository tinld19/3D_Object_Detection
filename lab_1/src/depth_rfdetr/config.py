"""Experiment configuration as plain dataclasses, loadable from JSON."""
from __future__ import annotations

import json
from dataclasses import MISSING, asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any

FUSION_CHOICES = ("none", "add", "concat_conv", "cross_attn", "gated", "gated_res")
SELECT_CHOICES = ("loss", "ap")


@dataclass
class DataConfig:
    image_dir: str = "../data/data_object_image_2/training/image_2"
    label_dir: str = "../data/training/label_2"
    calib_dir: str = "../data/data_object_calib/training/calib"
    split_dir: str = "../kitti_imagesets"
    image_size: tuple[int, int] = (384, 1280)  # (height, width); RF-DETR takes it natively
    flip_prob: float = 0.5
    depth_min: float = 2.0
    depth_max: float = 60.0
    depth_bins: int = 80
    orient_bins: int = 12
    num_workers: int = 2


@dataclass
class ModelConfig:
    variant: str = "nano"  # nano | small | medium
    pretrained_weights: str | None = None  # RF-DETR .pth used to initialise backbone/transformer
    num_queries: int = 100  # learnable object queries
    fusion: str = "none"  # none -> RGB-only baseline; otherwise a depth branch + this fusion
    freeze_backbone: bool = False
    backbone_lr_scale: float = 0.1
    depth_queries: bool = False  # Phase 5, see models/depth_decoder.py
    depth_reference: bool = False
    uncertainty_sampling: bool = False

    def __post_init__(self) -> None:
        if self.fusion not in FUSION_CHOICES:
            raise ValueError(f"fusion must be one of {FUSION_CHOICES}, got {self.fusion!r}")
        if self.depth_reference and not self.depth_queries:
            raise ValueError("depth_reference needs depth_queries")

    @property
    def use_depth(self) -> bool:
        return self.fusion != "none" or self.depth_aware_decoder

    @property
    def depth_aware_decoder(self) -> bool:
        return self.depth_queries or self.uncertainty_sampling


@dataclass
class LossConfig:
    class_: float = 2.0
    box: float = 5.0
    giou: float = 2.0
    center: float = 10.0
    depth: float = 1.0
    dim: float = 1.0
    orient: float = 1.0
    depthmap: float = 1.0
    enc: float = 1.0  # weight of the encoder (two-stage) 2D loss
    depthmap_warmup_epochs: int = 3


@dataclass
class TrainConfig:
    epochs: int = 50
    batch_size: int = 8
    grad_accum: int = 1
    lr: float = 1e-4
    weight_decay: float = 1e-4
    grad_clip: float = 0.1
    amp: bool = False
    seed: int = 42
    patience: int = 10  # epochs without improvement of the selection score before stopping
    min_epochs: int = 0  # never stop (early) before this epoch
    select_by: str = "loss"  # "loss": best val loss; "ap": best mean moderate 3D AP (needs eval_every > 0)
    device: str | None = None
    output_dir: str = "runs/baseline"
    resume: str | None = None
    limit: int | None = None  # truncate the dataset for smoke tests
    log_every: int = 20
    eval_every: int = 0  # run KITTI AP on the val split every N epochs (0 = off); used for selection if select_by="ap"
    eval_limit: int | None = None  # cap the number of val images used for that periodic AP (None = all of val)
    tf32: bool = True  # allow TF32 matmuls/convs on Ampere+ GPUs (RTX 40xx)
    cudnn_benchmark: bool = False  # autotuner: can be faster but may spike VRAM while it tries algorithms


    def __post_init__(self) -> None:
        if self.select_by not in SELECT_CHOICES:
            raise ValueError(f"select_by must be one of {SELECT_CHOICES}, got {self.select_by!r}")
        if self.select_by == "ap" and self.eval_every < 1:
            raise ValueError('select_by="ap" needs eval_every >= 1 (AP is only measured on evaluation epochs)')


@dataclass
class ExperimentConfig:
    name: str = "baseline"
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    loss: LossConfig = field(default_factory=LossConfig)
    train: TrainConfig = field(default_factory=TrainConfig)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "ExperimentConfig":
        return _build(cls, raw)

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        return cls.from_dict(json.loads(Path(path).read_text()))

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))


def _build(klass, raw: dict[str, Any]):
    known = {f.name: f for f in fields(klass)}
    unknown = set(raw) - set(known)
    if unknown:
        raise ValueError(f"Unknown keys for {klass.__name__}: {sorted(unknown)}")
    kwargs = {}
    for key, value in raw.items():
        factory = known[key].default_factory
        default = factory() if factory is not MISSING else None
        if is_dataclass(default) and isinstance(value, dict):
            kwargs[key] = _build(type(default), value)
        elif key == "image_size":
            kwargs[key] = tuple(value)
        else:
            kwargs[key] = value
    return klass(**kwargs)
