"""Train a Depth-Aware RF-DETR variant.  Example:
    python scripts/train.py --config configs/fusion_gated.json --pretrained path/to/rf-detr-nano.pth
"""
import _bootstrap  # noqa: F401
import argparse

from depth_rfdetr.config import ExperimentConfig
from depth_rfdetr.engine import Trainer
from depth_rfdetr.models import default_pretrained


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--config", required=True)
    p.add_argument("--pretrained", help="RF-DETR .pth for initialisation (default: official rf-detr-<variant>.pth, "
                                        "downloaded automatically)")
    p.add_argument("--variant", choices=("nano", "small", "medium", "large"), help="RF-DETR size (overrides config)")
    p.add_argument("--from-scratch", action="store_true", help="random init (no pretrained weights; not advised)")
    p.add_argument("--output-dir")
    p.add_argument("--epochs", type=int)
    p.add_argument("--batch-size", type=int)
    p.add_argument("--device")
    p.add_argument("--resume")
    p.add_argument("--limit", type=int, help="truncate the dataset (smoke test)")
    p.add_argument("--amp", action="store_true", help="mixed precision (CUDA only)")
    p.add_argument("--cudnn-benchmark", action="store_true", help="enable the cuDNN autotuner (may spike VRAM)")
    p.add_argument("--num-workers", type=int, help="dataloader workers")
    p.add_argument("--patience", type=int, help="early-stopping patience (epochs) on validation loss")
    p.add_argument("--eval-every", type=int, help="KITTI AP on val every N epochs (0 = off)")
    p.add_argument("--eval-limit", type=int, help="max val images for the periodic AP")
    p.add_argument("--seed", type=int, help="random seed (default: the config's)")
    p.add_argument("--select-by", choices=("loss", "ap"), help="what best.pt / early stopping follow")
    p.add_argument("--min-epochs", type=int, help="do not stop early before this epoch")
    args = p.parse_args()

    cfg = ExperimentConfig.from_json(args.config)
    if args.variant:
        cfg.model.variant = args.variant
    if args.from_scratch:
        cfg.model.pretrained_weights = None
    elif args.pretrained:
        cfg.model.pretrained_weights = args.pretrained
    elif cfg.model.pretrained_weights is None:
        cfg.model.pretrained_weights = default_pretrained(cfg.model.variant)
    for key in ("output_dir", "epochs", "batch_size", "device", "resume", "limit", "patience", "eval_every",
                "eval_limit", "seed", "select_by", "min_epochs"):
        if getattr(args, key) is not None:
            setattr(cfg.train, key, getattr(args, key))
    if args.amp:
        cfg.train.amp = True
    if args.cudnn_benchmark:
        cfg.train.cudnn_benchmark = True
    if args.num_workers is not None:
        cfg.data.num_workers = args.num_workers
    best = Trainer(cfg).fit()
    if cfg.train.select_by == "ap":
        print(f"done. best selection score (mean moderate 3D AP) {100 * best:.2f}%")
    else:
        print(f"done. best val loss {best:.4f}")


if __name__ == "__main__":
    main()
