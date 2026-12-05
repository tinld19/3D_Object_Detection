"""Parameters (per module group), latency/FPS/VRAM and FLOPs of a model.
    python scripts/benchmark.py --config configs/fusion_gated.json --device cuda
    python scripts/benchmark.py --checkpoint runs/fusion-gated/best.pt
"""
import _bootstrap  # noqa: F401
import argparse
import json

import torch

from depth_rfdetr.config import ExperimentConfig
from depth_rfdetr.engine import build_model_from_checkpoint
from depth_rfdetr.evaluation import benchmark_latency, count_flops, count_parameters
from depth_rfdetr.models import DepthRFDETR
from depth_rfdetr.utils import select_device


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config")
    src.add_argument("--checkpoint")
    p.add_argument("--device")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--output")
    args = p.parse_args()

    device = select_device(args.device)
    if args.checkpoint:
        model, cfg = build_model_from_checkpoint(args.checkpoint, device)
    else:
        cfg = ExperimentConfig.from_json(args.config)
        cfg.model.pretrained_weights = None
        model = DepthRFDETR(cfg.model, cfg.data, torch.ones(3, 3)).to(device)
    size = cfg.data.image_size
    report = {"name": cfg.name, "input": list(size), "device": device,
              "params_m": count_parameters(model),
              "gflops": count_flops(model, size, "cpu" if device == "mps" else device),
              **benchmark_latency(model, size, device, args.warmup, args.iters)}
    print(json.dumps(report, indent=2))
    if args.output:
        open(args.output, "w").write(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
