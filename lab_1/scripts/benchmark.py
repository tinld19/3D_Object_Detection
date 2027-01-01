"""Parameters (per module group), latency/FPS/VRAM and FLOPs of a model.
    python scripts/benchmark.py --config configs/fusion_gated.json --device cuda
    python scripts/benchmark.py --checkpoint runs/fusion-gated/best.pt
Several models at once, with a Markdown table for the report:
    python scripts/benchmark.py --config configs/*.json --device cuda --output runs/benchmark.json
"""
import _bootstrap  # noqa: F401
import argparse
import json
from pathlib import Path

import torch

from depth_rfdetr.config import ExperimentConfig
from depth_rfdetr.engine import build_model_from_checkpoint
from depth_rfdetr.evaluation import benchmark_latency, count_flops, count_parameters
from depth_rfdetr.models import DepthRFDETR
from depth_rfdetr.utils import select_device


def measure(source: str, is_checkpoint: bool, device: str, iters: int, warmup: int) -> dict:
    if is_checkpoint:
        model, cfg = build_model_from_checkpoint(source, device)
    else:
        cfg = ExperimentConfig.from_json(source)
        cfg.model.pretrained_weights = None
        model = DepthRFDETR(cfg.model, cfg.data, torch.ones(3, 3)).to(device)
    size = cfg.data.image_size
    return {"name": cfg.name, "input": list(size), "device": device,
            "params_m": count_parameters(model),
            "gflops": count_flops(model, size, "cpu" if device == "mps" else device),
            **benchmark_latency(model, size, device, warmup, iters)}


def format_table(reports: list[dict]) -> str:
    lines = ["| Model | Params (M) | GFLOPs | Latency (ms) | FPS | VRAM (MB) |",
             "| --- | --- | --- | --- | --- | --- |"]
    for r in reports:
        vram = f"{r['peak_vram_mb']:.0f}" if "peak_vram_mb" in r else "-"  # measured on CUDA only
        lines.append(f"| {r['name']} | {r['params_m']['total']:.2f} | {r['gflops']:.1f} | "
                     f"{r['latency_ms']:.1f} ± {r['latency_std_ms']:.1f} | {r['fps']:.1f} | {vram} |")
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", nargs="+")
    src.add_argument("--checkpoint", nargs="+")
    p.add_argument("--device")
    p.add_argument("--iters", type=int, default=50)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--output", help="JSON file; a .md table is written next to it")
    args = p.parse_args()

    device = select_device(args.device)
    reports = [measure(s, bool(args.checkpoint), device, args.iters, args.warmup)
               for s in (args.checkpoint or args.config)]
    print(json.dumps(reports, indent=2))
    table = format_table(reports)
    print(table)
    if args.output:
        out = Path(args.output)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(reports, indent=2))
        out.with_suffix(".md").write_text(table + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
