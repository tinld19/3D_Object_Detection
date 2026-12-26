"""Efficiency measurements: parameters per module group, latency/FPS/VRAM and FLOPs."""
from __future__ import annotations

import time

import torch


def count_parameters(model) -> dict[str, float]:
    """Parameter counts (millions) for the proposal's accounting groups."""
    def millions(module) -> float:
        return sum(p.numel() for p in module.parameters()) / 1e6 if module is not None else 0.0

    groups = {
        "backbone": model.detr.backbone, "transformer": model.detr.transformer,
        "depth_branch": model.depth_branch, "fusion": model.fusion, "heads_3d": model.heads3d,
        "depth_decoder": model.depth_decoder,
    }
    counts = {name: millions(m) for name, m in groups.items()}
    counts["total"] = millions(model)
    counts["trainable"] = sum(p.numel() for p in model.parameters() if p.requires_grad) / 1e6
    return counts


def _sync(device: str) -> None:
    if device.startswith("cuda"):
        torch.cuda.synchronize()
    elif device == "mps":
        torch.mps.synchronize()


@torch.no_grad()
def benchmark_latency(model, image_size: tuple[int, int], device: str, warmup: int = 10, iters: int = 50,
                      batch_size: int = 1) -> dict[str, float]:
    """Mean/std latency (ms), FPS and peak VRAM (MB, CUDA only) for the full forward pass."""
    model.eval().to(device)
    images = torch.rand(batch_size, 3, *image_size, device=device)
    p2 = torch.tensor([[720.0, 0, image_size[1] / 2, 0, 0, 720.0, image_size[0] / 2, 0, 0, 0, 1, 0]],
                      device=device).repeat(batch_size, 1)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
    for _ in range(warmup):
        model(images, p2)
    times = []
    for _ in range(iters):
        _sync(device)
        start = time.perf_counter()
        model(images, p2)
        _sync(device)
        times.append((time.perf_counter() - start) * 1000)
    t = torch.tensor(times)
    out = {"latency_ms": float(t.mean()), "latency_std_ms": float(t.std()) if iters > 1 else 0.0,
           "fps": 1000.0 * batch_size / float(t.mean())}
    if device.startswith("cuda"):
        out["peak_vram_mb"] = torch.cuda.max_memory_allocated() / 2 ** 20
    return out


def count_flops(model, image_size: tuple[int, int], device: str = "cpu") -> float:
    """GFLOPs of one forward pass. Custom CUDA/pure-python ops the counter does not know are not included."""
    from torch.utils.flop_counter import FlopCounterMode

    model.eval().to(device)
    images = torch.rand(1, 3, *image_size, device=device)
    p2 = torch.tensor([[720.0, 0, image_size[1] / 2, 0, 0, 720.0, image_size[0] / 2, 0, 0, 0, 1, 0]], device=device)
    # grad mode stays on: the counter's module tracker needs autograd graph nodes to attach its hooks
    with FlopCounterMode(display=False) as counter:
        model(images, p2)
    return counter.get_total_flops() / 1e9
