"""Checkpoint I/O. A checkpoint is self-describing: it stores the config and the data needed to rebuild the model."""
from __future__ import annotations

from pathlib import Path

import torch


def save_checkpoint(path: str | Path, model, config: dict, mean_dims: torch.Tensor, epoch: int,
                    best_loss: float, epochs_since_improve: int, optimizer=None, scheduler=None, scaler=None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": model.state_dict(), "config": config, "mean_dims": mean_dims.cpu(),
        "epoch": epoch, "best_loss": best_loss, "epochs_since_improve": epochs_since_improve,
        "optimizer": optimizer.state_dict() if optimizer else None,
        "scheduler": scheduler.state_dict() if scheduler else None,
        "scaler": scaler.state_dict() if scaler else None,
    }, path)


def load_checkpoint(path: str | Path, map_location="cpu") -> dict:
    return torch.load(path, map_location=map_location, weights_only=False)
