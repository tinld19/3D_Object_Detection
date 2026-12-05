import torch


def collate_mono3d(batch: list[dict]) -> dict:
    return {
        "stem": [b["stem"] for b in batch],
        "image": torch.stack([b["image"] for b in batch]),
        "p2": torch.stack([b["p2"] for b in batch]),
        "orig_size": torch.stack([b["orig_size"] for b in batch]),
        "targets": [b["targets"] for b in batch],
        "depth_map_target": torch.stack([b["depth_map_target"] for b in batch]),
        "depth_map_mask": torch.stack([b["depth_map_mask"] for b in batch]),
        "flip": [b["flip"] for b in batch],
    }
