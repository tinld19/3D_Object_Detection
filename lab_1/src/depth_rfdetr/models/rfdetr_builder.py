"""Build RF-DETR's LWDETR module (backbone + transformer + 2D heads) and load compatible weights."""
from __future__ import annotations

import os

import torch
from torch import nn

_VARIANTS = {"nano": "RFDETRNanoConfig", "small": "RFDETRSmallConfig", "medium": "RFDETRMediumConfig",
             "large": "RFDETRLargeConfig"}
_QUERY_PARAMS = ("refpoint_embed.weight", "query_feat.weight")


def default_pretrained(variant: str) -> str:
    """Official weights file name for a variant, as defined by the installed rfdetr (e.g. ``rf-detr-nano.pth``)."""
    from rfdetr import config as rf_config

    if variant not in _VARIANTS:
        raise ValueError(f"variant must be one of {tuple(_VARIANTS)}")
    return str(getattr(rf_config, _VARIANTS[variant]).model_fields["pretrain_weights"].default)


def build_rfdetr(variant: str, num_classes: int, num_queries: int, device: str = "cpu") -> nn.Module:
    """Instantiate an LWDETR without downloading weights (group_detr=1: one query group)."""
    from rfdetr import config as rf_config
    from rfdetr.models.lwdetr import build_model_from_config

    if variant not in _VARIANTS:
        raise ValueError(f"variant must be one of {tuple(_VARIANTS)}")
    cfg = getattr(rf_config, _VARIANTS[variant])(
        pretrain_weights=None, num_classes=num_classes, num_queries=num_queries, group_detr=1, device=device)
    return build_model_from_config(cfg)


def load_pretrained(model: nn.Module, path: str) -> dict[str, int]:
    """Load every tensor of an RF-DETR checkpoint whose shape fits; slice query tables when larger.

    If ``path`` does not exist but is an official RF-DETR file name (``rf-detr-nano.pth``) it is downloaded first.
    Class heads (different class count) are skipped automatically. Returns counts for logging.
    """
    if not os.path.isfile(path):
        from rfdetr.assets.model_weights import download_pretrain_weights

        download_pretrain_weights(path)  # fetches official files such as rf-detr-nano.pth; no-op for other names
    if not os.path.isfile(path):
        raise FileNotFoundError(f"Pretrained weights not found and not an official RF-DETR file name: {path}")
    state = torch.load(path, map_location="cpu", weights_only=False)
    state = state.get("model", state.get("state_dict", state))
    own = model.state_dict()
    loaded, skipped = {}, []
    for key, value in state.items():
        key = key.removeprefix("module.")
        target = own.get(key)
        if target is None:
            skipped.append(key)
        elif value.shape == target.shape:
            loaded[key] = value
        elif key in _QUERY_PARAMS and value.shape[1:] == target.shape[1:] and value.shape[0] >= target.shape[0]:
            loaded[key] = value[: target.shape[0]]
        else:
            skipped.append(key)
    model.load_state_dict(loaded, strict=False)
    return {"loaded": len(loaded), "skipped": len(skipped), "total": len(own)}
