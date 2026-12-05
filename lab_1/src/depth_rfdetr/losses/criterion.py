"""Set-prediction loss: 2D (class/box/GIoU), 3D (centre/depth/dims/orientation) and foreground depth map."""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from depth_rfdetr.config import LossConfig
from depth_rfdetr.geometry import bin_values

from .box_ops import cxcywh_to_xyxy, paired_giou
from .matcher import FOCAL_ALPHA, FOCAL_GAMMA, hungarian_match

_LOSS_KEYS = ("loss_class", "loss_box", "loss_giou", "loss_center", "loss_depth", "loss_dim", "loss_orient")


def sigmoid_focal(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    prob = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    p_t = prob * targets + (1 - prob) * (1 - targets)
    alpha_t = FOCAL_ALPHA * targets + (1 - FOCAL_ALPHA) * (1 - targets)
    return (alpha_t * ce * (1 - p_t) ** FOCAL_GAMMA).sum()


class SetCriterion(nn.Module):
    def __init__(self, cfg: LossConfig, depth_bins: int = 80, depth_min: float = 2.0, depth_max: float = 60.0):
        super().__init__()
        self.cfg = cfg
        self.weights = {"class": cfg.class_, "box": cfg.box, "giou": cfg.giou, "center": cfg.center,
                        "depth": cfg.depth, "dim": cfg.dim, "orient": cfg.orient}
        self.depth_bins, self.depth_min, self.depth_max = depth_bins, depth_min, depth_max
        self.depthmap_scale = 1.0  # ramped from 0 -> 1 by the trainer (warm-up)

    # ------------------------------------------------------------------ 2D only (encoder stage)
    def _loss_2d(self, layer: dict, targets: list[dict]) -> dict:
        matches = hungarian_match(layer, targets, self.weights, use_3d=False)
        num_gt = max(sum(int(t["labels"].shape[0]) for t in targets), 1)
        cls_t = torch.zeros_like(layer["logits"])
        pb, gb = [], []
        for b, (qi, gi) in enumerate(matches):
            if qi.numel():
                qi, gi = qi.to(cls_t.device), gi.to(cls_t.device)
                cls_t[b, qi, targets[b]["labels"][gi]] = 1.0
                pb.append(layer["boxes2d"][b, qi])
                gb.append(targets[b]["boxes2d"][gi])
        loss = sigmoid_focal(layer["logits"], cls_t) / num_gt
        if pb:
            pb, gb = torch.cat(pb), torch.cat(gb)
            loss = loss * self.weights["class"] + (
                self.weights["box"] * F.l1_loss(pb, gb, reduction="sum")
                + self.weights["giou"] * (1 - paired_giou(cxcywh_to_xyxy(pb), cxcywh_to_xyxy(gb))).sum()) / num_gt
        else:
            loss = loss * self.weights["class"]
        return loss

    # ------------------------------------------------------------------ full 2D+3D (decoder layers)
    def _layer_losses(self, layer: dict, targets: list[dict]) -> dict:
        matches = hungarian_match(layer, targets, self.weights)
        logits = layer["logits"]
        num_gt = max(sum(int(t["labels"].shape[0]) for t in targets), 1)
        cls_t = torch.zeros_like(logits)
        pred = {k: [] for k in ("box", "ctr", "dep", "sig", "dim", "bin", "res")}
        gt = {k: [] for k in ("box", "ctr", "dep", "dim", "bin", "res")}
        for b, (qi, gi) in enumerate(matches):
            if qi.numel() == 0:
                continue
            qi, gi = qi.to(logits.device), gi.to(logits.device)
            t = targets[b]
            labels = t["labels"][gi]
            cls_t[b, qi, labels] = 1.0
            pred["box"].append(layer["boxes2d"][b, qi]); pred["ctr"].append(layer["center3d"][b, qi])
            pred["dep"].append(layer["depth"][b, qi]); pred["sig"].append(layer["d_sigma"][b, qi])
            pred["dim"].append(layer["dims_all"][b, qi, labels])
            pred["bin"].append(layer["orient_bin"][b, qi]); pred["res"].append(layer["orient_res"][b, qi])
            gt["box"].append(t["boxes2d"][gi]); gt["ctr"].append(t["center3d"][gi])
            gt["dep"].append(t["depth"][gi]); gt["dim"].append(t["dims"][gi])
            gt["bin"].append(t["orient_bin"][gi]); gt["res"].append(t["orient_res"][gi])

        zero = logits.new_zeros(())
        out = {"loss_class": sigmoid_focal(logits, cls_t) / num_gt}
        if not pred["box"]:
            return {**out, **{k: zero for k in _LOSS_KEYS[1:]}}
        cat = lambda xs: torch.cat(xs, 0)  # noqa: E731
        pb, gb = cat(pred["box"]), cat(gt["box"])
        out["loss_box"] = F.l1_loss(pb, gb, reduction="sum") / num_gt
        out["loss_giou"] = (1 - paired_giou(cxcywh_to_xyxy(pb), cxcywh_to_xyxy(gb))).sum() / num_gt
        out["loss_center"] = F.l1_loss(cat(pred["ctr"]), cat(gt["ctr"]), reduction="sum") / num_gt
        sigma = cat(pred["sig"]).clamp(min=1e-6)
        err = (cat(pred["dep"]) - cat(gt["dep"])).abs()
        out["loss_depth"] = (math.sqrt(2.0) * err / sigma + sigma.log()).sum() / num_gt  # Laplace NLL
        out["loss_dim"] = F.l1_loss(cat(pred["dim"]), cat(gt["dim"]), reduction="sum") / num_gt
        gbin = cat(gt["bin"])
        ce = F.cross_entropy(cat(pred["bin"]), gbin, reduction="sum")
        pres = cat(pred["res"]).gather(1, gbin[:, None]).squeeze(1)
        out["loss_orient"] = (ce + F.smooth_l1_loss(pres, cat(gt["res"]), reduction="sum")) / num_gt
        return out

    def _depthmap_loss(self, logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        target, mask = target.to(logits.device), mask.to(logits.device)
        ce = F.cross_entropy(logits, target, reduction="none")
        loss_ce = (ce * mask).sum() / mask.sum().clamp(min=1)
        fg = mask & (target < self.depth_bins)
        values = bin_values(self.depth_bins, self.depth_min, self.depth_max, logits)
        painted = values[target.clamp(max=self.depth_bins - 1)]
        probs = logits.narrow(1, 0, self.depth_bins).softmax(dim=1)
        expected = (probs * values.view(1, -1, 1, 1)).sum(dim=1)
        loss_l1 = ((expected - painted).abs() * fg).sum() / fg.sum().clamp(min=1)
        return loss_ce + loss_l1

    def forward(self, outputs: dict, targets: list[dict], depth_map_target=None, depth_map_mask=None) -> dict:
        losses = None
        for layer in outputs["aux"]:
            ll = self._layer_losses(layer, targets)
            losses = ll if losses is None else {k: losses[k] + ll[k] for k in _LOSS_KEYS}
        w = self.weights
        total = (w["class"] * losses["loss_class"] + w["box"] * losses["loss_box"] + w["giou"] * losses["loss_giou"]
                 + w["center"] * losses["loss_center"] + w["depth"] * losses["loss_depth"]
                 + w["dim"] * losses["loss_dim"] + w["orient"] * losses["loss_orient"])
        if outputs.get("enc") is not None:
            losses["loss_enc"] = self._loss_2d(outputs["enc"], targets)
            total = total + self.cfg.enc * losses["loss_enc"]
        if outputs.get("depth_logits") is not None:
            if depth_map_target is None or depth_map_mask is None:
                raise ValueError("depth branch is active but depth_map_target/depth_map_mask were not given")
            losses["loss_depthmap"] = self._depthmap_loss(outputs["depth_logits"], depth_map_target, depth_map_mask)
            total = total + self.cfg.depthmap * self.depthmap_scale * losses["loss_depthmap"]
        losses["total"] = total
        return losses
