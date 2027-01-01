"""DepthRFDETR: RF-DETR (learnable queries, deformable decoder) extended with a depth branch and 3D heads.

The RF-DETR backbone, projector, two-stage query selection and decoder are used as-is from the ``rfdetr``
library; this module re-implements only the forward glue so that (a) a foreground-depth branch reads the
projector features, (b) fused RGB-depth features replace the memory the decoder cross-attends to, and (c) 3D
heads run on every decoder layer's hidden states. Non-square (H, W) inputs are handled natively.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from depth_rfdetr.config import DataConfig, ModelConfig
from depth_rfdetr.constants import IMAGENET_MEAN, IMAGENET_STD, TARGET_CLASSES

from .depth_branch import DepthBranch, sample_depth_at
from .depth_decoder import DepthAwareDecoding
from .fusion import build_fusion
from .heads import Heads3D, depth_ensemble
from .rfdetr_builder import build_rfdetr, load_pretrained


class DepthRFDETR(nn.Module):
    def __init__(self, model_cfg: ModelConfig, data_cfg: DataConfig, mean_dims: torch.Tensor,
                 num_classes: int = len(TARGET_CLASSES)) -> None:
        super().__init__()
        self.cfg, self.num_classes = model_cfg, num_classes
        self.depth_map_in_ensemble = True  # eval-time ablation: evaluate.py --no-depth-map-ensemble
        self.detr = build_rfdetr(model_cfg.variant, num_classes, model_cfg.num_queries)
        self.load_report = (load_pretrained(self.detr, model_cfg.pretrained_weights)
                            if model_cfg.pretrained_weights else None)
        d_model = self.detr.transformer.d_model
        if model_cfg.use_depth:
            self.depth_branch = DepthBranch(d_model, data_cfg.depth_bins, data_cfg.depth_min, data_cfg.depth_max)
        else:
            self.depth_branch = None
        self.fusion = build_fusion(model_cfg.fusion, d_model) if model_cfg.fusion != "none" else None
        self.heads3d = Heads3D(num_classes, mean_dims, data_cfg.orient_bins, d_model)
        # built after the shared modules so their random initialisation is the same with and without Phase 5
        self.depth_decoder = DepthAwareDecoding(
            self.detr.transformer.decoder.layers, model_cfg.num_queries, d_model,
            depth_queries=model_cfg.depth_queries, depth_reference=model_cfg.depth_reference,
            uncertainty_sampling=model_cfg.uncertainty_sampling,
        ) if model_cfg.depth_aware_decoder else None
        self.register_buffer("pix_mean", torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1))
        self.register_buffer("pix_std", torch.tensor(IMAGENET_STD).view(1, 3, 1, 1))
        if model_cfg.freeze_backbone:
            for p in self.detr.backbone.parameters():
                p.requires_grad_(False)

    # ------------------------------------------------------------------ helpers
    def feature_size(self, image_size: tuple[int, int]) -> tuple[int, int]:
        """(h, w) of the projector feature map for an (H, W) input, found with a throwaway forward."""
        from rfdetr.utilities.tensors import nested_tensor_from_tensor_list

        was_training = self.training
        self.eval()
        with torch.no_grad():
            dummy = torch.zeros(1, 3, *image_size, device=self.pix_mean.device)
            feats, _, _ = self.detr.backbone(nested_tensor_from_tensor_list(dummy))
        self.train(was_training)
        return tuple(feats[0].decompose()[0].shape[-2:])

    def _boxes(self, hs: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Normalised cxcywh boxes for every decoder layer: [L,B,N,4]."""
        delta = self.detr.bbox_embed(hs)
        if self.detr.bbox_reparam:
            cxcy = delta[..., :2] * ref[..., 2:] + ref[..., :2]
            wh = delta[..., 2:].exp() * ref[..., 2:]
            return torch.cat([cxcy, wh], dim=-1)
        return (delta + ref).sigmoid()

    # ------------------------------------------------------------------ forward
    def forward(self, images: torch.Tensor, p2: torch.Tensor) -> dict:
        """images: [B,3,H,W] in [0,1]; p2: [B,12] (already rescaled to the input size)."""
        from rfdetr.utilities.tensors import nested_tensor_from_tensor_list

        img_h = images.shape[-2]
        detr = self.detr
        x = (images - self.pix_mean) / self.pix_std
        features, poss, _ = detr.backbone(nested_tensor_from_tensor_list(x))
        srcs, masks = zip(*(f.decompose() for f in features))
        srcs = list(srcs)

        depth = None
        if self.depth_branch is not None:
            depth = self.depth_branch(srcs[0])
            for i, src in enumerate(srcs if self.fusion is not None else []):
                feat = depth["depth_feat"]
                if feat.shape[-2:] != src.shape[-2:]:
                    feat = F.interpolate(feat, size=src.shape[-2:], mode="bilinear", align_corners=False)
                srcs[i] = self.fusion(src, feat)

        n = self.cfg.num_queries
        if self.depth_decoder is not None:
            self.depth_decoder.start(depth, poss[0])
        try:
            outs = detr.transformer(srcs, list(masks), poss, detr.refpoint_embed.weight[:n],
                                    detr.query_feat.weight[:n])
        finally:
            if self.depth_decoder is not None:
                self.depth_decoder.stop()
        hs, ref, hs_enc, boxes_enc = outs[:4]
        boxes = self._boxes(hs, ref)  # [L,B,N,4]
        logits = detr.class_embed(hs)[..., : self.num_classes]

        f_y = p2[:, 5:6].to(hs.dtype)
        d_map_src = depth["depth_map"] if depth is not None and self.depth_map_in_ensemble else None
        layers = []
        for l in range(hs.shape[0]):
            out = self.heads3d(hs[l], boxes[l], logits[l])
            out.update(logits=logits[l], boxes2d=boxes[l])
            box_h_px = boxes[l][..., 3] * img_h
            d_geo = f_y * out["dims"][..., 0] / box_h_px.clamp_min(1.0)
            d_map = sample_depth_at(d_map_src, out["center3d"].detach()) if d_map_src is not None else None
            out["depth"], out["depth_weights"] = depth_ensemble(out["d_reg"], d_geo, d_map, out["d_sigma"])
            layers.append(out)

        result = {"aux": layers,
                  "depth_logits": depth["logits"] if depth else None,
                  "depth_map": depth["depth_map"] if depth else None}
        if detr.two_stage and hs_enc is not None:
            result["enc"] = {"logits": detr.transformer.enc_out_class_embed[0](hs_enc)[..., : self.num_classes],
                             "boxes2d": boxes_enc}
        return result
