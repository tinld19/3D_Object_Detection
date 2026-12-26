"""Phase 5: depth-aware decoding on top of RF-DETR's decoder layers, attached with forward hooks.

The library's decoder is not forked: a pre-hook on every ``TransformerDecoderLayer`` may move/rescale the reference
box its deformable attention samples around, and a post-hook lets the object query read a paired depth query. Every
addition is zero-initialised, so a freshly built model computes exactly what RF-DETR does.

- Depth Queries: one learnable depth query per object query, updated layer by layer by cross-attending to the depth
  features; the object query receives it through a zero-initialised projection.
- Depth-based reference points: an offset (at most half a box) predicted from the depth query and the depth-map value
  at the reference point.
- Uncertainty-aware sampling: the sampling window grows with the entropy of the depth distribution at the reference
  point, by a learnt factor ``exp(alpha * entropy)``.
"""
from __future__ import annotations

import math
from functools import partial

import torch
import torch.nn as nn

from .depth_branch import sample_depth_at, sine_depth_embed


def depth_entropy(logits: torch.Tensor) -> torch.Tensor:
    """Entropy of the depth-bin distribution scaled to [0,1]: [B,bins+1,h,w] -> [B,h,w]."""
    log_p = logits.float().log_softmax(dim=1)
    return -(log_p.exp() * log_p).sum(dim=1) / math.log(logits.shape[1])


class DepthAwareDecoding(nn.Module):
    def __init__(self, decoder_layers: nn.ModuleList, num_queries: int, d_model: int = 256, heads: int = 8,
                 depth_queries: bool = True, depth_reference: bool = True, uncertainty_sampling: bool = True):
        super().__init__()
        if depth_reference and not depth_queries:
            raise ValueError("depth_reference needs depth_queries")
        self.depth_queries, self.depth_reference = depth_queries, depth_reference
        self.uncertainty_sampling = uncertainty_sampling
        self.d_model = d_model
        n = len(decoder_layers)
        if depth_queries:
            self.queries = nn.Embedding(num_queries, d_model)
            self.attn = nn.ModuleList(nn.MultiheadAttention(d_model, heads, batch_first=True) for _ in range(n))
            self.norm = nn.ModuleList(nn.LayerNorm(d_model) for _ in range(n))
            self.out_proj = nn.ModuleList(_zero(nn.Linear(d_model, d_model)) for _ in range(n))
        if depth_reference:
            self.ref_offset = nn.ModuleList(
                nn.Sequential(nn.Linear(2 * d_model, d_model), nn.ReLU(inplace=True), _zero(nn.Linear(d_model, 2)))
                for _ in range(n))
        if uncertainty_sampling:
            self.alpha = nn.Parameter(torch.zeros(n))
        self.context: dict | None = None  # per-forward state shared by the hooks
        for i, layer in enumerate(decoder_layers):
            layer.register_forward_pre_hook(partial(self._before_layer, i), with_kwargs=True)
            layer.register_forward_hook(partial(self._after_layer, i), with_kwargs=True)

    # ------------------------------------------------------------------ per-forward state
    def start(self, depth: dict[str, torch.Tensor], pos: torch.Tensor) -> None:
        """Set the depth branch outputs and the [B,C,h,w] positional encoding before the decoder runs."""
        b = depth["depth_feat"].shape[0]
        self.context = {"logits": depth["logits"], "depth_map": depth["depth_map"]}
        if self.depth_queries:
            self.context["memory"] = (depth["depth_feat"] + pos).flatten(2).transpose(1, 2)
            self.context["state"] = self.queries.weight.unsqueeze(0).expand(b, -1, -1)

    def stop(self) -> None:
        self.context = None

    # ------------------------------------------------------------------ hooks
    def sampling_window(self, ref: torch.Tensor, logits: torch.Tensor, layer_id: int = 0) -> torch.Tensor:
        """Widen reference boxes [B,N,L,4] by ``exp(alpha * entropy at the centre)``."""
        entropy = sample_depth_at(depth_entropy(logits), ref[:, :, 0, :2].float())
        scale = (self.alpha[layer_id] * entropy).clamp(-1.0, 1.0).exp()
        return torch.cat([ref[..., :2], ref[..., 2:] * scale[:, :, None, None].to(ref.dtype)], dim=-1)

    def _before_layer(self, layer_id: int, module, args, kwargs):
        if self.context is None:
            return None
        ref = kwargs["reference_points"]
        if self.depth_reference:
            z = sample_depth_at(self.context["depth_map"].float(), ref[:, :, 0, :2].float())  # [B,N]
            z_embed = sine_depth_embed(z.unsqueeze(-1), self.d_model).squeeze(-1).transpose(1, 2)  # [B,N,C]
            state = self.context["state"]
            delta = self.ref_offset[layer_id](torch.cat([state, z_embed.to(state.dtype)], dim=-1)).tanh()
            xy = ref[..., :2] + (0.5 * delta[:, :, None] * ref[..., 2:]).to(ref.dtype)
            ref = torch.cat([xy, ref[..., 2:]], dim=-1)
        if self.uncertainty_sampling:
            ref = self.sampling_window(ref, self.context["logits"], layer_id)
        return args, {**kwargs, "reference_points": ref}

    def _after_layer(self, layer_id: int, module, args, kwargs, output):
        if self.context is None or not self.depth_queries:
            return None
        state, memory = self.context["state"], self.context["memory"]
        query = state + output + kwargs["query_pos"]
        read = self.attn[layer_id](query, memory, memory, need_weights=False)[0]
        state = self.norm[layer_id](state + read)
        self.context["state"] = state
        return output + self.out_proj[layer_id](state)


def _zero(layer: nn.Linear) -> nn.Linear:
    nn.init.zeros_(layer.weight)
    nn.init.zeros_(layer.bias)
    return layer
