"""Hungarian matching of queries to ground truth."""
import torch
from scipy.optimize import linear_sum_assignment

from .box_ops import cxcywh_to_xyxy, pairwise_giou

FOCAL_ALPHA = 0.25
FOCAL_GAMMA = 2.0


def focal_cost(logits: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    prob = logits.sigmoid()
    neg = (1 - FOCAL_ALPHA) * prob ** FOCAL_GAMMA * -(1 - prob + 1e-8).log()
    pos = FOCAL_ALPHA * (1 - prob) ** FOCAL_GAMMA * -(prob + 1e-8).log()
    return (pos - neg)[:, labels]


@torch.no_grad()
def hungarian_match(layer: dict, targets: list[dict], weights: dict, use_3d: bool = True):
    """Per image returns (query_idx, gt_idx). 3D cost terms are used only when ``use_3d`` and present."""
    matches = []
    for b, t in enumerate(targets):
        if t["labels"].shape[0] == 0:
            empty = torch.empty(0, dtype=torch.long)
            matches.append((empty, empty.clone()))
            continue
        pb, tb = layer["boxes2d"][b].float(), t["boxes2d"].float()
        cost = (weights["class"] * focal_cost(layer["logits"][b].float(), t["labels"])
                + weights["box"] * torch.cdist(pb, tb, p=1)
                + weights["giou"] * (1 - pairwise_giou(cxcywh_to_xyxy(pb), cxcywh_to_xyxy(tb))))
        if use_3d and "center3d" in layer:
            cost = cost + weights["center"] * torch.cdist(layer["center3d"][b].float(), t["center3d"].float(), p=1)
            cost = cost + weights["depth"] * (layer["depth"][b].float()[:, None] - t["depth"].float()[None]).abs()
        cost = torch.nan_to_num(cost.detach().cpu(), nan=1e6, posinf=1e6, neginf=-1e6)
        qi, gi = linear_sum_assignment(cost.numpy())
        matches.append((torch.as_tensor(qi, dtype=torch.long), torch.as_tensor(gi, dtype=torch.long)))
    return matches
