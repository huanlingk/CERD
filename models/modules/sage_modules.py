from __future__ import annotations

import torch

from .mamba_utils import class_balanced_ce, hard_losses

TYPE_NAMES = ("cls", "spec", "spa", "aux")
EVIDENCE_TYPE_NAMES = ("spec", "spa", "aux", "rel")


def _safe_logit(x: torch.Tensor, eps: float = 1e-4) -> torch.Tensor:
    x = x.clamp(eps, 1.0 - eps)
    return torch.log(x / (1.0 - x))


def _masked_mean(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Mean over sequence dimension with a one-dimensional boolean mask."""
    mask_f = mask.to(device=x.device, dtype=x.dtype).view(1, -1, 1)
    denom = mask_f.sum(dim=1).clamp_min(1.0)
    return (x * mask_f).sum(dim=1) / denom
