from __future__ import annotations

from typing import Dict, List, Optional
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from mamba_ssm import Mamba
    try:
        import mamba_ssm.modules.mamba_simple as _mamba_simple
        from causal_conv1d.causal_conv1d_interface import causal_conv1d_fn as _orig_causal_conv1d_fn
        def _compat_causal_conv1d_fn(x, weight, bias=None, seq_idx=None, activation=None):
            if isinstance(seq_idx, str) and activation is None:
                activation = seq_idx
                seq_idx = None
            return _orig_causal_conv1d_fn(x, weight, bias, seq_idx, activation)
        _mamba_simple.causal_conv1d_fn = _compat_causal_conv1d_fn
    except Exception:
        pass
except Exception as _e:
    Mamba = None
    _MAMBA_ERROR = _e
else:
    _MAMBA_ERROR = None


def make_mamba(dim: int, d_state: int = 16, d_conv: int = 4, expand: int = 2) -> nn.Module:
    if Mamba is None:
        raise ImportError(f"mamba_ssm is required for CERD. Import error: {_MAMBA_ERROR}")
    try:
        return Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand, use_fast_path=False)
    except TypeError:
        return Mamba(d_model=dim, d_state=d_state, d_conv=d_conv, expand=expand)


class ConvBNAct(nn.Module):
    def __init__(self, c1: int, c2: int, k: int = 3, s: int = 1, p: Optional[int] = None):
        super().__init__()
        if p is None:
            p = k // 2
        self.net = nn.Sequential(
            nn.Conv2d(c1, c2, k, stride=s, padding=p, bias=False),
            nn.BatchNorm2d(c2),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def class_balanced_ce(logits: torch.Tensor, labels: torch.Tensor, smoothing: float = 0.0, class_weight: Optional[torch.Tensor] = None) -> torch.Tensor:
    return F.cross_entropy(logits.float(), labels, weight=class_weight, label_smoothing=float(smoothing))


def hard_losses(logits: torch.Tensor, evidence_logits: torch.Tensor, labels: torch.Tensor, hard_classes: List[int], major_classes: List[int], margin: float = 0.15, protect_margin: float = 0.60) -> Dict[str, torch.Tensor]:
    device = labels.device
    zero = logits.sum() * 0.0
    hard = torch.as_tensor([int(c) for c in hard_classes], dtype=torch.long, device=device)
    major = torch.as_tensor([int(c) for c in major_classes], dtype=torch.long, device=device)
    if hard.numel() == 0:
        return {"loss_hard_margin": zero, "loss_major_protect": zero, "hard_evidence_stat": zero}
    true = logits.gather(1, labels.view(-1, 1)).squeeze(1)
    hard_logits = logits[:, hard]
    is_hard = (labels.view(-1, 1) == hard.view(1, -1)).any(dim=1)
    if is_hard.any():
        neg = logits.clone()
        neg.scatter_(1, labels.view(-1, 1), -1e4)
        hardest = neg.max(dim=1).values
        loss_h = F.relu(float(margin) - true + hardest)[is_hard].mean()
    else:
        loss_h = zero
    if major.numel() > 0:
        is_major = (labels.view(-1, 1) == major.view(1, -1)).any(dim=1)
    else:
        is_major = ~is_hard
    if is_major.any():
        maj_true = true[is_major].view(-1, 1)
        loss_p = F.relu(hard_logits[is_major] - maj_true + float(protect_margin)).mean()
    else:
        loss_p = zero
    hard_ev = evidence_logits[:, hard].mean() if hard.numel() > 0 else zero
    return {"loss_hard_margin": loss_h, "loss_major_protect": loss_p, "hard_evidence_stat": hard_ev}
