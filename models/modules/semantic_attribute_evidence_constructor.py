from __future__ import annotations

from typing import Dict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sage_modules import TYPE_NAMES
from .mamba_utils import ConvBNAct


class SpectralEvidenceEncoder(nn.Module):
    """Encode the center-spectrum and local spectral statistics as spectral evidence tokens."""

    def __init__(self, raw_hsi_channels: int, dim: int, spec_tokens: int = 32, dropout: float = 0.15):
        super().__init__()
        self.raw_hsi_channels = int(raw_hsi_channels)
        self.dim = int(dim)
        self.spec_tokens = int(spec_tokens)
        self.spec_embed = nn.Sequential(
            nn.Linear(4, dim), nn.LayerNorm(dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim)
        )
        self.spec_pos = nn.Parameter(torch.zeros(1, self.spec_tokens, dim))
        self.grad_pos = nn.Parameter(torch.zeros(1, self.spec_tokens, dim))

    def forward(self, hsi_raw: torch.Tensor) -> torch.Tensor:
        b, c, h, w = hsi_raw.shape
        center = hsi_raw[:, :, h // 2, w // 2]
        mean = hsi_raw.flatten(2).mean(dim=-1)
        deriv = F.pad(center[:, 1:] - center[:, :-1], (1, 0), mode="replicate")
        curv = F.pad(deriv[:, 1:] - deriv[:, :-1], (1, 0), mode="replicate")
        center_bins = F.adaptive_avg_pool1d(center[:, None, :], self.spec_tokens).squeeze(1)
        mean_bins = F.adaptive_avg_pool1d(mean[:, None, :], self.spec_tokens).squeeze(1)
        deriv_bins = F.adaptive_avg_pool1d(deriv[:, None, :], self.spec_tokens).squeeze(1)
        curv_bins = F.adaptive_avg_pool1d(curv[:, None, :], self.spec_tokens).squeeze(1)
        raw_pair = torch.stack([center_bins, mean_bins, deriv_bins, curv_bins], dim=-1)
        grad_pair = torch.stack([deriv_bins, curv_bins, center_bins - mean_bins, center_bins.abs()], dim=-1)
        spec = self.spec_embed(raw_pair) + self.spec_pos.to(raw_pair.device, raw_pair.dtype)
        grad = self.spec_embed(grad_pair) + self.grad_pos.to(grad_pair.device, grad_pair.dtype)
        return torch.cat([spec, grad], dim=1)


class SpatialEvidenceEncoder(nn.Module):
    """Encode PCA-HSI patches as grid, ring, and center-background spatial evidence tokens."""

    def __init__(self, pca_channels: int, dim: int, token_grid: int = 5, ring_tokens: int = 4):
        super().__init__()
        self.dim = int(dim)
        self.token_grid = int(token_grid)
        self.ring_tokens = int(ring_tokens)
        self.hsi_spa = nn.Sequential(
            ConvBNAct(pca_channels, dim, 3, 1), ConvBNAct(dim, dim, 3, 1), ConvBNAct(dim, dim, 3, 1)
        )
        self.spa_pos = nn.Parameter(torch.zeros(1, self.token_grid * self.token_grid + self.ring_tokens, dim))

    @staticmethod
    def _ring_tokens(x: torch.Tensor) -> torch.Tensor:
        b, d, h, w = x.shape
        yy, xx = torch.meshgrid(torch.arange(h, device=x.device), torch.arange(w, device=x.device), indexing="ij")
        cy, cx = h // 2, w // 2
        dist = (yy - cy).abs().maximum((xx - cx).abs())
        masks = [dist <= 1, (dist > 1) & (dist <= 2), dist > 2]
        toks = []
        for m in masks:
            mf = m.to(x.dtype).view(1, 1, h, w)
            denom = mf.sum().clamp_min(1.0)
            toks.append((x * mf).sum(dim=(2, 3)) / denom)
        center = x[:, :, cy, cx]
        contrast = center - toks[-1]
        toks.append(contrast)
        return torch.stack(toks, dim=1)

    def forward(self, hsi_pca: torch.Tensor) -> Dict[str, torch.Tensor]:
        hmap = self.hsi_spa(hsi_pca)
        h_grid = F.adaptive_avg_pool2d(hmap, (self.token_grid, self.token_grid)).flatten(2).transpose(1, 2)
        h_ring = self._ring_tokens(hmap)
        spa = torch.cat([h_grid, h_ring], dim=1) + self.spa_pos.to(hmap.device, hmap.dtype)
        return {"spa_tokens": spa, "h_map": hmap}


class AuxiliaryEvidenceEncoder(nn.Module):
    """Encode SAR/LiDAR/auxiliary patches as structural auxiliary evidence tokens."""

    def __init__(self, aux_channels: int, dim: int, token_grid: int = 5):
        super().__init__()
        self.dim = int(dim)
        self.token_grid = int(token_grid)
        self.aux_struct = nn.Sequential(
            ConvBNAct(aux_channels * 2, dim, 3, 1), ConvBNAct(dim, dim, 3, 1), ConvBNAct(dim, dim, 3, 1)
        )
        self.aux_pos = nn.Parameter(torch.zeros(1, self.token_grid * self.token_grid + 3, dim))

    def forward(self, aux: torch.Tensor) -> Dict[str, torch.Tensor]:
        aux_mean = F.avg_pool2d(aux, kernel_size=3, stride=1, padding=1)
        aux_var = (aux - aux_mean).pow(2)
        amap = self.aux_struct(torch.cat([aux, aux_var], dim=1))
        a_grid = F.adaptive_avg_pool2d(amap, (self.token_grid, self.token_grid)).flatten(2).transpose(1, 2)
        a_mean = amap.flatten(2).mean(dim=-1)
        a_std = amap.flatten(2).std(dim=-1, unbiased=False)
        a_center = amap[:, :, amap.shape[2] // 2, amap.shape[3] // 2]
        aux_extra = torch.stack([a_mean, a_std, a_center], dim=1)
        aux_tok = torch.cat([a_grid, aux_extra], dim=1) + self.aux_pos.to(amap.device, amap.dtype)
        return {"aux_tokens": aux_tok, "aux_map": amap}


class CrossModalReliabilityEstimator(nn.Module):
    """Estimate sample-level auxiliary reliability from HSI spatial and auxiliary structural maps."""

    def __init__(self, dim: int, dropout: float = 0.15):
        super().__init__()
        self.dim = int(dim)
        self.rel_head = nn.Sequential(
            nn.Conv2d(dim * 5, dim, 1, bias=False), nn.GELU(), nn.Dropout2d(dropout),
            nn.Conv2d(dim, max(8, dim // 2), 1, bias=False), nn.GELU(),
            nn.Conv2d(max(8, dim // 2), 1, 1, bias=True),
        )
        nn.init.constant_(self.rel_head[-1].bias, -1.0)
        self.rel_embed = nn.Sequential(nn.Linear(4, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, hmap: torch.Tensor, amap: torch.Tensor) -> Dict[str, torch.Tensor]:
        diff = torch.abs(hmap - amap)
        prod = hmap * amap
        cos = (F.normalize(hmap.float(), dim=1) * F.normalize(amap.float(), dim=1)).sum(dim=1, keepdim=True).to(hmap.dtype)
        rel_map = torch.sigmoid(self.rel_head(torch.cat([hmap, amap, diff, prod, cos.expand_as(hmap)], dim=1)))
        rel_mean = rel_map.flatten(1).mean(dim=1, keepdim=True)
        rel_std = rel_map.flatten(1).std(dim=1, keepdim=True, unbiased=False)
        rel_min = rel_map.flatten(1).amin(dim=1, keepdim=True)
        rel_max = rel_map.flatten(1).amax(dim=1, keepdim=True)
        rel_token = self.rel_embed(torch.stack([rel_mean, rel_std, rel_min, rel_max], dim=-1).to(hmap.dtype))
        return {
            "rel_tokens": rel_token,
            "reliability_map": rel_map,
            "sample_reliability": rel_mean,
        }


class LearnableEvidenceQueryProjector(nn.Module):
    """Learn normalized queries for each class and evidence type."""

    def __init__(
        self,
        num_classes: int,
        state_dim: int,
        init_temperature: float = 10.0,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.state_dim = int(state_dim)
        self.query = nn.Parameter(torch.empty(self.num_classes, len(TYPE_NAMES), self.state_dim))
        nn.init.trunc_normal_(self.query, std=0.02)
        self.logit_scale = nn.Parameter(torch.tensor(math.log(float(init_temperature))))

    def queries(self) -> torch.Tensor:
        return F.normalize(self.query, dim=-1)

    def unpack(self) -> Dict[str, torch.Tensor]:
        q = self.queries()
        return {
            "attr_queries": q,
            "q_cls": q[:, 0, :],
            "q_spec": q[:, 1, :],
            "q_spa": q[:, 2, :],
            "q_aux": q[:, 3, :],
        }

    def logits(self, x: torch.Tensor, q_type: str = "cls") -> torch.Tensor:
        idx = TYPE_NAMES.index(q_type)
        q = self.queries()[:, idx, :].to(device=x.device, dtype=x.dtype)
        x = F.normalize(x.float(), dim=-1)
        q = F.normalize(q.float(), dim=-1)
        scale = self.logit_scale.exp().clamp(1.0, 50.0)
        return (scale * (x @ q.t())).to(dtype=x.dtype)

    def reg_losses(self) -> Dict[str, torch.Tensor]:
        q = self.queries()
        qn = F.normalize(q.float(), dim=-1)
        eye_c = torch.eye(self.num_classes, device=q.device, dtype=qn.dtype)
        div_terms = []
        for t in range(len(TYPE_NAMES)):
            gram = qn[:, t, :] @ qn[:, t, :].t()
            div_terms.append((gram - eye_c).abs().mean())
        diversity = torch.stack(div_terms).mean()
        gram_type = torch.einsum("ctd,csd->cts", qn, qn)
        eye_t = torch.eye(len(TYPE_NAMES), device=q.device, dtype=qn.dtype)[None]
        type_orth = (gram_type - eye_t).abs().mean()
        zero = q.sum() * 0.0
        return {
            "loss_attr_text_reg": zero,
            "loss_attr_diversity": diversity,
            "loss_type_orthogonal": type_orth,
        }


class SemanticAttributeEvidenceConstructor(nn.Module):
    """Construct spectral, spatial, auxiliary, and relational evidence tokens."""

    def __init__(
        self,
        raw_hsi_channels: int,
        pca_channels: int,
        aux_channels: int,
        dim: int,
        num_classes: int,
        spec_tokens: int = 32,
        token_grid: int = 5,
        ring_tokens: int = 4,
        dropout: float = 0.15,
        evidence_dropout: float = 0.10,
        init_temperature: float = 10.0,
    ):
        super().__init__()
        self.dim = int(dim)
        self.evidence_dropout = float(evidence_dropout)
        self.spectral_encoder = SpectralEvidenceEncoder(raw_hsi_channels, dim, spec_tokens=spec_tokens, dropout=dropout)
        self.spatial_encoder = SpatialEvidenceEncoder(pca_channels, dim, token_grid=token_grid, ring_tokens=ring_tokens)
        self.auxiliary_encoder = AuxiliaryEvidenceEncoder(aux_channels, dim, token_grid=token_grid)
        self.reliability_estimator = CrossModalReliabilityEstimator(dim, dropout=dropout)
        self.attribute_projector = LearnableEvidenceQueryProjector(
            num_classes=num_classes,
            state_dim=dim,
            init_temperature=init_temperature,
        )
        self.out_norm = nn.LayerNorm(dim)

    def forward(self, hsi_raw: torch.Tensor, hsi_pca: torch.Tensor, aux: torch.Tensor) -> Dict[str, torch.Tensor]:
        spec = self.spectral_encoder(hsi_raw)
        spa_out = self.spatial_encoder(hsi_pca)
        aux_out = self.auxiliary_encoder(aux)
        rel_out = self.reliability_estimator(spa_out["h_map"], aux_out["aux_map"])
        spa = spa_out["spa_tokens"]
        aux_tok = aux_out["aux_tokens"]
        rel_token = rel_out["rel_tokens"]
        tokens = torch.cat([spec, spa, aux_tok, rel_token], dim=1)
        type_ids = torch.cat([
            torch.zeros(spec.size(1), dtype=torch.long, device=tokens.device),
            torch.ones(spa.size(1), dtype=torch.long, device=tokens.device),
            torch.full((aux_tok.size(1),), 2, dtype=torch.long, device=tokens.device),
            torch.full((1,), 3, dtype=torch.long, device=tokens.device),
        ], dim=0)
        if self.training and self.evidence_dropout > 0:
            keep = torch.ones(tokens.shape[:2], device=tokens.device, dtype=tokens.dtype)
            maskable = (type_ids != 3).view(1, -1).expand_as(keep)
            drop = (torch.rand_like(keep) < self.evidence_dropout) & maskable
            keep = keep.masked_fill(drop, 0.0).unsqueeze(-1)
            tokens = tokens * keep / (1.0 - self.evidence_dropout)
        tokens = self.out_norm(tokens)
        q = self.attribute_projector.unpack()
        return {
            "tokens": tokens,
            "evidence_tokens": tokens,
            "type_ids": type_ids,
            "h_map": spa_out["h_map"],
            "aux_map": aux_out["aux_map"],
            "reliability_map": rel_out["reliability_map"],
            "sample_reliability": rel_out["sample_reliability"],
            "spec_tokens_raw": spec,
            "spa_tokens_raw": spa,
            "aux_tokens_raw": aux_tok,
            **q,
        }
