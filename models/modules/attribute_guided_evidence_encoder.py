from __future__ import annotations

from typing import Dict
import torch
import torch.nn as nn

from .sage_modules import EVIDENCE_TYPE_NAMES, _masked_mean
from .mamba_utils import make_mamba


class EvidenceTypeContextBuilder(nn.Module):
    """Build evidence-type semantic contexts from class-level attribute queries."""

    def forward(self, attr_queries: torch.Tensor) -> torch.Tensor:
        return torch.stack([
            attr_queries[:, 1, :].mean(dim=0),  # spectral evidence context
            attr_queries[:, 2, :].mean(dim=0),  # spatial evidence context
            attr_queries[:, 3, :].mean(dim=0),  # auxiliary evidence context
            attr_queries[:, 0, :].mean(dim=0),  # reliability/class evidence context
        ], dim=0)


class SemanticReliabilitySSMBlock(nn.Module):
    """Selective SSM block conditioned by evidence type, semantic context, and reliability."""

    def __init__(self, dim: int, d_state: int = 24, d_conv: int = 4, expand: int = 2, dropout: float = 0.15):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.mamba = make_mamba(dim, d_state=d_state, d_conv=d_conv, expand=expand)
        self.type_embed = nn.Embedding(len(EVIDENCE_TYPE_NAMES), dim)
        self.sem_gate = nn.Sequential(nn.Linear(dim * 3, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim))
        self.rel_gate = nn.Sequential(nn.Linear(dim * 2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.ffn = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim * 3), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim * 3, dim))
        self.state_scale = nn.Parameter(torch.tensor(0.25))
        self.ffn_scale = nn.Parameter(torch.tensor(0.18))

    def forward(self, x: torch.Tensor, type_ids: torch.Tensor, type_context: torch.Tensor, rel_context: torch.Tensor) -> torch.Tensor:
        b, n, d = x.shape
        te = self.type_embed(type_ids).to(x.device, x.dtype).unsqueeze(0).expand(b, n, d)
        tc = type_context.index_select(0, type_ids).to(x.device, x.dtype).unsqueeze(0).expand(b, n, d)
        rc = rel_context.to(x.device, x.dtype).view(b, 1, d).expand(b, n, d)
        sg = torch.sigmoid(self.sem_gate(torch.cat([x, te, tc], dim=-1)))
        rg = torch.sigmoid(self.rel_gate(torch.cat([x, rc], dim=-1)))
        zin = self.norm(x + te + sg * tc + rg * rc)
        y = self.mamba(zin)
        x = x + self.state_scale.tanh() * y
        x = x + self.ffn_scale.tanh() * self.ffn(x)
        return x


class EvidenceMemoryInteraction(nn.Module):
    """Mamba interaction over pooled spectral, spatial, auxiliary, and reliability memories."""

    def __init__(self, dim: int, depth: int = 2, d_state: int = 24, d_conv: int = 4, expand: int = 2, dropout: float = 0.15):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), make_mamba(dim, d_state=d_state, d_conv=d_conv, expand=expand))
            for _ in range(int(depth))
        ])
        self.proj_back = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, dim))
        self.scale = nn.Parameter(torch.tensor(0.25))

    def forward(self, x: torch.Tensor, type_ids: torch.Tensor, type_context: torch.Tensor) -> torch.Tensor:
        mems = []
        for t in range(len(EVIDENCE_TYPE_NAMES)):
            mem = _masked_mean(x, type_ids == t)
            mems.append(mem + type_context[t].to(x.device, x.dtype).view(1, -1))
        m = torch.stack(mems, dim=1)
        for blk in self.blocks:
            m = m + 0.25 * blk(m)
        add = self.proj_back(m)
        add_tokens = add[:, type_ids, :]
        return x + self.scale.tanh() * add_tokens


class AttributeGuidedEvidenceMambaEncoder(nn.Module):
    """Model interactions between evidence tokens with Mamba."""

    def __init__(self, dim: int, token_depth: int = 3, memory_depth: int = 2, d_state: int = 24, d_conv: int = 4, expand: int = 2, dropout: float = 0.15):
        super().__init__()
        self.context_builder = EvidenceTypeContextBuilder()
        self.blocks = nn.ModuleList([
            SemanticReliabilitySSMBlock(dim, d_state=d_state, d_conv=d_conv, expand=expand, dropout=dropout)
            for _ in range(int(token_depth))
        ])
        self.memory = EvidenceMemoryInteraction(dim, depth=memory_depth, d_state=d_state, d_conv=d_conv, expand=expand, dropout=dropout)
        self.out_norm = nn.LayerNorm(dim)
        self.rel_proj = nn.Sequential(nn.Linear(1, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))

    def forward(self, evidence_tokens: torch.Tensor, type_ids: torch.Tensor, semantic_queries: torch.Tensor, sample_reliability: torch.Tensor) -> Dict[str, torch.Tensor]:
        type_context = self.context_builder(semantic_queries)
        rel_context = self.rel_proj(sample_reliability.to(evidence_tokens.dtype))
        x = evidence_tokens
        for blk in self.blocks:
            x = blk(x, type_ids, type_context, rel_context)
        x = self.memory(x, type_ids, type_context)
        x = self.out_norm(x)
        return {
            "state_tokens": x,
            "pooled_state_pre_decoder": x.mean(dim=1),
            "type_context": type_context,
        }
