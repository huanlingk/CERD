from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from .sage_modules import _safe_logit


class ClasswiseEvidenceRetriever(nn.Module):
    """Retrieve class-wise spectral, spatial, and auxiliary evidence from typed evidence states."""

    def __init__(self, dim: int, num_classes: int, temperature: float = 0.70, dropout: float = 0.15):
        super().__init__()
        self.dim = int(dim)
        self.num_classes = int(num_classes)
        self.temperature = float(temperature)
        self.type_score = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, 1))
            for _ in range(3)
        ])
        self.query_adapter = nn.ModuleList([
            nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, dim))
            for _ in range(3)
        ])
        self.logit_scale = nn.Parameter(torch.tensor(math.log(8.0)))

    def _typed_evidence(self, tokens: torch.Tensor, type_ids: torch.Tensor, q: torch.Tensor, type_id: int, head_id: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q = F.normalize(q + self.query_adapter[head_id](q), dim=-1)
        t = F.normalize(tokens, dim=-1)
        logits = torch.einsum("bnd,cd->bcn", t, q) / self.temperature
        mask = (type_ids == int(type_id)).to(tokens.device)
        logits = logits.masked_fill(~mask.view(1, 1, -1), -1.0e4)
        attn = F.softmax(logits, dim=-1)
        ev = torch.einsum("bcn,bnd->bcd", attn, tokens)
        head_score = self.type_score[head_id](ev).squeeze(-1)
        align_score = torch.einsum("bcd,cd->bc", F.normalize(ev.float(), dim=-1), F.normalize(q.float(), dim=-1))
        score = head_score + self.logit_scale.exp().clamp(1.0, 30.0).to(head_score.dtype) * align_score.to(head_score.dtype)
        return ev, score, attn

    def forward(self, tokens: torch.Tensor, type_ids: torch.Tensor, q_spec: torch.Tensor, q_spa: torch.Tensor, q_aux: torch.Tensor) -> Dict[str, torch.Tensor]:
        spec_ev, spec_score, spec_attn = self._typed_evidence(tokens, type_ids, q_spec, 0, 0)
        spa_ev, spa_score, spa_attn = self._typed_evidence(tokens, type_ids, q_spa, 1, 1)
        aux_ev, aux_score, aux_attn = self._typed_evidence(tokens, type_ids, q_aux, 2, 2)
        return {
            "spec_evidence": spec_ev,
            "spa_evidence": spa_ev,
            "aux_evidence": aux_ev,
            "spec_logits": spec_score,
            "spa_logits": spa_score,
            "aux_logits": aux_score,
            "spec_attn": spec_attn,
            "spa_attn": spa_attn,
            "aux_attn": aux_attn,
        }


class ClasswiseEvidenceBudgetGenerator(nn.Module):
    """Generate class-wise spectral/spatial/auxiliary evidence budgets."""

    def __init__(
        self,
        num_classes: int,
        state_dim: int,
        hard_pairs: Optional[Dict[int, List[int]]] = None,
        budget_prior: Optional[object] = None,
        residual_scale: float = 0.35,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.num_classes = int(num_classes)
        self.state_dim = int(state_dim)
        self.residual_scale = float(residual_scale)
        prior = self._parse_budget_prior(budget_prior)
        self.register_buffer("budget_prior", prior, persistent=True)
        self.class_budget_logits = nn.Parameter(_safe_logit(prior.clone()))
        class_group, num_groups = self._build_groups(hard_pairs or {})
        self.register_buffer("class_group", class_group, persistent=True)
        self.group_budget_logits = nn.Parameter(torch.zeros(num_groups, 3))
        self.sample_budget = nn.Sequential(
            nn.LayerNorm(state_dim + 1), nn.Linear(state_dim + 1, state_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(state_dim, 3)
        )

    def _parse_budget_prior(self, raw: Optional[object]) -> torch.Tensor:
        prior = torch.full((self.num_classes, 3), 0.50, dtype=torch.float32)
        if raw is None:
            return prior
        if isinstance(raw, dict):
            for k, v in raw.items():
                c = int(k)
                if 0 <= c < self.num_classes and isinstance(v, (list, tuple)) and len(v) >= 3:
                    prior[c] = torch.tensor([float(v[0]), float(v[1]), float(v[2])], dtype=torch.float32)
        elif isinstance(raw, (list, tuple)):
            arr = torch.as_tensor(raw, dtype=torch.float32)
            if arr.shape == prior.shape:
                prior = arr
        return prior.clamp(0.05, 0.95)

    def _build_groups(self, hard_pairs: Dict[int, List[int]]) -> Tuple[torch.Tensor, int]:
        parent = list(range(self.num_classes))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[rb] = ra

        for c, ns in hard_pairs.items():
            c = int(c)
            if 0 <= c < self.num_classes:
                for n in ns:
                    n = int(n)
                    if 0 <= n < self.num_classes:
                        union(c, n)
        roots = [find(i) for i in range(self.num_classes)]
        mapping = {r: i for i, r in enumerate(sorted(set(roots)))}
        group = torch.tensor([mapping[r] for r in roots], dtype=torch.long)
        return group, len(mapping)

    def budget_logits(self) -> torch.Tensor:
        group = self.group_budget_logits.index_select(0, self.class_group.to(self.group_budget_logits.device))
        return self.class_budget_logits + group

    def budgets(self) -> torch.Tensor:
        return torch.sigmoid(self.budget_logits()).clamp(0.02, 0.98)

    def forward(self, pooled_state: torch.Tensor, sample_reliability: torch.Tensor) -> Dict[str, torch.Tensor]:
        rel = sample_reliability.to(pooled_state.dtype).clamp(0.0, 1.0)
        base_budget_logits = self.budget_logits().to(pooled_state.device, pooled_state.dtype)
        residual = self.sample_budget(torch.cat([pooled_state, rel], dim=-1)).to(pooled_state.dtype)
        budgets = torch.sigmoid(base_budget_logits.view(1, self.num_classes, 3) + self.residual_scale * residual.view(-1, 1, 3)).clamp(0.02, 0.98)
        return {
            "sample_budgets": budgets,
            "sample_budget_residual": residual,
            "class_budget_logits": base_budget_logits,
            "budgets": self.budgets().to(pooled_state.device, pooled_state.dtype),
        }

    def reg_losses(self) -> Dict[str, torch.Tensor]:
        budgets = self.budgets()
        prior = self.budget_prior.to(budgets.device, budgets.dtype)
        budget_prior = (budgets - prior).pow(2).mean()
        budget_div = -budgets.std(dim=0).mean()
        return {
            "loss_budget_prior": budget_prior,
            "loss_budget_diversity": budget_div,
            "budget_mean_spec": budgets[:, 0].mean(),
            "budget_mean_spa": budgets[:, 1].mean(),
            "budget_mean_aux": budgets[:, 2].mean(),
            "budget_std_spec": budgets[:, 0].std(unbiased=False),
            "budget_std_spa": budgets[:, 1].std(unbiased=False),
            "budget_std_aux": budgets[:, 2].std(unbiased=False),
        }


class ReliabilityGatedDecisionFusion(nn.Module):
    """Fuse state, semantic, and budgeted evidence logits with reliability-gated auxiliary evidence."""

    def __init__(self, dim: int, num_classes: int, dropout: float = 0.15):
        super().__init__()
        self.global_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim, num_classes))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(8.0)))
        self.evidence_scale = nn.Parameter(torch.tensor(0.65))
        self.semantic_scale = nn.Parameter(torch.tensor(0.18))

    def forward(
        self,
        pooled: torch.Tensor,
        q_cls: torch.Tensor,
        spec_score: torch.Tensor,
        spa_score: torch.Tensor,
        aux_score: torch.Tensor,
        sample_budgets: torch.Tensor,
        sample_reliability: torch.Tensor,
    ) -> Dict[str, torch.Tensor]:
        state_logits = self.global_head(pooled)
        sem_logits = self.logit_scale.exp().clamp(1.0, 30.0).to(pooled.dtype) * (
            F.normalize(pooled.float(), dim=-1) @ F.normalize(q_cls.float(), dim=-1).t()
        ).to(pooled.dtype)
        rel = sample_reliability.to(pooled.dtype).clamp(0.0, 1.0)
        w_spec = sample_budgets[:, :, 0]
        w_spa = sample_budgets[:, :, 1]
        w_aux = sample_budgets[:, :, 2] * rel
        evidence_logits = w_spec * spec_score + w_spa * spa_score + w_aux * aux_score
        logits = state_logits + self.evidence_scale.tanh() * evidence_logits + self.semantic_scale.tanh() * sem_logits
        return {
            "logits": logits,
            "base_logits": state_logits,
            "state_logits": state_logits,
            "evidence_logits": evidence_logits,
            "semantic_logits": sem_logits,
            "spec_contribution": (w_spec * spec_score).mean(),
            "spa_contribution": (w_spa * spa_score).mean(),
            "aux_contribution": (w_aux * aux_score).mean(),
            "aux_bound": w_aux,
            "sample_reliability_mean": rel.mean(),
        }


class ReliabilityAwareEvidenceBudgetDecoder(nn.Module):
    """Score and weight the three discriminative evidence types for each class."""

    def __init__(
        self,
        dim: int,
        num_classes: int,
        hard_pairs: Optional[Dict[int, List[int]]] = None,
        budget_prior: Optional[object] = None,
        temperature: float = 0.70,
        dropout: float = 0.15,
        residual_scale: float = 0.35,
    ):
        super().__init__()
        self.retriever = ClasswiseEvidenceRetriever(dim, num_classes, temperature=temperature, dropout=dropout)
        self.budget_generator = ClasswiseEvidenceBudgetGenerator(
            num_classes=num_classes,
            state_dim=dim,
            hard_pairs=hard_pairs,
            budget_prior=budget_prior,
            residual_scale=residual_scale,
            dropout=dropout,
        )
        self.decision_fusion = ReliabilityGatedDecisionFusion(dim, num_classes, dropout=dropout)

    def forward(self, state_tokens: torch.Tensor, type_ids: torch.Tensor, semantic_queries: Dict[str, torch.Tensor], sample_reliability: torch.Tensor) -> Dict[str, torch.Tensor]:
        q_cls = semantic_queries["q_cls"].to(state_tokens.device, state_tokens.dtype)
        q_spec = semantic_queries["q_spec"].to(state_tokens.device, state_tokens.dtype)
        q_spa = semantic_queries["q_spa"].to(state_tokens.device, state_tokens.dtype)
        q_aux = semantic_queries["q_aux"].to(state_tokens.device, state_tokens.dtype)
        evidence = self.retriever(state_tokens, type_ids, q_spec, q_spa, q_aux)
        pooled = state_tokens.mean(dim=1)
        budgets = self.budget_generator(pooled, sample_reliability)
        fused = self.decision_fusion(
            pooled=pooled,
            q_cls=q_cls,
            spec_score=evidence["spec_logits"],
            spa_score=evidence["spa_logits"],
            aux_score=evidence["aux_logits"],
            sample_budgets=budgets["sample_budgets"],
            sample_reliability=sample_reliability,
        )
        return {
            **evidence,
            **budgets,
            **fused,
            "pooled_state": pooled,
            "corr_peak": torch.stack([
                evidence["spec_attn"].amax(dim=-1).mean(),
                evidence["spa_attn"].amax(dim=-1).mean(),
                evidence["aux_attn"].amax(dim=-1).mean(),
            ]).mean(),
            "budget_mean_spec": budgets["sample_budgets"][:, :, 0].mean(),
            "budget_mean_spa": budgets["sample_budgets"][:, :, 1].mean(),
            "budget_mean_aux": budgets["sample_budgets"][:, :, 2].mean(),
            "budget_std_spec": budgets["sample_budgets"][:, :, 0].mean(dim=0).std(unbiased=False),
            "budget_std_spa": budgets["sample_budgets"][:, :, 1].mean(dim=0).std(unbiased=False),
            "budget_std_aux": budgets["sample_budgets"][:, :, 2].mean(dim=0).std(unbiased=False),
        }
