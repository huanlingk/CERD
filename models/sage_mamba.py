from __future__ import annotations

from typing import Dict, List
import torch
import torch.nn as nn

from .modules.semantic_attribute_evidence_constructor import SemanticAttributeEvidenceConstructor
from .modules.attribute_guided_evidence_encoder import AttributeGuidedEvidenceMambaEncoder
from .modules.reliability_evidence_budget_decoder import ReliabilityAwareEvidenceBudgetDecoder
from .modules.sage_modules import class_balanced_ce, hard_losses


def _parse_hard_pairs(raw, num_classes: int) -> Dict[int, List[int]]:
    if raw is None:
        return {}
    out = {}
    if isinstance(raw, dict):
        for k, v in raw.items():
            cls = int(k)
            if 0 <= cls < num_classes:
                out[cls] = [int(x) for x in v if 0 <= int(x) < num_classes]
    return out


class SAGEMambaNet(nn.Module):
    """CERD student with typed evidence construction and class-specific weighting."""

    def __init__(self, cfg, dataset_info):
        super().__init__()
        self.cfg = cfg
        self.dataset_info = dataset_info
        self.num_classes = int(dataset_info["num_classes"])
        pca_channels = int(dataset_info.get("pca_num", 30))
        raw_hsi_channels = int(dataset_info.get("hsi_channel_num", dataset_info.get("hsi_channels", 244)))
        aux_channels = int(dataset_info.get("slar_channel_num", dataset_info.get("sar_channels", 4)))
        mcfg = cfg.get("model", {})
        sage_cfg = cfg.get("sage", {})
        evidence_cfg = cfg.get("evidence", {})
        dim = int(mcfg.get("dim", 192))
        self.dim = dim
        self.hard_classes = [int(x) for x in mcfg.get("hard_classes", []) if int(x) < self.num_classes]
        self.major_classes = [int(x) for x in mcfg.get("major_classes", []) if int(x) < self.num_classes]
        self.hard_pairs = _parse_hard_pairs(mcfg.get("hard_pairs", None), self.num_classes)
        budget_prior = evidence_cfg.get("budget_prior")

        self.saec = SemanticAttributeEvidenceConstructor(
            raw_hsi_channels=raw_hsi_channels,
            pca_channels=pca_channels,
            aux_channels=aux_channels,
            dim=dim,
            num_classes=self.num_classes,
            spec_tokens=int(sage_cfg.get("spec_tokens", 32)),
            token_grid=int(sage_cfg.get("token_grid", 5)),
            dropout=float(mcfg.get("dropout", 0.15)),
            evidence_dropout=float(sage_cfg.get("evidence_dropout", 0.10)),
            init_temperature=float(sage_cfg.get("temperature", 10.0)),
        )
        self.agem = AttributeGuidedEvidenceMambaEncoder(
            dim=dim,
            token_depth=int(sage_cfg.get("token_depth", 3)),
            memory_depth=int(sage_cfg.get("memory_depth", 2)),
            d_state=int(mcfg.get("d_state", 24)),
            d_conv=int(mcfg.get("d_conv", 4)),
            expand=int(mcfg.get("expand", 2)),
            dropout=float(mcfg.get("dropout", 0.15)),
        )
        self.rebd = ReliabilityAwareEvidenceBudgetDecoder(
            dim=dim,
            num_classes=self.num_classes,
            hard_pairs=self.hard_pairs,
            budget_prior=budget_prior,
            temperature=float(mcfg.get("corr_temperature", 0.70)),
            dropout=float(mcfg.get("dropout", 0.15)),
            residual_scale=float(sage_cfg.get("budget_residual_scale", 0.35)),
        )
        self.label_smoothing = float(mcfg.get("label_smoothing", 0.04))
        self.evidence_smoothing = float(mcfg.get("evidence_smoothing", 0.02))
        self.hard_margin = float(mcfg.get("hard_margin", 0.14))
        self.protect_margin = float(mcfg.get("protect_margin", 0.55))
        self.runtime_context = {"epoch": 1, "total_epochs": 1}

    @property
    def attribute_projector(self):
        return self.saec.attribute_projector

    @property
    def budget_generator(self):
        return self.rebd.budget_generator

    def unpack(self) -> Dict[str, torch.Tensor]:
        q = self.attribute_projector.unpack()
        budgets = self.budget_generator.budgets()
        return {
            **q,
            "budgets": budgets,
            "class_budget_logits": self.budget_generator.budget_logits(),
        }

    def logits(self, x: torch.Tensor, q_type: str = "cls") -> torch.Tensor:
        return self.attribute_projector.logits(x, q_type=q_type)

    def reg_losses(self) -> Dict[str, torch.Tensor]:
        return {**self.attribute_projector.reg_losses(), **self.budget_generator.reg_losses()}

    def set_runtime_context(self, epoch=1, total_epochs=1, **kwargs):
        self.runtime_context = {"epoch": int(epoch), "total_epochs": int(total_epochs), **kwargs}

    def encode(self, hsi_raw: torch.Tensor, hsi_pca: torch.Tensor, aux: torch.Tensor) -> Dict[str, torch.Tensor]:
        saec_out = self.saec(hsi_raw, hsi_pca, aux)
        evidence_queries = {
            "attr_queries": saec_out["attr_queries"],
            "q_cls": saec_out["q_cls"],
            "q_spec": saec_out["q_spec"],
            "q_spa": saec_out["q_spa"],
            "q_aux": saec_out["q_aux"],
        }

        agem_out = self.agem(
            evidence_tokens=saec_out["evidence_tokens"],
            type_ids=saec_out["type_ids"],
            semantic_queries=saec_out["attr_queries"],
            sample_reliability=saec_out["sample_reliability"],
        )

        rebd_out = self.rebd(
            state_tokens=agem_out["state_tokens"],
            type_ids=saec_out["type_ids"],
            semantic_queries=evidence_queries,
            sample_reliability=saec_out["sample_reliability"],
        )

        out = {**saec_out, **agem_out, **rebd_out, **self.unpack()}
        out["sample_reliability"] = saec_out["sample_reliability"]
        out["concept_reliability_mean"] = saec_out["sample_reliability"].mean()
        out["concept_agreement"] = torch.ones(
            hsi_raw.size(0), 1, device=hsi_raw.device, dtype=hsi_raw.dtype
        ) * saec_out["sample_reliability"].mean().detach().clamp(0, 1)
        return out

    def forward(self, hsi_raw: torch.Tensor, aux: torch.Tensor, hsi_pca: torch.Tensor, labels=None, stage='eval', phase='stage2') -> Dict[str, torch.Tensor]:
        out = self.encode(hsi_raw, hsi_pca, aux)
        if labels is not None and stage == 'train':
            out["loss_cls"] = class_balanced_ce(out["logits"], labels, smoothing=self.label_smoothing)
            out["loss_base"] = class_balanced_ce(out["base_logits"], labels, smoothing=self.label_smoothing)
            out["loss_evidence"] = class_balanced_ce(out["evidence_logits"], labels, smoothing=self.evidence_smoothing)
            out["loss_spec"] = class_balanced_ce(out["spec_logits"], labels, smoothing=0.0)
            out["loss_spa"] = class_balanced_ce(out["spa_logits"], labels, smoothing=0.0)
            out["loss_aux"] = class_balanced_ce(out["aux_logits"], labels, smoothing=0.0)

            reg = self.reg_losses()
            out.update(reg)
            budgets = out.get("sample_budgets", None)
            if budgets is not None:
                true_budget = budgets[torch.arange(labels.numel(), device=labels.device), labels]
                out["loss_budget_entropy"] = -(true_budget * (true_budget + 1e-6).log()).sum(dim=-1).mean()
            else:
                out["loss_budget_entropy"] = out["logits"].sum() * 0.0

            hard = hard_losses(
                out["logits"], out["evidence_logits"], labels,
                self.hard_classes, self.major_classes,
                margin=self.hard_margin,
                protect_margin=self.protect_margin,
            )
            out.update(hard)
        return out
