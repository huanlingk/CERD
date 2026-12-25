from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Dict, Any

import torch
import torch.nn.functional as F


@dataclass
class TaskTeacherBatch:
    spec_logits: Optional[torch.Tensor] = None
    spat_logits: Optional[torch.Tensor] = None
    hard_pairs: Optional[Dict[int, list[int]]] = None


@dataclass
class VisualWeaknessBatch:
    weak_mask: Optional[torch.Tensor] = None
    weak_score: Optional[torch.Tensor] = None


class TaskAdaptiveTeacherBank:
    """Spectral and spatial teacher logits indexed by training sample ID."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = None if path in {None, "", "none", "None"} else str(path)
        self.data: Optional[Dict[str, Any]] = None
        if self.path is not None:
            p = Path(self.path)
            if not p.is_file():
                raise FileNotFoundError(f"task teacher bank not found: {self.path}")
            data = torch.load(str(p), map_location="cpu")
            if not isinstance(data, dict):
                raise ValueError(f"task teacher bank must be a dict: {self.path}")
            if "spec_logits" not in data:
                for k in ("h_logits", "teacher_spec_logits", "spectral_logits"):
                    if k in data:
                        data["spec_logits"] = data[k]
                        break
            if "spat_logits" not in data:
                for k in ("v_logits", "teacher_spat_logits", "spatial_logits"):
                    if k in data:
                        data["spat_logits"] = data[k]
                        break
            if data.get("spec_logits", None) is None and data.get("spat_logits", None) is None:
                raise ValueError("task teacher bank must contain spec_logits and/or spat_logits")
            self.data = data

    def exists(self) -> bool:
        return self.data is not None

    def _num_items(self) -> int:
        assert self.data is not None
        for k in ("spec_logits", "spat_logits"):
            v = self.data.get(k, None)
            if v is not None:
                return int(v.shape[0])
        raise ValueError("empty task teacher bank")

    def num_items(self) -> int:
        return self._num_items() if self.exists() else 0

    def hard_pairs(self) -> Dict[int, list[int]]:
        if self.data is None:
            return {}
        hp = self.data.get("hard_pairs", {}) or {}
        return {int(k): [int(x) for x in v] for k, v in hp.items()}

    def get(self, sample_ids: torch.Tensor, device: torch.device) -> TaskTeacherBatch:
        if not self.exists():
            return TaskTeacherBatch()
        ids = sample_ids.detach().cpu().long().view(-1)
        n = self._num_items()
        if ids.numel() and (int(ids.max()) >= n or int(ids.min()) < 0):
            raise IndexError(f"sample_id out of task teacher bank range: min={int(ids.min())}, max={int(ids.max())}, bank_N={n}")

        def _take(key: str) -> Optional[torch.Tensor]:
            x = self.data.get(key, None) if self.data is not None else None
            if x is None:
                return None
            y = x[ids].to(device=device, dtype=torch.float32)
            return y

        return TaskTeacherBatch(
            spec_logits=_take("spec_logits"),
            spat_logits=_take("spat_logits"),
            hard_pairs=self.hard_pairs(),
        )


class VisualWeaknessBank:
    """Student uncertainty estimates indexed by training sample ID."""

    def __init__(self, path: str | Path | None) -> None:
        self.path = None if path in {None, "", "none", "None"} else str(path)
        self.data: Optional[Dict[str, Any]] = None
        if self.path is not None:
            p = Path(self.path)
            if not p.is_file():
                raise FileNotFoundError(f"visual weakness bank not found: {self.path}")
            data = torch.load(str(p), map_location="cpu")
            if not isinstance(data, dict):
                raise ValueError(f"visual weakness bank must be a dict: {self.path}")
            if "weak_score" not in data:
                raise ValueError("visual weakness bank must contain weak_score")
            self.data = data

    def exists(self) -> bool:
        return self.data is not None

    def num_items(self) -> int:
        if self.data is None:
            return 0
        for k in ("weak_score", "visual_logits", "labels"):
            v = self.data.get(k, None)
            if v is not None:
                return int(v.shape[0])
        return 0

    def get(self, sample_ids: torch.Tensor, device: torch.device) -> VisualWeaknessBatch:
        if self.data is None:
            return VisualWeaknessBatch()
        ids = sample_ids.detach().cpu().long().view(-1)
        n = self.num_items()
        if ids.numel() and (int(ids.max()) >= n or int(ids.min()) < 0):
            raise IndexError(f"sample_id out of visual weakness bank range: min={int(ids.min())}, max={int(ids.max())}, bank_N={n}")

        def _take(key: str, dtype: torch.dtype = torch.float32) -> Optional[torch.Tensor]:
            x = self.data.get(key, None)
            if x is None:
                return None
            return x[ids].to(device=device, dtype=dtype)

        wm = _take("weak_mask", torch.bool)
        if wm is None and self.data.get("weak_score", None) is not None:
            wm = (_take("weak_score") > 0).bool()
        return VisualWeaknessBatch(
            weak_mask=wm,
            weak_score=_take("weak_score"),
        )


def _prob_from_logits(logits: Optional[torch.Tensor], temperature: float) -> Optional[torch.Tensor]:
    if logits is None:
        return None
    return F.softmax(logits.float() / max(float(temperature), 1e-6), dim=-1)


def _top2_margin(prob: torch.Tensor) -> torch.Tensor:
    if prob.size(1) <= 1:
        return torch.zeros(prob.size(0), device=prob.device, dtype=prob.dtype)
    top2 = torch.topk(prob, k=2, dim=-1).values
    return top2[:, 0] - top2[:, 1]


def _entropy_reliability(prob: torch.Tensor) -> torch.Tensor:
    c = prob.size(1)
    ent = -(prob * (prob + 1e-8).log()).sum(dim=-1) / max(float(torch.log(torch.tensor(float(c), device=prob.device))), 1e-6)
    return (1.0 - ent).clamp(0.0, 1.0)


def reliability_gated_teacher_probs(
    spec_logits: Optional[torch.Tensor],
    spat_logits: Optional[torch.Tensor],
    labels: torch.Tensor,
    teacher_temperature: float = 1.0,
    label_power: float = 1.0,
    margin_power: float = 0.5,
    entropy_power: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
    probs = []
    weights = []
    stats: Dict[str, torch.Tensor] = {}
    for name, logits in (("spec", spec_logits), ("spat", spat_logits)):
        p = _prob_from_logits(logits, teacher_temperature)
        if p is None:
            continue
        py = p.gather(1, labels[:, None]).squeeze(1).clamp(0.0, 1.0)
        mg = _top2_margin(p).clamp(min=0.0)
        er = _entropy_reliability(p)
        w = (py + 1e-6).pow(float(label_power)) * (mg + 1e-6).pow(float(margin_power)) * (er + 1e-6).pow(float(entropy_power))
        probs.append(p)
        weights.append(w)
        stats[f"{name}_target_prob"] = py.detach()
        stats[f"{name}_margin"] = mg.detach()
        stats[f"{name}_entropy_rel"] = er.detach()

    if not probs:
        raise ValueError("no teacher logits supplied for task-adaptive evidence distillation")
    if len(probs) == 1:
        fused = probs[0]
        reliability = weights[0]
    else:
        w0, w1 = weights[0], weights[1]
        denom = (w0 + w1).clamp_min(1e-8)
        fused = (w0[:, None] * probs[0] + w1[:, None] * probs[1]) / denom[:, None]
        reliability = 0.5 * (w0 + w1)
        agree = (probs[0].argmax(dim=-1) == probs[1].argmax(dim=-1)).float()
        stats["teacher_agree"] = agree.detach()
    fused = fused / fused.sum(dim=-1, keepdim=True).clamp_min(1e-8)
    stats["dual_target_prob"] = fused.gather(1, labels[:, None]).squeeze(1).detach()
    stats["dual_margin"] = _top2_margin(fused).detach()
    stats["dual_entropy_rel"] = _entropy_reliability(fused).detach()
    return fused.detach(), reliability.detach(), stats


def _hard_pair_negative(labels: torch.Tensor, hard_pairs: Optional[Dict[int, list[int]]], logits: torch.Tensor, fallback_prob: torch.Tensor) -> torch.Tensor:
    if not hard_pairs:
        neg_prob = fallback_prob.clone()
        neg_prob.scatter_(1, labels[:, None], -1.0)
        return neg_prob.argmax(dim=1)
    out = []
    c = logits.size(1)
    for i, y in enumerate(labels.detach().cpu().tolist()):
        pairs = [int(x) for x in hard_pairs.get(int(y), []) if int(x) != int(y) and 0 <= int(x) < c]
        if not pairs:
            row = fallback_prob[i].clone()
            row[int(y)] = -1.0
            out.append(int(row.argmax().item()))
        else:
            pair_t = torch.tensor(pairs, dtype=torch.long, device=logits.device)
            j = logits[i, pair_t].argmax().item()
            out.append(int(pair_t[j].item()))
    return torch.tensor(out, dtype=torch.long, device=logits.device)


def task_adaptive_evidence_distill_losses(
    student_logits: torch.Tensor,
    evidence_logits: torch.Tensor,
    pooled_feat: torch.Tensor,
    teacher_batch: TaskTeacherBatch,
    labels: torch.Tensor,
    temperature: float = 2.0,
    teacher_temperature: float = 1.0,
    teacher_min_target_prob: float = 0.45,
    teacher_min_reliability: float = 1e-4,
    student_conf_threshold: float = 0.88,
    student_margin_threshold: float = 0.80,
    target_keep_ratio: float = 0.35,
    min_keep_ratio: float = 0.05,
    hard_margin: float = 0.25,
    label_power: float = 1.0,
    margin_power: float = 0.5,
    entropy_power: float = 0.5,
    weakness_batch: Optional[VisualWeaknessBatch] = None,
    weakness_boost: float = 1.0,
) -> Dict[str, torch.Tensor]:
    zero = student_logits.sum() * 0.0
    if teacher_batch.spec_logits is None and teacher_batch.spat_logits is None:
        return {"kd": zero, "evidence_kd": zero, "margin": zero, "rel": zero, "keep": zero, "teacher_conf": zero, "teacher_agree": zero, "weak_keep": zero}

    teacher_prob, reliability, stats = reliability_gated_teacher_probs(
        teacher_batch.spec_logits, teacher_batch.spat_logits, labels,
        teacher_temperature=teacher_temperature,
        label_power=label_power,
        margin_power=margin_power,
        entropy_power=entropy_power,
    )
    target_prob = teacher_prob.gather(1, labels[:, None]).squeeze(1)
    s_prob = F.softmax(student_logits.float(), dim=-1)
    s_target_prob = s_prob.gather(1, labels[:, None]).squeeze(1)
    masked = student_logits.float().clone()
    masked.scatter_(1, labels[:, None], -1e4)
    s_max_neg = masked.max(dim=1).values
    s_pos = student_logits.float().gather(1, labels[:, None]).squeeze(1)
    s_margin = s_pos - s_max_neg

    n = labels.numel()
    teacher_ok = (target_prob >= float(teacher_min_target_prob)) & (reliability >= float(teacher_min_reliability))
    student_uncertain = (s_target_prob < float(student_conf_threshold)) | (s_margin < float(student_margin_threshold))
    weak_mask = torch.ones(n, dtype=torch.bool, device=student_logits.device)
    weak_score = torch.zeros(n, dtype=student_logits.dtype, device=student_logits.device)
    if weakness_batch is not None and weakness_batch.weak_mask is not None:
        weak_mask = weakness_batch.weak_mask.bool().to(student_logits.device)
        weak_score = weakness_batch.weak_score.float().to(student_logits.device) if weakness_batch.weak_score is not None else weak_mask.float()
    candidate = teacher_ok & (student_uncertain | weak_mask)

    k_target = max(1, int(torch.ceil(torch.tensor(float(n) * float(target_keep_ratio))).item()))
    k_min = max(0, int(torch.ceil(torch.tensor(float(n) * float(min_keep_ratio))).item()))
    difficulty = (1.0 - s_target_prob).detach()
    difficulty = difficulty + (F.relu(float(student_margin_threshold) - s_margin) / max(float(student_margin_threshold), 1e-6)).detach()
    difficulty = difficulty + target_prob.detach()
    difficulty = difficulty + float(weakness_boost) * weak_score.detach()
    difficulty = difficulty + (~teacher_ok).float() * (-1000.0)

    keep = torch.zeros(n, dtype=torch.bool, device=student_logits.device)
    cand_idx = torch.where(candidate)[0]
    if cand_idx.numel() > 0:
        kk = min(k_target, cand_idx.numel())
        sel = cand_idx[torch.topk(difficulty[cand_idx], k=kk).indices]
        keep[sel] = True
    if int(keep.sum().item()) < k_min:
        # Minimum only comes from visual-weak + teacher-ok samples when a weakness bank is provided.
        ok = teacher_ok & (weak_mask if weakness_batch is not None and weakness_batch.weak_mask is not None else torch.ones_like(teacher_ok))
        ok_idx = torch.where(ok)[0]
        if ok_idx.numel() > 0 and k_min > 0:
            kk = min(k_min, ok_idx.numel())
            sel = ok_idx[torch.topk(difficulty[ok_idx], k=kk).indices]
            keep[sel] = True

    if int(keep.sum().item()) == 0:
        return {
            "kd": zero, "evidence_kd": zero, "margin": zero, "rel": zero,
            "keep": zero, "teacher_conf": target_prob.mean().detach(),
            "teacher_agree": stats.get("teacher_agree", target_prob.new_zeros(target_prob.shape)).mean().detach(),
            "weak_keep": zero,
        }

    t = float(max(temperature, 1e-6))
    kd = F.kl_div(F.log_softmax(student_logits.float()[keep] / t, dim=-1), teacher_prob[keep], reduction="batchmean") * (t * t)
    evidence_kd = F.kl_div(F.log_softmax(evidence_logits.float()[keep] / t, dim=-1), teacher_prob[keep], reduction="batchmean") * (t * t)

    neg_cls = _hard_pair_negative(labels, teacher_batch.hard_pairs, student_logits.float(), teacher_prob)
    neg_score = student_logits.float()[keep].gather(1, neg_cls[keep, None]).squeeze(1)
    pos_score = student_logits.float()[keep].gather(1, labels[keep, None]).squeeze(1)
    margin_loss = F.relu(float(hard_margin) + neg_score - pos_score).mean()

    rel_loss = zero
    if int(keep.sum().item()) > 1:
        sf = F.normalize(pooled_feat.float()[keep], dim=-1)
        sr = sf @ sf.t()
        tp = F.normalize(teacher_prob.float()[keep], dim=-1)
        tr = tp @ tp.t()
        mask = ~torch.eye(sr.size(0), dtype=torch.bool, device=sr.device)
        if mask.any():
            rel_loss = F.mse_loss(sr[mask], tr[mask])

    return {
        "kd": kd,
        "evidence_kd": evidence_kd,
        "margin": margin_loss,
        "rel": rel_loss,
        "keep": keep.float().mean().detach(),
        "teacher_conf": target_prob.mean().detach(),
        "teacher_agree": stats.get("teacher_agree", target_prob.new_zeros(target_prob.shape)).mean().detach(),
        "weak_keep": (keep & weak_mask).float().mean().detach(),
    }
