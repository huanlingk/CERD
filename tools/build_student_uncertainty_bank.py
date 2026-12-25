from __future__ import annotations

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path
from typing import Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch
import torch.nn.functional as F
import yaml
import numpy as np
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, Subset
from tqdm.auto import tqdm

from datasets import build_loaders
from models import SAGEMambaNet
from utils.config import load_config
from utils.seed import set_seed


def _parse_hard_pairs(raw, num_classes: int) -> dict[int, list[int]]:
    out: dict[int, list[int]] = {}
    if raw is None:
        return out
    for k, v in raw.items():
        cls = int(k)
        if 0 <= cls < num_classes:
            out[cls] = [int(x) for x in v if 0 <= int(x) < num_classes and int(x) != cls]
    return out


def _collect_labels(base_dataset, batch_size: int, num_workers: int) -> torch.Tensor:
    ds = copy.copy(base_dataset)
    ds.category = "test"
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True, drop_last=False)
    labels = torch.zeros(len(ds), dtype=torch.long)
    for batch in loader:
        gt = batch[3].long()
        sample_id = batch[6].long()
        labels[sample_id] = gt
    return labels


def _make_loader(base_dataset, indices, batch_size: int, shuffle: bool, category: str, num_workers: int) -> DataLoader:
    ds = copy.copy(base_dataset)
    ds.category = category
    subset = Subset(ds, list(map(int, indices)))
    return DataLoader(subset, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers, pin_memory=True, drop_last=shuffle)


def _visual_loss(out: Dict[str, torch.Tensor], labels: torch.Tensor, cfg: Dict, train_cfg: Dict) -> torch.Tensor:
    lw = train_cfg.get("loss_weights", {})
    logits = out["logits"]
    ce = F.cross_entropy(
        logits.float(), labels,
        label_smoothing=float(train_cfg.get("label_smoothing", cfg.get("model", {}).get("label_smoothing", 0.04)))
    )
    typed = (out["loss_spec"] + out["loss_spa"] + out["loss_aux"]) / 3.0
    loss = (
        float(lw.get("cls", 1.0)) * ce +
        float(lw.get("base", 0.04)) * out["loss_base"] +
        float(lw.get("evidence", 0.18)) * out["loss_evidence"] +
        float(lw.get("typed_logits", 0.035)) * typed +
        float(lw.get("hard_margin", 0.04)) * out.get("loss_hard_margin", logits.sum() * 0.0) +
        float(lw.get("major_protect", 0.18)) * out.get("loss_major_protect", logits.sum() * 0.0) +
        float(lw.get("budget_prior", 0.02)) * out.get("loss_budget_prior", logits.sum() * 0.0) +
        float(lw.get("budget_diversity", 0.03)) * out.get("loss_budget_diversity", logits.sum() * 0.0) +
        float(lw.get("budget_entropy", 0.005)) * out.get("loss_budget_entropy", logits.sum() * 0.0) +
        float(lw.get("type_orth", 0.01)) * out.get("loss_type_orthogonal", logits.sum() * 0.0)
    )
    return loss


@torch.no_grad()
def _predict(model: torch.nn.Module, loader: DataLoader, device: torch.device, num_items: int, num_classes: int) -> torch.Tensor:
    model.eval()
    logits_all = torch.zeros(num_items, num_classes, dtype=torch.float32)
    for batch in tqdm(loader, desc="OOF predict", dynamic_ncols=True, leave=False):
        hsi_raw, aux, hsi_pca, gt = batch[:4]
        sample_id = batch[6].long()
        hsi_raw = hsi_raw.to(device, non_blocking=True)
        hsi_pca = hsi_pca.to(device, non_blocking=True)
        aux = aux.to(device, non_blocking=True)
        out = model(hsi_raw, aux, hsi_pca, stage="eval", phase="stage2")
        logits_all[sample_id] = out["logits"].detach().cpu().float()
    return logits_all


@torch.no_grad()
def _eval_score(model: torch.nn.Module, loader: DataLoader, device: torch.device, num_classes: int) -> Dict[str, float]:
    model.eval()
    total = 0
    correct = 0
    preds: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    for batch in loader:
        hsi_raw, aux, hsi_pca, gt = batch[:4]
        hsi_raw = hsi_raw.to(device, non_blocking=True)
        hsi_pca = hsi_pca.to(device, non_blocking=True)
        aux = aux.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        out = model(hsi_raw, aux, hsi_pca, stage="eval", phase="stage2")
        pred = out["logits"].argmax(dim=1)
        correct += int((pred == gt).sum().item())
        total += int(gt.numel())
        preds.append(pred.cpu())
        labels.append(gt.cpu())
    p = torch.cat(preds) if preds else torch.empty(0, dtype=torch.long)
    y = torch.cat(labels) if labels else torch.empty(0, dtype=torch.long)
    oa = float(correct / max(total, 1))
    accs = []
    for c in range(num_classes):
        m = y == c
        if int(m.sum()) > 0:
            accs.append(float((p[m] == c).float().mean().item()))
    aa = float(sum(accs) / max(len(accs), 1))
    # Simple macro F1
    f1s = []
    for c in range(num_classes):
        tp = ((p == c) & (y == c)).sum().item()
        fp = ((p == c) & (y != c)).sum().item()
        fn = ((p != c) & (y == c)).sum().item()
        denom = 2 * tp + fp + fn
        if denom > 0:
            f1s.append(float(2 * tp / denom))
    mf1 = float(sum(f1s) / max(len(f1s), 1))
    return {"oa": oa, "aa": aa, "macro_f1": mf1, "score": 1.5 * oa + 0.75 * aa + 0.25 * mf1}


def _make_spatial_groups(base_dataset, block_size: int) -> torch.Tensor:
    if not hasattr(base_dataset, "pos"):
        raise AttributeError("base dataset must expose .pos coordinates for spatial OOF splitting")
    pos = torch.as_tensor(base_dataset.pos, dtype=torch.long)
    if pos.ndim != 2 or pos.size(1) < 2:
        raise ValueError(f"invalid dataset.pos shape for spatial grouping: {tuple(pos.shape)}")
    bs = max(1, int(block_size))
    gh = torch.div(pos[:, 0], bs, rounding_mode="floor")
    gw = torch.div(pos[:, 1], bs, rounding_mode="floor")
    # Encode unique spatial blocks as compact integer groups.
    raw = gh * (int(gw.max().item()) + 1) + gw
    _, inv = torch.unique(raw, sorted=True, return_inverse=True)
    return inv.long()


def _spatial_group_splits(labels: torch.Tensor, groups: torch.Tensor, folds: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    folds = max(2, int(folds))
    uniq = torch.unique(groups)
    if uniq.numel() < folds:
        raise ValueError(f"not enough spatial groups ({uniq.numel()}) for folds={folds}; reduce folds or spatial_block")
    gkf = GroupKFold(n_splits=folds)
    idx = torch.arange(labels.numel()).numpy()
    y = labels.cpu().numpy()
    g = groups.cpu().numpy()
    out = []
    for tr_idx, va_idx in gkf.split(idx, y, groups=g):
        out.append((torch.as_tensor(tr_idx, dtype=torch.long), torch.as_tensor(va_idx, dtype=torch.long)))
    return out


def _class_aware_spatial_group_splits(labels: torch.Tensor, groups: torch.Tensor, folds: int, seed: int = 6) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Spatial group split with class-aware global balancing and non-empty folds."""
    folds = max(2, int(folds))
    uniq = torch.unique(groups, sorted=True)
    if uniq.numel() < folds:
        raise ValueError(f"not enough spatial groups ({int(uniq.numel())}) for folds={folds}; reduce folds or spatial_block")
    num_classes = int(labels.max().item()) + 1
    total_counts = torch.bincount(labels, minlength=num_classes).float()
    target_counts = total_counts / float(folds)
    target_total = float(labels.numel()) / float(folds)

    rng = np.random.RandomState(int(seed))
    infos = []
    for gid in uniq.tolist():
        idx = torch.where(groups == int(gid))[0]
        hist = torch.bincount(labels[idx], minlength=num_classes).float()
        priority = float(idx.numel()) + 0.25 * float(hist.max().item()) + 1e-4 * float(rng.rand())
        infos.append((priority, int(gid), idx, hist))
    infos.sort(key=lambda x: x[0], reverse=True)

    fold_counts = torch.zeros(folds, num_classes, dtype=torch.float32)
    fold_totals = torch.zeros(folds, dtype=torch.float32)
    fold_groups: list[list[int]] = [[] for _ in range(folds)]

    # Assign one spatial block to each fold before balancing.
    seeded = infos[:folds]
    remaining = infos[folds:]
    for f, (_, gid, idx, hist) in enumerate(seeded):
        fold_counts[f] += hist
        fold_totals[f] += float(idx.numel())
        fold_groups[f].append(gid)

    def global_score(counts: torch.Tensor, totals: torch.Tensor) -> float:
        cls_score = (((counts - target_counts.view(1, -1)) ** 2) / (target_counts.view(1, -1) + 1.0)).sum().item()
        size_score = (((totals - target_total) ** 2) / max(target_total, 1.0)).sum().item()
        missing_present = ((counts == 0) & (total_counts.view(1, -1) > 0)).float().sum().item()
        oversize = torch.relu(totals - 1.35 * target_total).sum().item() / max(target_total, 1.0)
        return cls_score + 0.35 * size_score + 0.05 * missing_present + 2.0 * oversize

    for _, gid, idx, hist in remaining:
        best_f, best_score = None, None
        for f in range(folds):
            trial_counts = fold_counts.clone()
            trial_totals = fold_totals.clone()
            trial_counts[f] += hist
            trial_totals[f] += float(idx.numel())
            score = global_score(trial_counts, trial_totals)
            if best_score is None or score < best_score:
                best_score = score
                best_f = f
        fold_counts[best_f] += hist
        fold_totals[best_f] += float(idx.numel())
        fold_groups[best_f].append(gid)

    all_idx = torch.arange(labels.numel())
    out = []
    for f in range(folds):
        va_mask = torch.zeros(labels.numel(), dtype=torch.bool)
        for gid in fold_groups[f]:
            va_mask |= (groups == int(gid))
        va = all_idx[va_mask]
        tr = all_idx[~va_mask]
        if va.numel() == 0 or tr.numel() == 0:
            raise RuntimeError(f"empty split produced for fold {f+1}; try --split_strategy group or a smaller spatial_block")
        out.append((tr.long(), va.long()))
    return out


def _class_count_string(labels: torch.Tensor, indices: torch.Tensor, num_classes: int) -> str:
    counts = torch.bincount(labels[indices], minlength=num_classes).tolist()
    return "[" + ",".join(str(int(x)) for x in counts) + "]"

def main() -> None:
    p = argparse.ArgumentParser(description="Build the class-aware spatial OOF Student Uncertainty Bank.")
    p.add_argument("--dataset", default=None, choices=["Berlin", "Augsburg", "Houston2013"], help="Dataset name; can be inferred from --config.")
    p.add_argument("--config", default=None, help="Default: ./configs/<dataset>.yaml")
    p.add_argument("--dataset_root", "--data_root", dest="dataset_root", default=None, help="Default: ./data/<Dataset>")
    p.add_argument("--output", default=None, help="Default: ./student_uncertainty_bank/<dataset>_classaware_spatial_oof_student_uncertainty.pt")
    p.add_argument("--gpu_id", default="0")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--weight_decay", type=float, default=None)
    p.add_argument("--conf_threshold", type=float, default=None)
    p.add_argument("--margin_threshold", type=float, default=None)
    p.add_argument("--use_hard_pairs", action="store_true")
    p.add_argument("--spatial_block", type=int, default=None, help="Dataset-specific default when omitted.")
    p.add_argument("--split_strategy", choices=["group", "class_aware"], default="class_aware", help="Spatial OOF fold assignment.")
    p.add_argument("--seed", type=int, default=None)
    args = p.parse_args()

    if args.config is None and args.dataset is None:
        p.error("provide --dataset or --config")
    if args.config is None:
        args.config = str(ROOT / "configs" / f"{args.dataset.lower()}.yaml")
    cfg = load_config(args.config)
    dataset = args.dataset or cfg.get("dataset")
    if dataset not in {"Berlin", "Augsburg", "Houston2013"}:
        raise ValueError(f"Unsupported dataset: {dataset}")
    if args.dataset is not None and cfg.get("dataset") not in {None, args.dataset}:
        raise ValueError(f"Config dataset={cfg.get('dataset')} does not match --dataset={args.dataset}")
    args.dataset = dataset
    lower = dataset.lower()
    if args.dataset_root is None:
        args.dataset_root = str(ROOT / "data" / dataset)
    if args.output is None:
        args.output = str(ROOT / "student_uncertainty_bank" / f"{lower}_classaware_spatial_oof_student_uncertainty.pt")
    defaults = {
        "Berlin": {"spatial_block": 32, "conf": 0.90, "margin": 0.45},
        "Augsburg": {"spatial_block": 24, "conf": 0.85, "margin": 0.35},
        "Houston2013": {"spatial_block": 32, "conf": 0.80, "margin": 0.30},
    }[dataset]
    if args.spatial_block is None:
        args.spatial_block = defaults["spatial_block"]
    if args.conf_threshold is None:
        args.conf_threshold = defaults["conf"]
    if args.margin_threshold is None:
        args.margin_threshold = defaults["margin"]
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)

    cfg["gpu_id"] = str(args.gpu_id)
    cfg["dataset_root"] = args.dataset_root
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu_id)
    seed = int(args.seed if args.seed is not None else cfg.get("seed", 6))
    set_seed(seed)
    torch.cuda.set_device(0) if torch.cuda.is_available() else None
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_cfg = cfg["train"]
    bs = int(args.batch_size or train_cfg.get("batch_size", 96))
    lr = float(args.lr if args.lr is not None else train_cfg.get("lr", 1e-4))
    wd = float(args.weight_decay if args.weight_decay is not None else train_cfg.get("weight_decay", 5e-4))

    train_loader, _, _, _, stats = build_loaders(cfg["dataset"], cfg["dataset_root"], bs, int(args.num_workers), bool(cfg.get("use_val", False)))
    base_ds = train_loader.dataset
    n = int(stats["train_num"])
    with open(ROOT / "dataset_info.yaml", "r", encoding="utf-8") as f:
        dataset_info = yaml.safe_load(f)[cfg["dataset"]]
    num_classes = int(dataset_info["num_classes"])

    labels_all = _collect_labels(base_ds, bs, int(args.num_workers))
    logits_all = torch.zeros(n, num_classes, dtype=torch.float32)
    fold_id = torch.full((n,), -1, dtype=torch.long)
    fold_metrics = []

    spatial_groups = _make_spatial_groups(base_ds, int(args.spatial_block))
    if args.split_strategy == "class_aware":
        splits = _class_aware_spatial_group_splits(labels_all, spatial_groups, int(args.folds), seed=seed)
    else:
        splits = _spatial_group_splits(labels_all, spatial_groups, int(args.folds))
    print(f"spatial_oof: strategy={args.split_strategy} groups={int(torch.unique(spatial_groups).numel())} block={int(args.spatial_block)} folds={int(args.folds)}", flush=True)
    for fold, (tr_idx_t, va_idx_t) in enumerate(splits, start=1):
        tr_idx = tr_idx_t.numpy()
        va_idx = va_idx_t.numpy()
        print(
            f"[spatial fold {fold}/{args.folds}] train={len(tr_idx)} heldout={len(va_idx)} "
            f"train_counts={_class_count_string(labels_all, tr_idx_t, num_classes)} "
            f"held_counts={_class_count_string(labels_all, va_idx_t, num_classes)}",
            flush=True,
        )
        set_seed(seed + fold)
        model = SAGEMambaNet(cfg, dataset_info).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
        train_fold_loader = _make_loader(base_ds, tr_idx, bs, True, "train", int(args.num_workers))
        heldout_loader = _make_loader(base_ds, va_idx, bs, False, "test", int(args.num_workers))
        best_score = -1e9
        best_state = None
        best_epoch = -1
        for epoch in range(1, int(args.epochs) + 1):
            warmup_epochs = min(2, max(1, int(args.epochs) // 3))
            if epoch <= warmup_epochs:
                lr_scale = epoch / max(1, warmup_epochs)
            else:
                progress = (epoch - warmup_epochs) / max(1, int(args.epochs) - warmup_epochs)
                lr_scale = 0.05 + 0.5 * 0.95 * (1.0 + math.cos(math.pi * progress))
            for group in optimizer.param_groups:
                group["lr"] = lr * lr_scale
            model.train()
            model.set_runtime_context(epoch=epoch, total_epochs=int(args.epochs))
            loss_sum = 0.0
            total = 0
            correct = 0
            for batch in train_fold_loader:
                hsi_raw, aux, hsi_pca, gt = batch[:4]
                hsi_raw = hsi_raw.to(device, non_blocking=True)
                hsi_pca = hsi_pca.to(device, non_blocking=True)
                aux = aux.to(device, non_blocking=True)
                gt = gt.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                out = model(hsi_raw, aux, hsi_pca, labels=gt, stage="train", phase="stage2")
                loss = _visual_loss(out, gt, cfg, train_cfg)
                if not torch.isfinite(loss):
                    continue
                loss.backward()
                if float(train_cfg.get("grad_clip", 0.5)) > 0:
                    torch.nn.utils.clip_grad_norm_(model.parameters(), float(train_cfg.get("grad_clip", 0.5)))
                optimizer.step()
                pred = out["logits"].detach().argmax(dim=1)
                correct += int((pred == gt).sum().item())
                total += int(gt.numel())
                loss_sum += float(loss.detach().item()) * int(gt.numel())
            metrics = _eval_score(model, heldout_loader, device, num_classes)
            print(
                f"[fold {fold}] epoch={epoch:03d}/{args.epochs:03d} "
                f"train_acc={correct/max(total,1):.4f} loss={loss_sum/max(total,1):.4f} "
                f"held_oa={metrics['oa']:.4f} held_aa={metrics['aa']:.4f} held_f1={metrics['macro_f1']:.4f} score={metrics['score']:.4f}",
                flush=True,
            )
            if metrics["score"] > best_score:
                best_score = metrics["score"]
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        if best_state is not None:
            model.load_state_dict(best_state, strict=True)
        fold_logits = _predict(model, heldout_loader, device, n, num_classes)
        mask = torch.zeros(n, dtype=torch.bool)
        mask[torch.as_tensor(va_idx, dtype=torch.long)] = True
        logits_all[mask] = fold_logits[mask]
        fold_id[mask] = fold - 1
        final_metrics = _eval_score(model, heldout_loader, device, num_classes)
        fold_metrics.append({"fold": fold, "best_epoch": best_epoch, "best_score": best_score, **final_metrics})

    if int((fold_id < 0).sum().item()) != 0:
        raise RuntimeError("some samples did not receive OOF predictions")

    prob = F.softmax(logits_all, dim=-1)
    pred = prob.argmax(dim=1)
    correct = pred == labels_all
    target_prob = prob.gather(1, labels_all[:, None]).squeeze(1)
    top2 = torch.topk(prob, k=2, dim=1).values
    margin = top2[:, 0] - top2[:, 1]
    wrong = ~correct
    low_conf = target_prob < float(args.conf_threshold)
    low_margin = margin < float(args.margin_threshold)

    hard_pair_pred = torch.zeros(n, dtype=torch.bool)
    hp = _parse_hard_pairs(cfg.get("model", {}).get("hard_pairs", {}), num_classes) if args.use_hard_pairs else {}
    if hp:
        for i in range(n):
            y = int(labels_all[i].item())
            if int(pred[i].item()) in hp.get(y, []):
                hard_pair_pred[i] = True

    weak_mask = wrong | low_conf | low_margin | hard_pair_pred
    weak_score = wrong.float() * 3.0
    weak_score = weak_score + (1.0 - target_prob).clamp_min(0.0)
    weak_score = weak_score + (F.relu(float(args.margin_threshold) - margin) / max(float(args.margin_threshold), 1e-6)).clamp_min(0.0)
    weak_score = weak_score + hard_pair_pred.float() * 0.75
    weak_score = weak_score * weak_mask.float()

    train_acc = float(correct.float().mean().item())
    payload = {
        "source": ("class_aware_spatial_oof_visual_baseline_train_weakness_bank" if args.split_strategy == "class_aware" else "spatial_oof_visual_baseline_train_weakness_bank"),
        "dataset": cfg["dataset"],
        "labels": labels_all,
        "visual_logits": logits_all,
        "visual_pred": pred,
        "visual_correct": correct,
        "visual_target_prob": target_prob,
        "visual_margin": margin,
        "fold_id": fold_id,
        "fold_metrics": fold_metrics,
        "weak_mask": weak_mask,
        "weak_score": weak_score,
        "visual_oof_train_acc": train_acc,
        "visual_train_acc": train_acc,
        "weak_ratio": float(weak_mask.float().mean().item()),
        "wrong_ratio": float(wrong.float().mean().item()),
        "low_margin_ratio": float(low_margin.float().mean().item()),
        "low_conf_ratio": float(low_conf.float().mean().item()),
        "hard_pair_pred_ratio": float(hard_pair_pred.float().mean().item()),
        "wrong_mask": wrong,
        "low_conf_mask": low_conf,
        "low_margin_mask": low_margin,
        "hard_pair_pred_mask": hard_pair_pred,
        "conf_threshold": float(args.conf_threshold),
        "margin_threshold": float(args.margin_threshold),
        "num_classes": num_classes,
        "num_items": n,
        "folds": int(args.folds),
        "spatial_block": int(args.spatial_block),
        "split_strategy": str(args.split_strategy),
        "num_spatial_groups": int(torch.unique(spatial_groups).numel()),
        "epochs_per_fold": int(args.epochs),
        "seed": seed,
    }
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out_path)
    printable = {k: v for k, v in payload.items() if not isinstance(v, torch.Tensor)}
    printable.update({"visual_logits": list(logits_all.shape), "weak_score": list(weak_score.shape)})
    print(json.dumps({"saved": str(out_path), **printable}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
