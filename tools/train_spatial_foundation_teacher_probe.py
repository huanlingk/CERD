from __future__ import annotations

import argparse
import copy
import json
import math
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml
from scipy.io import loadmat
from sklearn.model_selection import GroupKFold
from torch.utils.data import DataLoader, TensorDataset


ROOT = Path(__file__).resolve().parents[1]


class TeacherProbe(nn.Module):
    def __init__(self, dim: int, num_classes: int, dropout: float = 0.05, hidden: int = 0) -> None:
        super().__init__()
        if hidden and hidden > 0:
            self.net = nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, hidden),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden, num_classes),
            )
        else:
            self.net = nn.Sequential(nn.LayerNorm(dim), nn.Dropout(dropout), nn.Linear(dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.float())


def _load_features(path: str | None) -> Optional[torch.Tensor]:
    if path is None or path in {"", "none", "None"}:
        return None
    d = torch.load(path, map_location="cpu")
    if not isinstance(d, dict):
        raise ValueError(f"cache must be a dict: {path}")
    for k in ("features", "feat", "teacher_features", "embeddings", "image_features"):
        if k in d and d[k] is not None:
            x = d[k].float()
            if x.ndim != 2:
                x = x.view(x.shape[0], -1).float()
            return x
    raise ValueError(f"no feature tensor found in {path}")


def _labels_coords_from_dataset(dataset: str, data_root: str, split: str = "train") -> tuple[torch.Tensor, torch.Tensor]:
    with open(ROOT / "dataset_info.yaml", "r", encoding="utf-8") as f:
        info = yaml.safe_load(f)[dataset]
    gt = loadmat(Path(data_root) / info["info"][0])[info["keys"][2]]
    idx_mat = loadmat(Path(data_root) / info["info"][2])
    key = info["keys"][3] if split == "train" else info["keys"][4]
    idx = idx_mat[key]
    labels = []
    coords = []
    for h, w in idx:
        labels.append(int(gt[int(h), int(w)]) - 1)
        coords.append([int(h), int(w)])
    return torch.tensor(labels, dtype=torch.long), torch.tensor(coords, dtype=torch.long)


def _labels_from_dataset(dataset: str, data_root: str, split: str = "train") -> torch.Tensor:
    return _labels_coords_from_dataset(dataset, data_root, split=split)[0]


def _stratified_split(labels: torch.Tensor, val_ratio: float, seed: int) -> Tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.RandomState(seed)
    train_idx, val_idx = [], []
    y = labels.cpu().numpy()
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        n_val = max(1, int(round(len(idx) * val_ratio))) if len(idx) > 2 else 1
        val_idx.extend(idx[:n_val].tolist())
        train_idx.extend(idx[n_val:].tolist())
    rng.shuffle(train_idx)
    rng.shuffle(val_idx)
    return torch.tensor(train_idx, dtype=torch.long), torch.tensor(val_idx, dtype=torch.long)


def _stratified_kfold(labels: torch.Tensor, folds: int, seed: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    folds = max(2, int(folds))
    rng = np.random.RandomState(seed)
    y = labels.cpu().numpy()
    parts: list[list[int]] = [[] for _ in range(folds)]
    for c in sorted(set(y.tolist())):
        idx = np.where(y == c)[0]
        rng.shuffle(idx)
        for i, sample_idx in enumerate(idx.tolist()):
            parts[i % folds].append(sample_idx)
    out = []
    all_idx = set(range(labels.numel()))
    for k in range(folds):
        va = sorted(parts[k])
        tr = sorted(all_idx.difference(va))
        out.append((torch.tensor(tr, dtype=torch.long), torch.tensor(va, dtype=torch.long)))
    return out


def _make_spatial_groups_from_coords(coords: torch.Tensor, block_size: int) -> torch.Tensor:
    if coords.ndim != 2 or coords.size(1) < 2:
        raise ValueError(f"invalid coords shape for spatial grouping: {tuple(coords.shape)}")
    bs = max(1, int(block_size))
    gh = torch.div(coords[:, 0], bs, rounding_mode="floor")
    gw = torch.div(coords[:, 1], bs, rounding_mode="floor")
    raw = gh * (int(gw.max().item()) + 1) + gw
    _, inv = torch.unique(raw, sorted=True, return_inverse=True)
    return inv.long()


def _spatial_group_kfold(labels: torch.Tensor, coords: torch.Tensor, folds: int, block_size: int) -> list[tuple[torch.Tensor, torch.Tensor]]:
    groups = _make_spatial_groups_from_coords(coords, block_size)
    folds = max(2, int(folds))
    if torch.unique(groups).numel() < folds:
        raise ValueError(f"not enough spatial groups ({int(torch.unique(groups).numel())}) for folds={folds}; reduce folds or spatial_block")
    gkf = GroupKFold(n_splits=folds)
    idx = torch.arange(labels.numel()).numpy()
    y = labels.cpu().numpy()
    g = groups.cpu().numpy()
    out = []
    for tr_idx, va_idx in gkf.split(idx, y, groups=g):
        out.append((torch.as_tensor(tr_idx, dtype=torch.long), torch.as_tensor(va_idx, dtype=torch.long)))
    return out


def _class_aware_spatial_group_kfold(labels: torch.Tensor, coords: torch.Tensor, folds: int, block_size: int, seed: int = 6) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Assign intact spatial blocks to folds while balancing class counts and fold sizes."""
    groups = _make_spatial_groups_from_coords(coords, block_size)
    folds = max(2, int(folds))
    uniq = torch.unique(groups, sorted=True)
    if uniq.numel() < folds:
        raise ValueError(f"not enough spatial groups ({int(uniq.numel())}) for folds={folds}; reduce folds or spatial_block")

    num_classes = int(labels.max().item()) + 1
    total_counts = torch.bincount(labels, minlength=num_classes).float()
    target_counts = total_counts / float(folds)
    target_total = float(labels.numel()) / float(folds)

    rng = np.random.RandomState(int(seed))
    group_infos = []
    for gid in uniq.tolist():
        idx = torch.where(groups == int(gid))[0]
        hist = torch.bincount(labels[idx], minlength=num_classes).float()
        # Prioritize large and class-informative groups; random jitter only breaks ties.
        priority = float(idx.numel()) + 0.25 * float(hist.max().item()) + 1e-4 * float(rng.rand())
        group_infos.append((priority, int(gid), idx, hist))
    group_infos.sort(key=lambda x: x[0], reverse=True)

    fold_counts = torch.zeros(folds, num_classes, dtype=torch.float32)
    fold_totals = torch.zeros(folds, dtype=torch.float32)
    fold_groups: list[list[int]] = [[] for _ in range(folds)]

    # Hard guarantee: every fold receives at least one group.
    seeded = group_infos[:folds]
    remaining = group_infos[folds:]
    for f, (_, gid, idx, hist) in enumerate(seeded):
        fold_counts[f] += hist
        fold_totals[f] += float(idx.numel())
        fold_groups[f].append(gid)

    def global_score(counts: torch.Tensor, totals: torch.Tensor) -> float:
        cls_score = (((counts - target_counts.view(1, -1)) ** 2) / (target_counts.view(1, -1) + 1.0)).sum().item()
        size_score = (((totals - target_total) ** 2) / max(target_total, 1.0)).sum().item()
        # Penalize folds that miss classes present globally, but keep this weaker than size/class balance.
        missing_present = ((counts == 0) & (total_counts.view(1, -1) > 0)).float().sum().item()
        # Strongly discourage extreme oversized folds.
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
    out: list[tuple[torch.Tensor, torch.Tensor]] = []
    for f in range(folds):
        gset = set(fold_groups[f])
        va_mask = torch.zeros(labels.numel(), dtype=torch.bool)
        for gid in gset:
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

def _metrics(logits: torch.Tensor, labels: torch.Tensor) -> dict:
    pred = logits.argmax(dim=1)
    num_classes = int(labels.max().item()) + 1
    oa = float((pred == labels).float().mean().item())
    accs, f1s = [], []
    for c in range(num_classes):
        tp = ((pred == c) & (labels == c)).sum().float()
        fp = ((pred == c) & (labels != c)).sum().float()
        fn = ((pred != c) & (labels == c)).sum().float()
        denom = (labels == c).sum().float()
        if denom > 0:
            accs.append(float((tp / denom.clamp_min(1)).item()))
        prec = tp / (tp + fp).clamp_min(1)
        rec = tp / (tp + fn).clamp_min(1)
        f1 = 2 * prec * rec / (prec + rec).clamp_min(1e-8)
        f1s.append(float(f1.item()))
    return {"oa": oa, "aa": float(np.mean(accs)), "macro_f1": float(np.mean(f1s))}


def _class_weights(labels: torch.Tensor, num_classes: int) -> torch.Tensor:
    counts = torch.bincount(labels, minlength=num_classes).float()
    w = counts.sum() / counts.clamp_min(1.0)
    w = w / w.mean().clamp_min(1e-6)
    return w


def _standardize_from_train(features: torch.Tensor, train_idx: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = features.float()
    mean = x[train_idx].mean(dim=0, keepdim=True)
    std = x[train_idx].std(dim=0, keepdim=True).clamp_min(1e-6)
    return (x - mean) / std, mean.cpu(), std.cpu()


def _fit_probe(
    name: str,
    x_std: torch.Tensor,
    labels: torch.Tensor,
    train_idx: torch.Tensor,
    val_idx: torch.Tensor,
    num_classes: int,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    seed: int,
    dropout: float,
    hidden: int,
    label_smoothing: float,
    verbose: bool = True,
) -> tuple[TeacherProbe, dict]:
    torch.manual_seed(seed)
    model = TeacherProbe(x_std.size(1), num_classes, dropout=dropout, hidden=hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    weights = _class_weights(labels[train_idx], num_classes).to(device)
    ds = TensorDataset(x_std[train_idx], labels[train_idx])
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
    best_state = copy.deepcopy(model.state_dict())
    best_score = -1e9
    best_epoch = -1
    patience = 0
    for ep in range(1, epochs + 1):
        model.train()
        lr_scale = 0.05 + 0.5 * 0.95 * (1.0 + math.cos(math.pi * ep / max(1, epochs)))
        for g in opt.param_groups:
            g["lr"] = lr * lr_scale
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(xb)
            loss = F.cross_entropy(logits, yb, weight=weights, label_smoothing=label_smoothing)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        model.eval()
        with torch.no_grad():
            val_logits = model(x_std[val_idx].to(device)).cpu()
        m = _metrics(val_logits, labels[val_idx])
        score = 1.5 * m["oa"] + 0.75 * m["aa"] + 0.25 * m["macro_f1"]
        if score > best_score:
            best_score = score
            best_epoch = ep
            best_state = copy.deepcopy(model.state_dict())
            patience = 0
        else:
            patience += 1
        if verbose and (ep == 1 or ep % max(1, epochs // 5) == 0 or ep == epochs):
            print(f"[{name}] epoch={ep:03d}/{epochs:03d} val_oa={m['oa']:.4f} val_aa={m['aa']:.4f} val_f1={m['macro_f1']:.4f} score={score:.4f}")
        if patience >= max(20, epochs // 5):
            break
    model.load_state_dict(best_state)
    model.eval()
    diag = {"best_epoch": best_epoch, "best_score": best_score}
    return model, diag


def _predict_probe(model: TeacherProbe, x_std: torch.Tensor, device: str, batch_size: int) -> torch.Tensor:
    logits_all = []
    loader = DataLoader(TensorDataset(x_std), batch_size=batch_size, shuffle=False)
    model.eval().to(device)
    with torch.no_grad():
        for (xb,) in loader:
            logits_all.append(model(xb.to(device)).cpu())
    model.cpu()
    return torch.cat(logits_all, dim=0)


def _train_one_probe(
    name: str,
    features: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    val_ratio: float,
    seed: int,
    dropout: float,
    hidden: int,
    label_smoothing: float,
) -> tuple[TeacherProbe, torch.Tensor, dict]:
    tr_idx, va_idx = _stratified_split(labels, val_ratio, seed)
    x_std, mean, std = _standardize_from_train(features, tr_idx)
    model, diag0 = _fit_probe(name, x_std, labels, tr_idx, va_idx, num_classes, device, epochs, batch_size, lr, weight_decay, seed, dropout, hidden, label_smoothing, verbose=True)
    logits = _predict_probe(model, x_std, device, batch_size)
    train_metrics = _metrics(logits, labels)
    val_metrics = _metrics(logits[va_idx], labels[va_idx])
    diag = {
        **diag0,
        "train": train_metrics,
        "val": val_metrics,
        "val_ratio": val_ratio,
        "feature_dim": int(features.shape[1]),
        "norm_mean": mean.cpu(),
        "norm_std": std.cpu(),
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
    }
    print(f"[{name}] best_epoch={diag['best_epoch']} train={train_metrics} val={val_metrics}")
    return model.cpu(), logits, diag


def _train_oof_probe(
    name: str,
    features: torch.Tensor,
    labels: torch.Tensor,
    num_classes: int,
    device: str,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    folds: int,
    seed: int,
    dropout: float,
    hidden: int,
    label_smoothing: float,
    splits: Optional[list[tuple[torch.Tensor, torch.Tensor]]] = None,
    split_name: str = "stratified",
) -> tuple[torch.Tensor, dict]:
    splits = splits if splits is not None else _stratified_kfold(labels, folds, seed)
    oof_logits = torch.zeros(labels.numel(), num_classes, dtype=torch.float32)
    fold_diags = []
    for fi, (tr_idx, va_idx) in enumerate(splits, start=1):
        x_std, mean, std = _standardize_from_train(features, tr_idx)
        model, diag = _fit_probe(f"{name}_oof{fi}/{folds}", x_std, labels, tr_idx, va_idx, num_classes, device, epochs, batch_size, lr, weight_decay, seed + 1000 + fi, dropout, hidden, label_smoothing, verbose=False)
        with torch.no_grad():
            val_logits = _predict_probe(model, x_std[va_idx], device, batch_size)
        oof_logits[va_idx] = val_logits
        m = _metrics(val_logits, labels[va_idx])
        fold_diags.append({"fold": fi, "num_train": int(tr_idx.numel()), "num_oof": int(va_idx.numel()), "metrics": m, **diag})
        print(
            f"[{name} {split_name} OOF] fold={fi}/{folds} oof_oa={m['oa']:.4f} oof_aa={m['aa']:.4f} oof_f1={m['macro_f1']:.4f} "
            f"train_counts={_class_count_string(labels, tr_idx, num_classes)} held_counts={_class_count_string(labels, va_idx, num_classes)}"
        )
    oof_metrics = _metrics(oof_logits, labels)
    diag_all = {"folds": folds, "split_name": split_name, "oof": oof_metrics, "fold_diagnostics": fold_diags, "feature_dim": int(features.shape[1])}
    print(f"[{name} OOF] all={oof_metrics}")
    return oof_logits, diag_all


def _fuse_probs(spec_logits: Optional[torch.Tensor], spat_logits: Optional[torch.Tensor], labels: torch.Tensor, temperature: float = 1.0) -> torch.Tensor:
    probs = []
    weights = []
    for logits in (spec_logits, spat_logits):
        if logits is None:
            continue
        p = F.softmax(logits.float() / max(float(temperature), 1e-6), dim=-1)
        py = p.gather(1, labels[:, None]).squeeze(1).clamp(0.0, 1.0)
        top2 = torch.topk(p, k=2, dim=-1).values if p.size(1) > 1 else torch.cat([p, torch.zeros_like(p)], dim=1)
        margin = (top2[:, 0] - top2[:, 1]).clamp_min(0.0)
        ent = -(p * (p + 1e-8).log()).sum(dim=-1) / max(float(np.log(p.size(1))), 1e-6)
        w = (py + 1e-6) * (margin + 1e-6).sqrt() * (1.0 - ent + 1e-6).sqrt()
        probs.append(p)
        weights.append(w)
    if len(probs) == 1:
        return probs[0]
    denom = (weights[0] + weights[1]).clamp_min(1e-8)
    fused = (weights[0][:, None] * probs[0] + weights[1][:, None] * probs[1]) / denom[:, None]
    return fused / fused.sum(dim=-1, keepdim=True).clamp_min(1e-8)


def _hard_pairs_from_probs(probs: torch.Tensor, labels: torch.Tensor, topk: int) -> dict[int, list[int]]:
    c = probs.size(1)
    out = {}
    for cls in range(c):
        mask = labels == cls
        if mask.any():
            mean_p = probs[mask].mean(dim=0)
        else:
            mean_p = probs.mean(dim=0)
        mean_p = mean_p.clone()
        mean_p[cls] = -1.0
        k = max(1, min(int(topk), c - 1))
        out[int(cls)] = [int(x) for x in torch.topk(mean_p, k=k).indices.tolist()]
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Build the class-aware spatial OOF HyperSIGMA dual-teacher bank.")
    p.add_argument("--dataset", required=True, choices=["Berlin", "Augsburg", "Houston2013"])
    p.add_argument("--data_root", default=None, help="Default: ./data/<Dataset>")
    p.add_argument("--pretrained_root", default=None, help="Default: ./pretrained/HyperSIGMA")
    p.add_argument("--spec_cache", default=None, help="Default: <pretrained_root>/<dataset>_hypersigma_spec_train.pt")
    p.add_argument("--spat_cache", default=None, help="Default: <pretrained_root>/<dataset>_hypersigma_spat_train.pt")
    p.add_argument("--output", default=None, help="Default: ./teacher_bank/<dataset>_classaware_spatial_oof_dual_teacher.pt")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=128)
    p.add_argument("--lr", type=float, default=8e-4)
    p.add_argument("--weight_decay", type=float, default=1e-3)
    p.add_argument("--val_ratio", type=float, default=0.20)
    p.add_argument("--seed", type=int, default=6)
    p.add_argument("--dropout", type=float, default=0.10)
    p.add_argument("--hidden", type=int, default=0, help="0 = linear probe; >0 = one-hidden-layer probe")
    p.add_argument("--label_smoothing", type=float, default=0.03)
    p.add_argument("--topk_hard", type=int, default=2)
    p.add_argument("--oof_folds", type=int, default=5, help=">1 exports out-of-fold logits; 0/1 exports in-sample logits")
    p.add_argument("--spatial_block", type=int, default=None, help="Default: Berlin/Houston2013=32, Augsburg=24")
    p.add_argument("--split_strategy", choices=["group", "class_aware"], default="class_aware", help="Spatial OOF fold assignment.")
    p.add_argument("--also_train_final_probe", action="store_true", help="also train a final full-data probe for diagnostics only")
    args = p.parse_args()

    lower = args.dataset.lower()
    pretrained_root = Path(args.pretrained_root) if args.pretrained_root else ROOT / "pretrained" / "HyperSIGMA"
    if args.data_root is None:
        args.data_root = str(ROOT / "data" / args.dataset)
    if args.spec_cache is None:
        args.spec_cache = str(pretrained_root / f"{lower}_hypersigma_spec_train.pt")
    if args.spat_cache is None:
        args.spat_cache = str(pretrained_root / f"{lower}_hypersigma_spat_train.pt")
    if args.output is None:
        args.output = str(ROOT / "teacher_bank" / f"{lower}_classaware_spatial_oof_dual_teacher.pt")
    if args.spatial_block is None:
        args.spatial_block = {"Berlin": 32, "Augsburg": 24, "Houston2013": 32}[args.dataset]

    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    labels, coords = _labels_coords_from_dataset(args.dataset, args.data_root, split="train")
    num_classes = int(labels.max().item()) + 1
    spec_feat = _load_features(args.spec_cache)
    spat_feat = _load_features(args.spat_cache)
    if spec_feat is None and spat_feat is None:
        raise ValueError("at least one of --spec_cache or --spat_cache is required")
    if spec_feat is not None and spec_feat.shape[0] != labels.numel():
        raise ValueError(f"spec feature N={spec_feat.shape[0]} does not match train labels N={labels.numel()}")
    if spat_feat is not None and spat_feat.shape[0] != labels.numel():
        raise ValueError(f"spat feature N={spat_feat.shape[0]} does not match train labels N={labels.numel()}")

    device = args.device if torch.cuda.is_available() and str(args.device).startswith("cuda") else "cpu"
    payload = {
        "source": ("class_aware_spatial_oof_task_adaptive_dual_foundation_teacher_probe" if int(args.oof_folds) > 1 and args.split_strategy == "class_aware" else ("spatial_oof_task_adaptive_dual_foundation_teacher_probe" if int(args.oof_folds) > 1 else "task_adaptive_dual_foundation_teacher_probe")),
        "dataset": args.dataset,
        "num_classes": num_classes,
        "labels": labels,
        "spec_cache": args.spec_cache,
        "spat_cache": args.spat_cache,
        "probe_config": vars(args),
        "is_oof": bool(int(args.oof_folds) > 1),
        "oof_folds": int(args.oof_folds) if int(args.oof_folds) > 1 else 0,
        "spatial_block": int(args.spatial_block),
        "split_strategy": str(args.split_strategy),
    }
    spatial_splits = None
    if int(args.oof_folds) > 1:
        if args.split_strategy == "class_aware":
            spatial_splits = _class_aware_spatial_group_kfold(labels, coords, int(args.oof_folds), int(args.spatial_block), seed=int(args.seed))
        else:
            spatial_splits = _spatial_group_kfold(labels, coords, int(args.oof_folds), int(args.spatial_block))
        print(f"spatial_teacher_oof: strategy={args.split_strategy} groups={int(torch.unique(_make_spatial_groups_from_coords(coords, int(args.spatial_block))).numel())} block={int(args.spatial_block)} folds={int(args.oof_folds)}")
    spec_logits = None
    spat_logits = None
    diagnostics = {}
    folds = int(args.oof_folds)
    if spec_feat is not None:
        if folds > 1:
            spec_logits, diag = _train_oof_probe("spec", spec_feat, labels, num_classes, device, args.epochs, args.batch_size, args.lr, args.weight_decay, folds, args.seed, args.dropout, args.hidden, args.label_smoothing, splits=spatial_splits, split_name=("class-aware-spatial" if args.split_strategy == "class_aware" else "spatial"))
        else:
            _, spec_logits, diag = _train_one_probe("spec", spec_feat, labels, num_classes, device, args.epochs, args.batch_size, args.lr, args.weight_decay, args.val_ratio, args.seed, args.dropout, args.hidden, args.label_smoothing)
        payload["spec_logits"] = spec_logits.float()
        diagnostics["spec"] = diag
        payload["spec_val_acc"] = diag.get("oof", diag.get("val", {})).get("oa", None)
    if spat_feat is not None:
        if folds > 1:
            spat_logits, diag = _train_oof_probe("spat", spat_feat, labels, num_classes, device, args.epochs, args.batch_size, args.lr, args.weight_decay, folds, args.seed + 17, args.dropout, args.hidden, args.label_smoothing, splits=spatial_splits, split_name=("class-aware-spatial" if args.split_strategy == "class_aware" else "spatial"))
        else:
            _, spat_logits, diag = _train_one_probe("spat", spat_feat, labels, num_classes, device, args.epochs, args.batch_size, args.lr, args.weight_decay, args.val_ratio, args.seed + 17, args.dropout, args.hidden, args.label_smoothing)
        payload["spat_logits"] = spat_logits.float()
        diagnostics["spat"] = diag
        payload["spat_val_acc"] = diag.get("oof", diag.get("val", {})).get("oa", None)

    dual_probs = _fuse_probs(spec_logits, spat_logits, labels)
    dual_metrics = _metrics(dual_probs, labels)
    hard_pairs = _hard_pairs_from_probs(dual_probs, labels, args.topk_hard)
    payload["dual_probs"] = dual_probs.float()
    payload["dual_train_acc"] = dual_metrics["oa"]
    payload["dual_train_metrics"] = dual_metrics
    payload["hard_pairs"] = hard_pairs
    payload["class_counts"] = torch.bincount(labels, minlength=num_classes).tolist()
    payload["diagnostics"] = diagnostics

    if args.also_train_final_probe:
        # Optional diagnostic only. These logits are not used by the default student trainer.
        final = {}
        if spec_feat is not None:
            _, flogits, fdiag = _train_one_probe("spec_final_diag", spec_feat, labels, num_classes, device, args.epochs, args.batch_size, args.lr, args.weight_decay, args.val_ratio, args.seed + 100, args.dropout, args.hidden, args.label_smoothing)
            final["spec_final_metrics"] = fdiag.get("train", {})
            final["spec_final_logits"] = flogits.float()
        if spat_feat is not None:
            _, flogits, fdiag = _train_one_probe("spat_final_diag", spat_feat, labels, num_classes, device, args.epochs, args.batch_size, args.lr, args.weight_decay, args.val_ratio, args.seed + 117, args.dropout, args.hidden, args.label_smoothing)
            final["spat_final_metrics"] = fdiag.get("train", {})
            final["spat_final_logits"] = flogits.float()
        payload["final_probe_diagnostics"] = final

    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, out)
    printable = {
        "saved": str(out),
        "source": payload["source"],
        "is_oof": payload["is_oof"],
        "oof_folds": payload["oof_folds"],
        "split_strategy": payload.get("split_strategy"),
        "num_classes": num_classes,
        "class_counts": payload["class_counts"],
        "spec_logits": None if spec_logits is None else list(spec_logits.shape),
        "spat_logits": None if spat_logits is None else list(spat_logits.shape),
        "dual_train_metrics": dual_metrics,
        "hard_pairs": hard_pairs,
        "diagnostics": diagnostics,
    }
    print(json.dumps(printable, ensure_ascii=False, indent=2, default=str))


if __name__ == "__main__":
    main()
