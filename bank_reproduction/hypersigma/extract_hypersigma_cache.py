#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Extract spectral and spatial features from frozen HyperSIGMA encoders."""
from __future__ import annotations

import argparse
import json
import sys
import types
import importlib.util
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


PROJECT_ROOT = Path(__file__).resolve().parents[2]


DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "Berlin": {
        "prefix": "berlin",
        "hsi_file": "berlin_hsi.mat",
        "gt_file": "berlin_gt.mat",
        "index_file": "berlin_index.mat",
        "hsi_key": "berlin_hsi",
        "gt_key": "berlin_gt",
        "train_key": "berlin_train",
        "test_key": "berlin_test",
        "num_classes": 8,
        "pca_components": 30,
    },
    "Augsburg": {
        "prefix": "augsburg",
        "hsi_file": "augsburg_hsi.mat",
        "gt_file": "augsburg_gt.mat",
        "index_file": "augsburg_index.mat",
        "hsi_key": "augsburg_hsi",
        "gt_key": "augsburg_gt",
        "train_key": "augsburg_train",
        "test_key": "augsburg_test",
        "num_classes": 7,
        "pca_components": 30,
    },
    "Houston2013": {
        "prefix": "houston2013",
        "hsi_file": "houston_hsi.mat",
        "gt_file": "houston_gt.mat",
        "index_file": "houston_index.mat",
        "hsi_key": "houston_hsi",
        "gt_key": "houston_gt",
        "train_key": "houston_train",
        "test_key": "houston_test",
        "num_classes": 15,
        "pca_components": 30,
    },
}


def log(msg: str) -> None:
    print(msg, flush=True)


def install_mmengine_stub() -> None:
    try:
        import mmengine.dist  # noqa: F401
        return
    except Exception:
        pass
    mmengine = types.ModuleType("mmengine")
    dist = types.ModuleType("mmengine.dist")

    def get_dist_info():
        return 0, 1

    dist.get_dist_info = get_dist_info
    mmengine.dist = dist
    sys.modules.setdefault("mmengine", mmengine)
    sys.modules.setdefault("mmengine.dist", dist)


def mat_payload(path: Path) -> Dict[str, Any]:
    return {k: v for k, v in sio.loadmat(str(path)).items() if not k.startswith("__")}


def pick_key(d: Dict[str, Any], preferred: Optional[str], prefer_3d: Optional[bool] = None) -> Tuple[str, np.ndarray]:
    if preferred and preferred in d and isinstance(d[preferred], np.ndarray):
        return preferred, np.asarray(d[preferred])
    cand = []
    for k, v in d.items():
        if not isinstance(v, np.ndarray):
            continue
        if v.size <= 100 or v.ndim not in (2, 3):
            continue
        if prefer_3d is not None:
            if prefer_3d and v.ndim != 3:
                continue
            if (not prefer_3d) and v.ndim != 2:
                continue
        cand.append((v.size, k, np.asarray(v)))
    if not cand:
        raise RuntimeError(f"No usable ndarray found. keys={list(d.keys())}")
    cand.sort(reverse=True, key=lambda t: t[0])
    _, k, arr = cand[0]
    return k, arr


def as_hwc(x: np.ndarray) -> np.ndarray:
    if x.ndim != 3:
        raise ValueError(f"Expected 3D HSI, got {x.shape}")
    # Common C,H,W -> H,W,C conversion. Most project files are already H,W,C.
    if x.shape[0] <= 256 and x.shape[1] > 256 and x.shape[2] > 256:
        x = np.transpose(x, (1, 2, 0))
    return np.asarray(x, dtype=np.float32)


def normalize_gt(gt: np.ndarray) -> np.ndarray:
    gt = np.asarray(gt).squeeze()
    if gt.ndim != 2:
        raise ValueError(f"Expected 2D gt, got {gt.shape}")
    return gt.astype(np.int64)


def _coords_from_linear(arr: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    vals = np.asarray(arr).reshape(-1).astype(np.int64)
    vals = vals[vals >= 0]
    if vals.size == 0:
        return np.zeros((0, 2), dtype=np.int64)
    h, w = shape
    # MATLAB linear indices are normally 1-based and column-major. Python masks are 0-based row-major.
    # Try both and keep the one with more in-range points. If both are valid, prefer MATLAB style
    # when min >= 1 because .mat index files usually come from MATLAB.
    candidates = []
    # 1-based MATLAB column-major
    v1 = vals - 1
    r1 = v1 % h
    c1 = v1 // h
    coords1 = np.stack([r1, c1], axis=1)
    valid1 = (coords1[:, 0] >= 0) & (coords1[:, 0] < h) & (coords1[:, 1] >= 0) & (coords1[:, 1] < w)
    candidates.append((int(valid1.sum()), "matlab1", coords1[valid1]))
    # 0-based row-major
    v0 = vals
    r0 = v0 // w
    c0 = v0 % w
    coords0 = np.stack([r0, c0], axis=1)
    valid0 = (coords0[:, 0] >= 0) & (coords0[:, 0] < h) & (coords0[:, 1] >= 0) & (coords0[:, 1] < w)
    candidates.append((int(valid0.sum()), "row0", coords0[valid0]))
    candidates.sort(reverse=True, key=lambda x: x[0])
    return candidates[0][2].astype(np.int64)


def _coords_from_2col(arr: np.ndarray, gt_shape: Tuple[int, int]) -> np.ndarray:
    a = np.asarray(arr)
    if a.ndim != 2:
        raise ValueError(a.shape)
    coords = a.T if (a.shape[0] == 2 and a.shape[1] != 2) else a
    coords = coords[:, :2].astype(np.int64)
    h, w = gt_shape
    # convert 1-based if plausible
    if coords.size and coords.min() >= 1 and coords[:, 0].max() <= h and coords[:, 1].max() <= w:
        coords = coords - 1
    valid = (coords[:, 0] >= 0) & (coords[:, 0] < h) & (coords[:, 1] >= 0) & (coords[:, 1] < w)
    return coords[valid].astype(np.int64)


def load_coords_from_index(index_path: Path, split_key: str, split: str, gt: np.ndarray) -> Tuple[np.ndarray, np.ndarray, str]:
    d = mat_payload(index_path)
    split_l = split.lower()
    preferred_keys = []
    if split_l == "train":
        preferred_keys = [split_key, split_key.replace("_train", "_tr"), "train", "trn", "TR", "train_index"]
    elif split_l == "test":
        preferred_keys = [split_key.replace("_train", "_test"), "test", "tst", "TE", "test_index"]
    elif split_l == "all":
        preferred_keys = [split_key.replace("_train", "_all"), "all", "index"]

    def try_arr(key: str, arr: np.ndarray) -> Optional[np.ndarray]:
        arr = np.asarray(arr)
        if arr.ndim == 2 and arr.shape == gt.shape:
            return np.column_stack(np.nonzero(arr > 0)).astype(np.int64)
        if arr.ndim == 2 and 2 in arr.shape:
            return _coords_from_2col(arr, gt.shape)
        if arr.ndim == 1 or (arr.ndim == 2 and 1 in arr.shape):
            return _coords_from_linear(arr, gt.shape)
        return None

    for k in preferred_keys:
        if k in d and isinstance(d[k], np.ndarray):
            coords = try_arr(k, d[k])
            if coords is not None and len(coords) > 0:
                labels = gt[coords[:, 0], coords[:, 1]].astype(np.int64)
                if labels.min() >= 1:
                    labels = labels - 1
                return coords, labels, k

    # fallback: score keys containing train/test/all
    scored = []
    patterns = [split_l]
    if split_l == "train":
        patterns += ["trn", "tr"]
    if split_l == "test":
        patterns += ["tst", "te"]
    for k, v in d.items():
        if not isinstance(v, np.ndarray):
            continue
        kl = k.lower()
        score = sum(1 for p in patterns if p in kl)
        if score == 0:
            continue
        coords = try_arr(k, v)
        if coords is not None and len(coords) > 0:
            scored.append((score, len(coords), k, coords))
    if scored:
        scored.sort(reverse=True, key=lambda x: (x[0], x[1]))
        _, _, k, coords = scored[0]
        labels = gt[coords[:, 0], coords[:, 1]].astype(np.int64)
        if labels.min() >= 1:
            labels = labels - 1
        return coords, labels, k

    raise RuntimeError(f"Could not infer {split} coords from {index_path}. keys={list(d.keys())}")


def load_dataset(dataset: str, data_root: Path, split: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    spec = DATASET_SPECS[dataset]
    hsi_path = data_root / spec["hsi_file"]
    gt_path = data_root / spec["gt_file"]
    index_path = data_root / spec["index_file"]
    missing = [str(p) for p in [hsi_path, gt_path, index_path] if not p.exists()]
    if missing:
        raise FileNotFoundError("Missing required dataset file(s):\n" + "\n".join(missing))

    hsi_d = mat_payload(hsi_path)
    gt_d = mat_payload(gt_path)
    hk, hsi = pick_key(hsi_d, spec.get("hsi_key"), prefer_3d=True)
    gk, gt = pick_key(gt_d, spec.get("gt_key"), prefer_3d=False)
    hsi = as_hwc(hsi)
    gt = normalize_gt(gt)
    coords, labels, ik = load_coords_from_index(index_path, spec["train_key"], split, gt)
    if labels.size == 0:
        raise RuntimeError(f"No labels loaded for {dataset} split={split}")
    if labels.min() < 0:
        raise RuntimeError(f"Negative labels found after conversion: min={labels.min()} max={labels.max()}")
    log(f"[data] dataset={dataset} split={split}")
    log(f"[data] hsi={hsi_path} key={hk} shape={hsi.shape}")
    log(f"[data] gt={gt_path} key={gk} shape={gt.shape}")
    log(f"[data] index={index_path} key={ik} num={len(labels)} labels_minmax=({int(labels.min())},{int(labels.max())})")
    return hsi, coords, labels, spec


def _fit_covariance_eigh_compat(x: np.ndarray, n_components: int):
    """Fit whitened PCA on the specified spectra."""
    x = x.astype(np.float32, copy=False)
    n_samples = x.shape[0]

    mean_ = np.mean(x, axis=0)
    mean_ = np.reshape(np.asarray(mean_), (-1,))

    covariance = x.T @ x
    covariance -= (
        n_samples
        * np.reshape(mean_, (-1, 1))
        * np.reshape(mean_, (1, -1))
    )
    covariance /= n_samples - 1

    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.reshape(np.asarray(eigenvalues), (-1,))
    eigenvectors = np.asarray(eigenvectors)

    eigenvalues = np.flip(eigenvalues, axis=0)
    eigenvectors = np.flip(eigenvectors, axis=1)
    eigenvalues[eigenvalues < 0.0] = 0.0

    # Same deterministic sign convention as sklearn.utils.extmath.svd_flip.
    vt = eigenvectors.T
    max_abs_rows = np.argmax(np.abs(vt), axis=1)
    signs = np.sign(vt[np.arange(vt.shape[0]), max_abs_rows])
    signs[signs == 0] = 1.0
    vt *= signs[:, np.newaxis]

    components = np.array(vt[:n_components, :], copy=True)
    explained_variance = np.array(eigenvalues[:n_components], copy=True)
    return mean_, components, explained_variance


def _transform_covariance_eigh_compat(
    x: np.ndarray,
    mean_: np.ndarray,
    components: np.ndarray,
    explained_variance: np.ndarray,
) -> np.ndarray:
    """Transform with the exact operation order used by sklearn covariance_eigh PCA."""
    x = x.astype(np.float32, copy=False)
    transformed = x @ components.T
    transformed -= np.reshape(mean_, (1, -1)) @ components.T

    scale = np.sqrt(explained_variance)
    min_scale = np.finfo(scale.dtype).eps
    scale = np.array(scale, copy=True)
    scale[scale < min_scale] = min_scale
    transformed /= scale
    return transformed.astype(np.float32, copy=False)


def fit_transform_pca(
    hsi: np.ndarray,
    coords: np.ndarray,
    n_components: int,
    fit: str = "train",
    seed: int = 6,
    max_fit_samples: int = 0,
    dataset: Optional[str] = None,
) -> np.ndarray:
    h, w, c = hsi.shape
    rng = np.random.default_rng(seed)
    if fit == "train":
        fit_x = hsi[coords[:, 0], coords[:, 1], :]
    elif fit == "all":
        flat = hsi.reshape(-1, c)
        if max_fit_samples and 0 < max_fit_samples < flat.shape[0]:
            idx = rng.choice(flat.shape[0], size=max_fit_samples, replace=False)
            fit_x = flat[idx]
        else:
            fit_x = flat
    else:
        raise ValueError(f"Unknown pca_fit={fit}")

    fit_x = fit_x.astype(np.float32, copy=False)
    flat = hsi.reshape(-1, c).astype(np.float32, copy=False)
    out = np.empty((h * w, n_components), dtype=np.float32)
    chunk = 262144

    log(
        f"[pca] dataset={dataset} fit={fit} fit_shape={fit_x.shape} "
        f"components={n_components} whiten=True solver=covariance_eigh_compat"
    )
    mean_, components, explained_variance = _fit_covariance_eigh_compat(
        fit_x, n_components
    )
    for st in tqdm(range(0, flat.shape[0], chunk), desc="PCA transform"):
        ed = min(st + chunk, flat.shape[0])
        out[st:ed] = _transform_covariance_eigh_compat(
            flat[st:ed], mean_, components, explained_variance
        )

    return out.reshape(h, w, n_components)


class PatchDataset(Dataset):
    def __init__(self, img: np.ndarray, coords: np.ndarray, labels: np.ndarray, patch: int, max_samples: int = 0):
        if max_samples and max_samples > 0:
            coords = coords[:max_samples]
            labels = labels[:max_samples]
        self.coords = coords.astype(np.int64)
        self.labels = labels.astype(np.int64)
        self.patch = int(patch)
        m = patch // 2
        self.padded = np.pad(img.astype(np.float32), ((m, m), (m, m), (0, 0)), mode="constant")
        self.margin = m

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, i: int):
        r, c = self.coords[i]
        r += self.margin
        c += self.margin
        m = self.margin
        patch = self.padded[r-m:r+m+1, c-m:c+m+1, :]
        x = torch.from_numpy(np.ascontiguousarray(patch.transpose(2, 0, 1))).float()
        return x, int(self.labels[i]), torch.tensor(self.coords[i], dtype=torch.long)


def _load_py_module(module_name: str, file_path: Path):
    if not file_path.exists():
        raise FileNotFoundError(f"Official HyperSIGMA source file not found: {file_path}")
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not create import spec for {file_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = mod
    spec.loader.exec_module(mod)
    return mod


def import_official(source_root: Path):
    install_mmengine_stub()
    model_dir = Path(source_root) / "model"
    if not model_dir.exists():
        raise FileNotFoundError(f"Expected official ImageClassification source_root containing model/: {source_root}")
    spec_mod = _load_py_module("hypersigma_official_SpecViT_fusion_direct", model_dir / "SpecViT_fusion.py")
    spat_mod = _load_py_module("hypersigma_official_SpatViT_fusion_patch_direct", model_dir / "SpatViT_fusion_patch.py")
    log(f"[import] SpecViT_fusion={model_dir / 'SpecViT_fusion.py'}")
    log(f"[import] SpatViT_fusion_patch={model_dir / 'SpatViT_fusion_patch.py'}")
    return spec_mod, spat_mod


def make_spec_model(SpecViT_fusion, img_size: int, in_chans: int, use_ckpt: bool = False) -> nn.Module:
    return SpecViT_fusion.SpectralVisionTransformer(
        NUM_TOKENS=100,
        img_size=img_size,
        in_chans=in_chans,
        drop_path_rate=0.1,
        out_indices=[3, 5, 7, 11],
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        use_checkpoint=use_ckpt,
        use_abs_pos_emb=True,
        interval=3,
        n_points=8,
    )


def make_spat_model(SpatViT_fusion_patch, img_size: int, in_chans: int, patch_size: int, num_classes: int, use_ckpt: bool = False) -> nn.Module:
    return SpatViT_fusion_patch.SpatViT(
        img_size=img_size,
        num_classes=num_classes,
        in_chans=in_chans,
        patch_size=patch_size,
        drop_path_rate=0.1,
        out_indices=[3, 5, 7, 11],
        embed_dim=768,
        depth=12,
        num_heads=12,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        drop_rate=0.0,
        attn_drop_rate=0.0,
        use_checkpoint=use_ckpt,
        use_abs_pos_emb=True,
        interval=3,
        n_points=8,
    )


def unwrap_state(obj: Any) -> Dict[str, torch.Tensor]:
    if isinstance(obj, dict):
        for key in ["model", "state_dict", "module", "net"]:
            if key in obj and isinstance(obj[key], dict):
                obj = obj[key]
                break
    if not isinstance(obj, dict):
        raise RuntimeError("checkpoint does not contain a state_dict-like object")
    state = {}
    for k, v in obj.items():
        if isinstance(v, torch.Tensor):
            if k.startswith("module."):
                k = k[len("module."):]
            state[k] = v
    return state


def clean_state_for_mode(state: Dict[str, torch.Tensor], mode: str, model: nn.Module) -> Dict[str, torch.Tensor]:
    model_state = model.state_dict()
    drop_substrings = [
        "patch_embed.proj",
        "pos_embed",
        "classifier", "classifier1", "cls.",
        "spat_output_maps", "spat_map",
    ]
    if mode == "spec":
        drop_substrings += ["fpn1.0.weight"]
    cleaned = {}
    dropped = 0
    shape_drop = 0
    for k, v in state.items():
        if any(s in k for s in drop_substrings):
            dropped += 1
            continue
        if k not in model_state:
            continue
        if tuple(v.shape) != tuple(model_state[k].shape):
            shape_drop += 1
            continue
        cleaned[k] = v
    log(f"[load] mode={mode} kept={len(cleaned)} dropped_name={dropped} dropped_shape={shape_drop} model_keys={len(model_state)}")
    return cleaned


def load_weights(model: nn.Module, ckpt: Path, mode: str) -> None:
    raw = torch.load(str(ckpt), map_location="cpu")
    state = unwrap_state(raw)
    cleaned = clean_state_for_mode(state, mode, model)
    msg = model.load_state_dict(cleaned, strict=False)
    log(f"[load] missing={len(msg.missing_keys)} unexpected={len(msg.unexpected_keys)}")
    if msg.missing_keys:
        log(f"[load] missing_sample={msg.missing_keys[:10]}")
    if msg.unexpected_keys:
        log(f"[load] unexpected_sample={msg.unexpected_keys[:10]}")


def spec_to_feature(out: Any) -> torch.Tensor:
    if isinstance(out, (list, tuple)):
        x = out[0]
    else:
        x = out
    if x.ndim == 3:
        return x.mean(dim=1)
    if x.ndim == 4:
        return F.adaptive_avg_pool2d(x, 1).flatten(1)
    if x.ndim == 2:
        return x
    raise RuntimeError(f"Unsupported spec output shape: {tuple(x.shape)}")


def spat_to_feature(out: Any, pool: str = "concat") -> torch.Tensor:
    if not isinstance(out, (list, tuple)):
        out = [out]
    feats = []
    for x in out:
        if x.ndim == 4:
            feats.append(F.adaptive_avg_pool2d(x, 1).flatten(1))
        elif x.ndim == 3:
            feats.append(x.mean(dim=1))
        elif x.ndim == 2:
            feats.append(x)
    if not feats:
        raise RuntimeError("No usable spat features")
    if pool == "mean" and len(feats) > 1 and all(f.shape[1] == feats[0].shape[1] for f in feats):
        return torch.stack(feats, dim=0).mean(dim=0)
    return torch.cat(feats, dim=1)


@torch.no_grad()
def extract(model: nn.Module, mode: str, loader: DataLoader, device: torch.device, spat_pool: str) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    model.eval().to(device)
    features: List[torch.Tensor] = []
    labels: List[torch.Tensor] = []
    coords: List[torch.Tensor] = []
    for x, y, xy in tqdm(loader, desc=f"extract {mode}"):
        x = x.to(device, non_blocking=True)
        out = model(x)
        feat = spec_to_feature(out) if mode == "spec" else spat_to_feature(out, pool=spat_pool)
        features.append(feat.detach().cpu().float())
        labels.append(y.cpu().long())
        coords.append(xy.cpu().long())
    return torch.cat(features, 0), torch.cat(labels, 0), torch.cat(coords, 0)


def save_cache(path: Path, features: torch.Tensor, labels: torch.Tensor, coords: torch.Tensor, args: argparse.Namespace, mode: str, spec: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    obj = {
        "features": features,
        "labels": labels,
        "coords": coords,
        "dataset": args.dataset,
        "split": args.split,
        "mode": mode,
        "source": "official_HyperSIGMA_ImageClassification_direct_no_yaml",
        "ckpt": str(args.spec_ckpt if mode == "spec" else args.spat_ckpt),
        "img_size": int(args.img_size),
        "patch_size": int(args.patch_size),
        "pca_components": int(args.pca_components),
        "pca_fit": args.pca_fit,
        "feature_shape": list(features.shape),
        "num_samples": int(features.shape[0]),
        "num_classes": int(labels.max().item() + 1),
    }
    torch.save(obj, str(path))
    log(json.dumps({"saved": str(path), "features": list(features.shape), "labels": list(labels.shape)}, indent=2))


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=sorted(DATASET_SPECS.keys()))
    p.add_argument("--data_root", default=None, help="Default: ./data/<Dataset>")
    p.add_argument("--hyper_root", default=None, help="Default: ./pretrained/HyperSIGMA")
    p.add_argument("--source_root", default=None, help="Default: <hyper_root>/HyperSIGMA-main/ImageClassification")
    p.add_argument("--spec_ckpt", default=None)
    p.add_argument("--spat_ckpt", default=None)
    p.add_argument("--out_root", default=None, help="Default: same as --hyper_root")
    p.add_argument("--mode", choices=["spec", "spat", "both"], default="both")
    p.add_argument("--split", choices=["train", "test", "all"], default="train")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--num_workers", type=int, default=0)
    p.add_argument("--img_size", type=int, default=33)
    p.add_argument("--patch_size", type=int, default=2)
    p.add_argument("--pca_components", type=int, default=0, help="0 uses dataset default, usually 30")
    p.add_argument("--pca_fit", choices=["train", "all"], default="train")
    p.add_argument("--pca_fit_samples", type=int, default=0)
    p.add_argument("--max_samples", type=int, default=0)
    p.add_argument("--spat_pool", choices=["concat", "mean"], default="concat")
    p.add_argument("--seed", type=int, default=6)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    spec = DATASET_SPECS[args.dataset]
    if args.data_root is None:
        args.data_root = str(PROJECT_ROOT / "data" / args.dataset)
    if args.hyper_root is None:
        args.hyper_root = str(PROJECT_ROOT / "pretrained" / "HyperSIGMA")
    if args.out_root is None:
        args.out_root = args.hyper_root
    hyper_root = Path(args.hyper_root)
    if args.source_root is None:
        args.source_root = str(hyper_root / "HyperSIGMA-main" / "ImageClassification")
    if args.spec_ckpt is None:
        args.spec_ckpt = str(hyper_root / "spec-vit-base-ultra-checkpoint-1599.pth")
    if args.spat_ckpt is None:
        args.spat_ckpt = str(hyper_root / "spat-vit-base-ultra-checkpoint-1599.pth")
    if args.pca_components <= 0:
        args.pca_components = int(spec.get("pca_components", 30))

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    hsi, coords, labels, spec = load_dataset(args.dataset, Path(args.data_root), args.split)
    img = fit_transform_pca(
        hsi,
        coords,
        args.pca_components,
        fit=args.pca_fit,
        seed=args.seed,
        max_fit_samples=args.pca_fit_samples,
        dataset=args.dataset,
    )
    del hsi
    ds = PatchDataset(img, coords, labels, patch=args.img_size, max_samples=args.max_samples)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())
    SpecViT_fusion, SpatViT_fusion_patch = import_official(Path(args.source_root))
    device = torch.device(args.device if torch.cuda.is_available() or not args.device.startswith("cuda") else "cpu")
    out_root = Path(args.out_root)
    prefix = spec["prefix"]
    num_classes = int(labels.max() + 1)

    if args.mode in ("spec", "both"):
        log("[model] build official SpecViT_fusion.SpectralVisionTransformer")
        model = make_spec_model(SpecViT_fusion, args.img_size, args.pca_components, use_ckpt=False)
        load_weights(model, Path(args.spec_ckpt), "spec")
        feats, ys, xys = extract(model, "spec", loader, device, args.spat_pool)
        save_cache(out_root / f"{prefix}_hypersigma_spec_train.pt", feats, ys, xys, args, "spec", spec)
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    if args.mode in ("spat", "both"):
        log("[model] build official SpatViT_fusion_patch.SpatViT")
        model = make_spat_model(SpatViT_fusion_patch, args.img_size, args.pca_components, args.patch_size, num_classes, use_ckpt=False)
        load_weights(model, Path(args.spat_ckpt), "spat")
        feats, ys, xys = extract(model, "spat", loader, device, args.spat_pool)
        save_cache(out_root / f"{prefix}_hypersigma_spat_train.pt", feats, ys, xys, args, "spat", spec)


if __name__ == "__main__":
    main()
