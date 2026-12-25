#!/usr/bin/env python3
"""Check feature tensors and sample alignment across both caches."""
from __future__ import annotations
import argparse
import hashlib
from pathlib import Path
import torch

def tensor_sha(x: torch.Tensor) -> str:
    x = x.detach().cpu().contiguous()
    return hashlib.sha256(x.numpy().tobytes()).hexdigest()


def load_and_check(path: str, dataset: str, mode: str):
    p = Path(path)
    d = torch.load(p, map_location="cpu")
    errors = []
    if d.get("dataset") != dataset:
        errors.append(f"dataset={d.get('dataset')!r}, expected {dataset!r}")
    if d.get("mode") not in (None, mode):
        errors.append(f"mode={d.get('mode')!r}, expected {mode!r}")
    f = d.get("features")
    y = d.get("labels")
    c = d.get("coords")
    if not isinstance(f, torch.Tensor):
        errors.append("features tensor missing")
    if not isinstance(y, torch.Tensor):
        errors.append("labels tensor missing")
    if not isinstance(c, torch.Tensor):
        errors.append("coords tensor missing")
    if isinstance(f, torch.Tensor) and isinstance(y, torch.Tensor) and f.shape[0] != y.shape[0]:
        errors.append(f"feature/label N mismatch: {f.shape[0]} vs {y.shape[0]}")
    if isinstance(f, torch.Tensor) and isinstance(c, torch.Tensor) and f.shape[0] != c.shape[0]:
        errors.append(f"feature/coord N mismatch: {f.shape[0]} vs {c.shape[0]}")

    sha = tensor_sha(f) if isinstance(f, torch.Tensor) else None
    return d, sha, errors


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True, choices=["Berlin", "Augsburg", "Houston2013"])
    p.add_argument("--spec_cache", required=True)
    p.add_argument("--spat_cache", required=True)
    a = p.parse_args()

    spec, spec_sha, e1 = load_and_check(a.spec_cache, a.dataset, "spec")
    spat, spat_sha, e2 = load_and_check(a.spat_cache, a.dataset, "spat")
    errors = e1 + e2

    sy, sc = spec.get("labels"), spec.get("coords")
    py, pc = spat.get("labels"), spat.get("coords")
    if isinstance(sy, torch.Tensor) and isinstance(py, torch.Tensor) and not torch.equal(sy, py):
        errors.append("spec/spat labels differ")
    if isinstance(sc, torch.Tensor) and isinstance(pc, torch.Tensor) and not torch.equal(sc, pc):
        errors.append("spec/spat coords differ")

    print(f"[cache-check] dataset={a.dataset}")
    print(f"[cache-check] spec={a.spec_cache}")
    print(f"[cache-check] spec_features_sha256={spec_sha}")
    print(f"[cache-check] spat={a.spat_cache}")
    print(f"[cache-check] spat_features_sha256={spat_sha}")
    if errors:
        for x in errors:
            print(f"[cache-check] {x}")
        if any("labels differ" in x or "coords differ" in x or "N mismatch" in x or "tensor missing" in x for x in errors):
            raise ValueError("Feature arrays or sample indices are missing or misaligned")
        print("[cache-check] Reference metadata differs. Using supplied cache.")
        return
    print("[cache-check] PASS")


if __name__ == "__main__":
    main()
