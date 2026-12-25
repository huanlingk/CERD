#!/usr/bin/env python3
"""Check sample alignment and report bank metadata."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import torch


def scalar(v):
    if isinstance(v, torch.Tensor) and v.numel() == 1:
        return v.item()
    return v


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", required=True)
    p.add_argument("--k", required=True, type=int, choices=[5])
    p.add_argument("--teacher_bank", required=True)
    p.add_argument("--student_bank", required=True)
    p.add_argument("--teacher_seed", required=True, type=int)
    p.add_argument("--student_seed", required=True, type=int)
    p.add_argument("--spatial_block", required=True, type=int)
    p.add_argument("--student_epochs", required=True, type=int)
    p.add_argument("--student_conf", required=True, type=float)
    p.add_argument("--student_margin", required=True, type=float)
    p.add_argument("--output", required=True)
    a = p.parse_args()

    t = torch.load(a.teacher_bank, map_location="cpu")
    s = torch.load(a.student_bank, map_location="cpu")
    errors: list[str] = []
    notes = []

    def expect(name, got, want):
        got = scalar(got)
        if isinstance(want, float):
            ok = got is not None and abs(float(got) - want) <= 1e-8
        else:
            ok = got == want
        if not ok:
            notes.append(f"{name}: got={got!r}, expected={want!r}")

    expect("teacher.dataset", t.get("dataset"), a.dataset)
    expect("teacher.is_oof", t.get("is_oof"), True)
    expect("teacher.oof_folds", t.get("oof_folds"), a.k)
    expect("teacher.spatial_block", t.get("spatial_block"), a.spatial_block)
    expect("teacher.split_strategy", t.get("split_strategy"), "class_aware")
    pc = t.get("probe_config", {}) or {}
    expect("teacher.seed", pc.get("seed"), a.teacher_seed)

    expect("student.dataset", s.get("dataset"), a.dataset)
    expect("student.folds", s.get("folds"), a.k)
    expect("student.spatial_block", s.get("spatial_block"), a.spatial_block)
    expect("student.split_strategy", s.get("split_strategy"), "class_aware")
    expect("student.seed", s.get("seed"), a.student_seed)
    expect("student.epochs_per_fold", s.get("epochs_per_fold"), a.student_epochs)
    expect("student.conf_threshold", s.get("conf_threshold"), a.student_conf)
    expect("student.margin_threshold", s.get("margin_threshold"), a.student_margin)

    tlabels = t.get("labels")
    slabels = s.get("labels")
    if not isinstance(tlabels, torch.Tensor) or not isinstance(slabels, torch.Tensor):
        errors.append("labels tensor missing from one or both banks")
    else:
        if tlabels.shape != slabels.shape:
            errors.append(f"label shape mismatch: teacher={tuple(tlabels.shape)}, student={tuple(slabels.shape)}")
        elif not torch.equal(tlabels.long(), slabels.long()):
            errors.append("teacher/student label tensors differ; sample order is not aligned")

    spec = t.get("spec_logits")
    spat = t.get("spat_logits")
    slog = s.get("visual_logits")
    n = int(tlabels.numel()) if isinstance(tlabels, torch.Tensor) else None
    for name, x in (("teacher.spec_logits", spec), ("teacher.spat_logits", spat), ("student.visual_logits", slog)):
        if not isinstance(x, torch.Tensor):
            errors.append(f"{name} missing")
        elif n is not None and int(x.shape[0]) != n:
            errors.append(f"{name} N={int(x.shape[0])}, expected {n}")

    report = {
        "status": "PASS" if not errors else "FAIL",
        "dataset": a.dataset,
        "k": a.k,
        "teacher_bank": str(Path(a.teacher_bank).resolve()),
        "student_bank": str(Path(a.student_bank).resolve()),
        "teacher_seed": a.teacher_seed,
        "student_seed": a.student_seed,
        "spatial_block": a.spatial_block,
        "num_items": n,
        "teacher_dual_oof_oa": scalar(t.get("dual_train_acc")),
        "student_oof_oa": scalar(s.get("visual_oof_train_acc")),
        "student_weak_ratio": scalar(s.get("weak_ratio")),
        "errors": errors,
        "metadata_notes": notes,
    }
    out = Path(a.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    if errors:
        raise ValueError("Missing bank tensors or incompatible sample alignment: " + str(errors))


if __name__ == "__main__":
    main()
