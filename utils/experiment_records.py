from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, Iterable, List, Optional

import numpy as np


def _safe_float(value: Any) -> Any:
    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def to_jsonable(payload: Dict[str, Any]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for k, v in payload.items():
        if isinstance(v, dict):
            out[k] = to_jsonable(v)
        elif isinstance(v, list):
            out[k] = [_safe_float(x) if not isinstance(x, dict) else to_jsonable(x) for x in v]
        else:
            out[k] = _safe_float(v)
    return out


def make_class_names(num_classes: int, class_names: Optional[Iterable[str]] = None) -> List[str]:
    names = list(class_names or [])
    if len(names) != int(num_classes):
        names = [f"class_{i + 1:02d}" for i in range(int(num_classes))]
    return names


def append_csv(path: str, row: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    row = to_jsonable(row)
    exists = os.path.isfile(path)
    with open(path, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row.keys()))
        if not exists:
            writer.writeheader()
        writer.writerow(row)


def write_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        with open(path, "w", encoding="utf-8") as f:
            f.write("")
        return
    keys = list(rows[0].keys())
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(to_jsonable(row))


def write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(to_jsonable(payload), f, ensure_ascii=False, indent=2)


def metric_value(metrics: Dict[str, Any], key: str, default: float = 0.0) -> float:
    value = metrics.get(key, default)
    if isinstance(value, (np.floating, np.integer)):
        return float(value)
    return float(value)


def flatten_eval_metrics(metrics: Dict[str, Any], prefix: str = "eval") -> Dict[str, Any]:
    return {
        f"{prefix}_oa": metric_value(metrics, "oa"),
        f"{prefix}_aa": metric_value(metrics, "aa"),
        f"{prefix}_macro_f1": metric_value(metrics, "macro_f1"),
        f"{prefix}_kappa": metric_value(metrics, "kappa"),
    }


def log_metric_json(logger, record_type: str, payload: Dict[str, Any]) -> None:
    if logger is None:
        return
    record = {"type": record_type, **to_jsonable(payload)}
    logger.info(json.dumps(record, ensure_ascii=False, sort_keys=True))


def per_class_rows(metrics: Dict[str, Any], dataset: str, epoch: int, phase: str, class_names: List[str]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    per_class = metrics.get("per_class", [])
    for item in per_class:
        idx = int(item["class_index"])
        rows.append({
            "dataset": dataset,
            "phase": phase,
            "epoch": int(epoch),
            "class_index": idx,
            "class_id": idx + 1,
            "class_name": class_names[idx] if idx < len(class_names) else f"class_{idx + 1:02d}",
            "accuracy": float(item.get("accuracy", 0.0)),
            "precision": float(item.get("precision", 0.0)),
            "recall": float(item.get("recall", 0.0)),
            "f1": float(item.get("f1", 0.0)),
            "support": int(item.get("support", 0)),
            "predicted": int(item.get("predicted", 0)),
        })
    return rows


def append_per_class_csv(path: str, rows: List[Dict[str, Any]]) -> None:
    for row in rows:
        append_csv(path, row)


def save_confusion_matrix(path: str, metrics: Dict[str, Any], class_names: List[str]) -> None:
    cm = metrics.get("cm", None)
    if cm is None:
        return
    cm = np.asarray(cm)
    rows: List[Dict[str, Any]] = []
    for i in range(cm.shape[0]):
        row: Dict[str, Any] = {
            "true_class_index": i,
            "true_class_id": i + 1,
            "true_class_name": class_names[i] if i < len(class_names) else f"class_{i + 1:02d}",
        }
        for j in range(cm.shape[1]):
            name = class_names[j] if j < len(class_names) else f"class_{j + 1:02d}"
            row[f"pred_{j + 1:02d}_{name}"] = int(cm[i, j])
        rows.append(row)
    write_csv(path, rows)


def save_eval_artifacts(exp_dir: str, dataset: str, epoch: int, phase: str, metrics: Dict[str, Any], class_names: List[str]) -> None:
    artifact_dir = os.path.join(exp_dir, "metrics")
    os.makedirs(artifact_dir, exist_ok=True)
    safe_phase = phase.replace(" ", "_").lower()
    write_json(os.path.join(artifact_dir, f"{safe_phase}_epoch_{epoch:03d}_metrics.json"), metrics)
    write_csv(
        os.path.join(artifact_dir, f"{safe_phase}_epoch_{epoch:03d}_per_class.csv"),
        per_class_rows(metrics, dataset=dataset, epoch=epoch, phase=phase, class_names=class_names),
    )
    save_confusion_matrix(
        os.path.join(artifact_dir, f"{safe_phase}_epoch_{epoch:03d}_confusion_matrix.csv"),
        metrics,
        class_names,
    )
