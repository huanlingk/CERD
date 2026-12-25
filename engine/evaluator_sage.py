from __future__ import annotations

import sys

import numpy as np
import torch
from tqdm.auto import tqdm

from .metrics import compute_metrics


KEY_METRICS = ("oa", "aa", "macro_f1", "kappa")


def key_metrics(metrics):
    return {k: float(metrics[k]) for k in KEY_METRICS if k in metrics}


@torch.no_grad()
def evaluate(model, loader, device, amp=False, phase='stage2', desc='Test'):
    model.eval()
    ys, ps = [], []
    pbar = tqdm(loader, desc=desc, dynamic_ncols=True, leave=False, disable=not sys.stderr.isatty())
    for batch in pbar:
        hsi_raw, aux, hsi_pca, gt = batch[:4]
        hsi_raw = hsi_raw.to(device, non_blocking=True)
        hsi_pca = hsi_pca.to(device, non_blocking=True)
        aux = aux.to(device, non_blocking=True)
        gt = gt.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=bool(amp)):
            out = model(hsi_raw, aux, hsi_pca, stage='eval', phase=phase)
            logits = out['logits']
        pred = logits.argmax(dim=1)
        ys.append(gt.cpu().numpy())
        ps.append(pred.cpu().numpy())
    return compute_metrics(np.concatenate(ys), np.concatenate(ps), model.num_classes)
