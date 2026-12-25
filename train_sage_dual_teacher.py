from __future__ import annotations

import argparse
import csv
import json
import math
import os
import shutil
from pathlib import Path
from typing import Dict

import torch
import torch.nn.functional as F
import yaml

from datasets import build_loaders
from engine.evaluator_sage import evaluate, key_metrics
from models import SAGEMambaNet
from teachers import TaskAdaptiveTeacherBank, VisualWeaknessBank, task_adaptive_evidence_distill_losses
from utils.config import load_config
from utils.seed import set_seed
from utils.experiment_records import make_class_names, per_class_rows, save_eval_artifacts, to_jsonable


def parse_args():
    p = argparse.ArgumentParser(description='Train the full CERD student.')
    p.add_argument('--config', required=True)
    p.add_argument('--gpu_id')
    p.add_argument('--dataset_root')
    p.add_argument('--save_name', default='full_cerd')
    p.add_argument('--teacher_bank', required=True)
    p.add_argument('--weakness_bank', required=True)
    p.add_argument('--verbose', action='store_true')
    return p.parse_args()


def fmt_metrics(metrics: Dict):
    return ' '.join(f'{k}={float(v):.4f}' for k, v in key_metrics(metrics).items())


def write_json(path: str | Path, payload: Dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        json.dump(to_jsonable(payload), f, ensure_ascii=False, indent=2)


def unpack_batch(batch):
    return (*batch[:4], batch[6])


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.gpu_id is not None:
        cfg['gpu_id'] = str(args.gpu_id)
    if args.dataset_root is not None:
        cfg['dataset_root'] = args.dataset_root
    # Treat cfg['gpu_id'] as the physical GPU id. After CUDA_VISIBLE_DEVICES is set,
    # the selected physical GPU is addressed inside PyTorch as cuda:0.
    os.environ['CUDA_VISIBLE_DEVICES'] = str(cfg.get('gpu_id', '0'))
    set_seed(int(cfg.get('seed', 6)))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')

    train_cfg = cfg['train']

    train_loader, test_loader, _, _, stats = build_loaders(
        cfg['dataset'], cfg['dataset_root'], int(train_cfg['batch_size']),
        int(cfg.get('num_workers', 0)), bool(cfg.get('use_val', False)),
        test_subset=int(cfg.get('test_subset', 0)), subset_seed=int(cfg.get('seed', 6))
    )
    with open('dataset_info.yaml', 'r', encoding='utf-8') as f:
        dataset_info = yaml.safe_load(f)[cfg['dataset']]
    class_names = make_class_names(dataset_info['num_classes'], dataset_info.get('class_names'))
    model = SAGEMambaNet(cfg, dataset_info).to(device)

    task_teacher_bank = TaskAdaptiveTeacherBank(args.teacher_bank)
    visual_weakness_bank = VisualWeaknessBank(args.weakness_bank)
    for name, bank in [('teacher', task_teacher_bank), ('student', visual_weakness_bank)]:
        if bank.num_items() != stats['train_num']:
            raise ValueError(f"{name} bank has {bank.num_items()} entries for {stats['train_num']} training samples")

    params = list(model.parameters())

    lr = float(train_cfg.get('lr', 1e-4))
    optimizer = torch.optim.AdamW(params, lr=lr, weight_decay=float(train_cfg.get('weight_decay', 5e-4)))
    scaler = torch.cuda.amp.GradScaler(enabled=bool(train_cfg.get('amp', False)))
    total_epochs = int(train_cfg.get('epochs', 70))
    lw = train_cfg.get('loss_weights', {})

    lower = cfg['dataset'].lower()
    save_name = args.save_name or 'full_cerd'
    save_root = Path(cfg.get('save_root', f"./outputs/full_model/{cfg['dataset']}/checkpoints"))
    exp_dir = save_root / f"{lower}_{save_name}_seed{cfg.get('seed', 6)}"
    weight_dir = exp_dir / 'weights'
    metric_dir = exp_dir / 'metrics'
    weight_dir.mkdir(parents=True, exist_ok=True)
    metric_dir.mkdir(parents=True, exist_ok=True)
    csv_path = exp_dir / 'epoch_metrics.csv'
    per_class_csv = exp_dir / 'per_class_metrics.csv'
    best_alias_dir = save_root / 'aliases'
    best_alias_dir.mkdir(parents=True, exist_ok=True)
    best_path = best_alias_dir / f"{lower}_{save_name}_best.pt"

    if args.verbose:
        print(f"dataset={cfg['dataset']} train={stats['train_num']} test={stats['test_num']} device={device} params={sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")
        print(f"model=CERD target={train_cfg['task_target_keep']:.2%}")

    meter_names = [
        'loss', 'ce', 'base', 'evidence', 'typed', 'hard', 'protect',
        'budget', 'bdiv', 'bent', 'orth', 'tkd', 'tevi_kd', 'tmargin',
        'trel', 'tkeep', 'tconf', 'tagree', 'tweak',
    ]
    fieldnames = [
        'epoch', 'lr', 'teacher_scale', *meter_names,
        'train_acc', 'oa', 'aa', 'macro_f1', 'kappa', 'score_w',
    ]
    best_score = -1e9
    best_epoch = -1
    best_metrics = None
    patience = 0

    with csv_path.open('w', newline='', encoding='utf-8') as f, per_class_csv.open('w', newline='', encoding='utf-8') as pf:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        pc_writer = None
        for epoch in range(1, total_epochs + 1):
            warmup_epochs = int(train_cfg.get('warmup_epochs', 0))
            min_lr_ratio = float(train_cfg.get('min_lr_ratio', 0.05))
            if warmup_epochs > 0 and epoch <= warmup_epochs:
                lr_scale = epoch / max(1, warmup_epochs)
            else:
                progress = (epoch - warmup_epochs) / max(1, total_epochs - warmup_epochs)
                lr_scale = min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))
            current_lr = lr * lr_scale
            for group in optimizer.param_groups:
                group['lr'] = current_lr
            distill_ramp_epochs = max(1, int(train_cfg.get('distill_ramp_epochs', 2)))
            teacher_scale = min(1.0, epoch / float(distill_ramp_epochs))

            model.train()
            meters = dict.fromkeys([*meter_names, 'correct', 'total'], 0.0)
            model.set_runtime_context(epoch=epoch, total_epochs=total_epochs)
            for batch in train_loader:
                hsi_raw, aux, hsi_pca, gt, sample_id = unpack_batch(batch)
                hsi_raw = hsi_raw.to(device, non_blocking=True)
                hsi_pca = hsi_pca.to(device, non_blocking=True)
                aux = aux.to(device, non_blocking=True)
                gt = gt.to(device, non_blocking=True)
                sample_id = sample_id.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=bool(train_cfg.get('amp', False))):
                    out = model(hsi_raw, aux, hsi_pca, labels=gt, stage='train', phase='stage2')
                    logits = out['logits']
                    ce = F.cross_entropy(logits.float(), gt, label_smoothing=float(train_cfg.get('label_smoothing', cfg.get('model', {}).get('label_smoothing', 0.04))))
                    typed = (out['loss_spec'] + out['loss_spa'] + out['loss_aux']) / 3.0
                    loss = (
                        float(lw.get('cls', 1.0)) * ce +
                        float(lw.get('base', 0.04)) * out['loss_base'] +
                        float(lw.get('evidence', 0.18)) * out['loss_evidence'] +
                        float(lw.get('typed_logits', 0.035)) * typed +
                        float(lw.get('hard_margin', 0.04)) * out.get('loss_hard_margin', logits.sum() * 0.0) +
                        float(lw.get('major_protect', 0.18)) * out.get('loss_major_protect', logits.sum() * 0.0) +
                        float(lw.get('budget_prior', 0.02)) * out.get('loss_budget_prior', logits.sum() * 0.0) +
                        float(lw.get('budget_diversity', 0.03)) * out.get('loss_budget_diversity', logits.sum() * 0.0) +
                        float(lw.get('budget_entropy', 0.005)) * out.get('loss_budget_entropy', logits.sum() * 0.0) +
                        float(lw.get('type_orth', 0.01)) * out.get('loss_type_orthogonal', logits.sum() * 0.0)
                    )
                    pooled = out['pooled_state']
                    tb = task_teacher_bank.get(sample_id, device)
                    wb = visual_weakness_bank.get(sample_id, device)
                    tl = task_adaptive_evidence_distill_losses(
                        student_logits=logits,
                        evidence_logits=out['evidence_logits'],
                        pooled_feat=pooled,
                        teacher_batch=tb,
                        labels=gt,
                        temperature=float(train_cfg.get('task_kd_temperature', 2.0)),
                        teacher_temperature=float(train_cfg.get('task_teacher_temperature', 1.0)),
                        teacher_min_target_prob=float(train_cfg.get('task_teacher_min_target_prob', 0.45)),
                        teacher_min_reliability=float(train_cfg.get('task_teacher_min_reliability', 1e-5)),
                        student_conf_threshold=float(train_cfg.get('task_student_conf', 0.88)),
                        student_margin_threshold=float(train_cfg.get('task_student_margin', 0.80)),
                        target_keep_ratio=float(train_cfg.get('task_target_keep', 0.35)),
                        min_keep_ratio=float(train_cfg.get('task_min_keep', 0.05)),
                        hard_margin=float(train_cfg.get('task_hard_margin', 0.25)),
                        label_power=float(train_cfg.get('task_label_power', 1.0)),
                        margin_power=float(train_cfg.get('task_margin_power', 0.5)),
                        entropy_power=float(train_cfg.get('task_entropy_power', 0.5)),
                        weakness_batch=wb,
                        weakness_boost=float(train_cfg.get('task_weakness_boost', 1.0)),
                    )
                    tkd = tl['kd']
                    tevi_kd = tl['evidence_kd']
                    tmargin = tl['margin']
                    trel = tl['rel']
                    tkeep = tl['keep']
                    tconf = tl['teacher_conf']
                    tagree = tl['teacher_agree']
                    tweak = tl.get('weak_keep', tkeep)
                    task_start_epoch = int(train_cfg.get('task_start_epoch', 1))
                    task_ramp_epochs = max(1, int(train_cfg.get('task_ramp_epochs', 2)))
                    if epoch < task_start_epoch:
                        task_scale = 0.0
                    else:
                        task_scale = min(1.0, (epoch - task_start_epoch + 1) / float(task_ramp_epochs))
                    task_scale = teacher_scale * task_scale
                    loss = loss + task_scale * float(lw.get('task_kd', 0.040)) * tkd
                    loss = loss + task_scale * float(lw.get('task_evidence_kd', 0.025)) * tevi_kd
                    loss = loss + task_scale * float(lw.get('task_margin', 0.030)) * tmargin
                    loss = loss + task_scale * float(lw.get('task_rel', 0.006)) * trel

                if not torch.isfinite(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue
                scaler.scale(loss).backward()
                if float(train_cfg.get('grad_clip', 0.5)) > 0:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(params, float(train_cfg.get('grad_clip', 0.5)))
                scaler.step(optimizer)
                scaler.update()

                bs = gt.numel()
                pred = logits.detach().argmax(dim=1)
                meters['correct'] += float((pred == gt).sum().item())
                meters['total'] += float(bs)
                vals = {
                    'loss': loss, 'ce': ce, 'base': out['loss_base'], 'evidence': out['loss_evidence'], 'typed': typed,
                    'hard': out.get('loss_hard_margin', logits.sum() * 0.0),
                    'protect': out.get('loss_major_protect', logits.sum() * 0.0),
                    'budget': out.get('loss_budget_prior', logits.sum() * 0.0),
                    'bdiv': out.get('loss_budget_diversity', logits.sum() * 0.0),
                    'bent': out.get('loss_budget_entropy', logits.sum() * 0.0),
                    'orth': out.get('loss_type_orthogonal', logits.sum() * 0.0),
                    'tkd': tkd, 'tevi_kd': tevi_kd, 'tmargin': tmargin, 'trel': trel, 'tkeep': tkeep, 'tconf': tconf, 'tagree': tagree, 'tweak': tweak,
                }
                for k, v in vals.items():
                    meters[k] += float(v.detach().float().item()) * bs

            total = max(meters['total'], 1.0)
            ev = evaluate(model, test_loader, device, amp=bool(train_cfg.get('amp', False)), phase='stage2', desc=f'Test {epoch:03d}')
            score_w = 1.50 * float(ev['oa']) + 0.75 * float(ev['aa']) + 0.25 * float(ev.get('macro_f1', 0.0))
            row = {
                'epoch': epoch,
                'lr': current_lr,
                'teacher_scale': teacher_scale,
                **{k: meters[k] / total for k in meter_names},
                'train_acc': meters['correct'] / total,
                'oa': ev['oa'],
                'aa': ev['aa'],
                'macro_f1': ev['macro_f1'],
                'kappa': ev['kappa'],
                'score_w': score_w,
            }
            writer.writerow(row)
            f.flush()
            pc_rows = per_class_rows(ev, cfg['dataset'], epoch, 'test', class_names)
            if pc_writer is None and pc_rows:
                pc_writer = csv.DictWriter(pf, fieldnames=list(pc_rows[0].keys()))
                pc_writer.writeheader()
            if pc_writer is not None:
                pc_writer.writerows(pc_rows)
                pf.flush()
            if args.verbose:
                print(
                    f"epoch={epoch:03d}/{total_epochs:03d} lr={row['lr']:.2e} tscale={row['teacher_scale']:.2f} "
                    f"loss={row['loss']:.4f} ce={row['ce']:.4f} base={row['base']:.4f} evi={row['evidence']:.4f} "
                    f"tkd={row['tkd']:.4f} tevi={row['tevi_kd']:.4f} tm={row['tmargin']:.4f} trel={row['trel']:.4f} tkeep={row['tkeep']:.4f} tconf={row['tconf']:.4f} tagree={row['tagree']:.4f} tweak={row['tweak']:.4f} "
                    f"train_acc={row['train_acc']:.4f} {fmt_metrics(ev)} score_w={row['score_w']:.4f}", flush=True
                )
            else:
                print(
                    f"epoch={epoch:03d}/{total_epochs:03d} "
                    f"OA={float(ev['oa']):.4f} AA={float(ev['aa']):.4f} "
                    f"K={float(ev['kappa']):.4f} F1={float(ev['macro_f1']):.4f}",
                    flush=True,
                )

            ckpt = {
                'model': model.state_dict(),
                'epoch': epoch,
                'metrics': ev,
                'config': cfg,
                'args': vars(args),
            }
            save_eval_artifacts(str(exp_dir), cfg['dataset'], epoch, 'test', ev, class_names)
            if score_w > best_score and torch.isfinite(torch.tensor(score_w)):
                best_score = score_w
                best_epoch = epoch
                best_metrics = ev
                patience = 0
                torch.save(ckpt, weight_dir / f'epoch_{epoch:03d}.pt')
                shutil.copy2(weight_dir / f'epoch_{epoch:03d}.pt', best_path)
                write_json(metric_dir / 'best_metrics.json', {'best_epoch': best_epoch, 'best_score_w': best_score, **ev})
            else:
                patience += 1
            early_stop_patience = int(train_cfg.get('early_stop_patience', 999))
            if patience >= early_stop_patience:
                if args.verbose:
                    print(f"early_stop: no score_w improvement for {early_stop_patience} epochs; best_epoch={best_epoch:03d} best_score_w={best_score:.4f}", flush=True)
                elif best_metrics is not None:
                    print(f"early_stop best_epoch={best_epoch:03d} OA={float(best_metrics['oa']):.4f} AA={float(best_metrics['aa']):.4f} K={float(best_metrics['kappa']):.4f} F1={float(best_metrics['macro_f1']):.4f}", flush=True)
                break

    if args.verbose:
        print(f"best_epoch={best_epoch:03d} best_score_w={best_score:.4f} checkpoint={best_path}")
    elif best_metrics is not None:
        print(f"best_epoch={best_epoch:03d} OA={float(best_metrics['oa']):.4f} AA={float(best_metrics['aa']):.4f} K={float(best_metrics['kappa']):.4f} F1={float(best_metrics['macro_f1']):.4f}")


if __name__ == '__main__':
    main()
