from __future__ import annotations

import argparse
import os
import yaml
import torch
from datetime import datetime

from datasets import build_loaders
from engine.evaluator_sage import key_metrics
from models import SAGEMambaNet
from utils.config import load_config
from utils.checkpoint import load_checkpoint
from utils.logger import build_logger
from utils.experiment_records import (
    flatten_eval_metrics, log_metric_json, make_class_names,
    per_class_rows, write_csv, write_json, save_confusion_matrix,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--gpu_id', default=None)
    p.add_argument('--dataset_root', default=None)
    p.add_argument('--output_dir', default=None, help='Directory for clean evaluation logs and CSV artifacts.')
    return p.parse_args()


def fmt_metrics(metrics):
    return ' '.join(f'{k}={float(v):.4f}' for k, v in key_metrics(metrics).items())


def main():
    args = parse_args()
    cfg = load_config(args.config)
    if args.gpu_id is not None:
        cfg['gpu_id'] = str(args.gpu_id)
    if args.dataset_root is not None:
        cfg['dataset_root'] = args.dataset_root
    os.environ.setdefault('CUDA_VISIBLE_DEVICES', str(cfg.get('gpu_id', '0')))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    train_cfg = cfg['train']
    _, test_loader, _, _, _ = build_loaders(
        cfg['dataset'], cfg['dataset_root'], int(train_cfg['batch_size']),
        int(cfg.get('num_workers', 0)), bool(cfg.get('use_val', False))
    )
    with open('dataset_info.yaml', 'r') as f:
        dataset_info = yaml.safe_load(f)[cfg['dataset']]
    class_names = make_class_names(dataset_info['num_classes'], dataset_info.get('class_names'))
    model = SAGEMambaNet(cfg, dataset_info).to(device)
    ckpt = load_checkpoint(model, args.ckpt, strict=True, map_location=device)
    import numpy as np
    from PIL import Image
    from engine.metrics import compute_metrics
    model.eval()
    labels = np.zeros((dataset_info['image_h'], dataset_info['image_w']), dtype=np.uint8)
    ys, ps = [], []
    with torch.no_grad():
        for hsi, aux, pca, gt, row, col, _ in test_loader:
            with torch.cuda.amp.autocast(enabled=bool(train_cfg.get('amp', False))):
                logits = model(hsi.to(device), aux.to(device), pca.to(device), stage='eval', phase='stage2')['logits']
            pred = logits.argmax(dim=1).cpu().numpy()
            labels[row.numpy(),col.numpy()] = pred + 1
            ys.append(gt.numpy())
            ps.append(pred)
    ev = compute_metrics(np.concatenate(ys), np.concatenate(ps), model.num_classes)
    epoch = int(ckpt.get('epoch', -1))
    line = f"epoch={epoch:03d} {fmt_metrics(ev)}"
    print(line)
    out_dir = args.output_dir or os.path.join('outputs', 'full_model', cfg['dataset'], 'evaluation', datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out_dir, exist_ok=True)
    palette = np.array([[0,0,0],[176,47,95],[10,254,255],[255,0,255],[159,32,240],
        [127,255,213],[0,139,138],[4,205,0],[101,174,255],[255,255,0],[255,0,0],
        [215,191,216],[254,127,80],[160,81,45],[192,192,192],[218,112,214]],dtype=np.uint8)
    np.save(os.path.join(out_dir, 'prediction_labels.npy'), labels)
    Image.fromarray(palette[labels]).save(os.path.join(out_dir, 'prediction_test.png'))
    logger = build_logger(os.path.join(out_dir, 'eval.log'))
    logger.info(line)
    record = {'dataset': cfg['dataset'], 'phase': 'external_eval', 'epoch': epoch, **flatten_eval_metrics(ev, prefix='test')}
    write_json(os.path.join(out_dir, 'eval_metrics.json'), ev)
    write_csv(os.path.join(out_dir, 'eval_summary.csv'), [record])
    write_csv(os.path.join(out_dir, 'per_class_metrics.csv'), per_class_rows(ev, cfg['dataset'], epoch, 'external_eval', class_names))
    save_confusion_matrix(os.path.join(out_dir, 'confusion_matrix.csv'), ev, class_names)
    log_metric_json(logger, 'eval_metrics', record)
    log_metric_json(logger, 'per_class_metrics', {
        'dataset': cfg['dataset'],
        'phase': 'external_eval',
        'epoch': epoch,
        'classes': per_class_rows(ev, cfg['dataset'], epoch, 'external_eval', class_names),
    })
    print(f"metrics_dir={out_dir}")


if __name__ == '__main__':
    main()
