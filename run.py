"""Reproduce the three CERD full models. All paths are local."""
import argparse
import json
from datetime import datetime
import os
from pathlib import Path
import shlex
import subprocess
import sys

import yaml

ROOT = Path(__file__).resolve().parent
DATASETS = ('Houston2013', 'Berlin', 'Augsburg')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', required=True, choices=DATASETS)
    p.add_argument('--stage', default='pipeline',
                   choices=['cache', 'banks', 'train', 'pipeline', 'eval'])
    p.add_argument('--data_root', type=Path, help='Directory of this dataset including .mat files')
    p.add_argument('--pretrained_root', type=Path, default=ROOT/'pretrained/HyperSIGMA')
    p.add_argument('--cache_root', type=Path)
    p.add_argument('--runtime_root', type=Path, default=ROOT/'runtime_cache/unified')
    p.add_argument('--output_root', type=Path, default=ROOT/'outputs')
    p.add_argument('--gpu_id', default='0')
    p.add_argument('--ckpt', type=Path, help='Optional full-model checkpoint for eval')
    p.add_argument('--dry_run', action='store_true')
    a = p.parse_args()
    if not a.gpu_id.isdigit():
        p.error('Select one GPU by index')
    if a.ckpt and a.stage != 'eval':
        p.error('--ckpt is for eval only')
    ds = a.dataset
    low = ds.lower()
    data = (a.data_root or ROOT/'data'/ds).resolve()
    pre = a.pretrained_root.resolve()
    cache = (a.cache_root or pre).resolve()
    out = a.output_root.resolve()/'full'/ds
    cfg = yaml.safe_load((ROOT/'configs'/f'{low}.yaml').read_text(encoding='utf8'))
    if cfg['dataset'] != ds:
        print('Using requested dataset:', ds, 'instead of metadata:', cfg['dataset'])
        cfg['dataset']=ds
    protocol = cfg.pop('preparation')
    d = protocol['dataset']
    stamp=datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    primary=out
    if a.stage=='eval' and not a.ckpt:
        runs=[f.parent for f in [primary/'completed.json',*primary.glob('runs/*/completed.json')] if f.is_file()]
        if runs:
            out=max(runs,key=lambda d:(d/'completed.json').stat().st_mtime_ns)
    if a.stage in ('train','pipeline') and any((out/n).exists() for n in ['checkpoints','config.yaml','completed.json']):
        out=primary/'runs'/stamp
        print('Saving the new run separately:',out)
    cfg.update(dataset_root=str(data), gpu_id=a.gpu_id, save_root=str(out/'checkpoints'))
    bankdir = a.runtime_root.resolve()/low/'k5/banks'
    prefix = low+'_classaware_spatial_oof_k5_'
    teacher = bankdir/(prefix+'dual_teacher.pt')
    student = bankdir/(prefix+'student_uncertainty.pt')
    spec = cache/(low+'_hypersigma_spec_train.pt')
    spat = cache/(low+'_hypersigma_spat_train.pt')
    alias = out/'checkpoints/aliases'/f'{low}_full_cerd_best.pt'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=a.gpu_id,
               PYTHONPATH=str(ROOT)+os.pathsep+os.environ.get('PYTHONPATH',''))

    def require(*paths):
        if not a.dry_run:
            for path in paths:
                if not path.is_file():
                    raise SystemExit(f'Missing input: {path}')

    def write(path, obj):
        if not a.dry_run:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(yaml.safe_dump(obj, sort_keys=False), encoding='utf8')

    def run(script, **opts):
        args = [sys.executable, '-u', str(ROOT/script)]
        for k, v in opts.items():
            args.append('--'+k)
            if v is not True:
                args.append(str(v))
        print('$', shlex.join(args), flush=True)
        if not a.dry_run:
            subprocess.run(args, cwd=ROOT, env=env, check=True)

    print(ds, 'K=5', 'seed=',cfg['seed'],'target=',cfg['train']['task_target_keep'],
          'epochs=',cfg['train']['epochs'],'patience=',cfg['train']['early_stop_patience'],flush=True)
    info = yaml.safe_load((ROOT/'dataset_info.yaml').read_text(encoding='utf8'))[ds]
    if a.stage == 'cache' and spec.is_file() and spat.is_file():
        print('Reusing both feature caches:',cache)
        return
    if a.stage in ('pipeline','banks') and teacher.is_file() and student.is_file():
        print('Reusing both K5 banks:', bankdir)
    need_teacher = not teacher.is_file()
    need_student = not student.is_file()
    if a.stage in ('pipeline','train','eval') or (a.stage=='banks' and (need_teacher or need_student)):
        require(*(data/n for n in info['info']))
    if a.stage=='cache' or (a.stage=='pipeline' and need_teacher):
        missing = [m for m,f in [('spec',spec),('spat',spat)] if not f.is_file()]
        if missing:
            for m in missing:
                require(pre/f'{m}-vit-base-ultra-checkpoint-1599.pth')
            if not a.dry_run and not (pre/'HyperSIGMA-main/ImageClassification/model').is_dir():
                p.error('Missing HyperSIGMA-main/ImageClassification/model in pretrained_root')
            if not a.dry_run:
                cache.mkdir(parents=True,exist_ok=True)
            opts=dict(protocol['cache'],mode='both' if len(missing)==2 else missing[0])
            run('bank_reproduction/hypersigma/extract_hypersigma_cache.py',
                dataset=ds,data_root=data,hyper_root=pre,out_root=cache,**opts)
        else:
            print('Reusing both feature caches:',cache)
        if a.stage == 'cache':
            return
    if a.stage in ('pipeline','banks'):
        if not a.dry_run:
            bankdir.mkdir(parents=True,exist_ok=True)
        if need_teacher:
            require(spec,spat)
            run('tools/verify_input_caches.py',dataset=ds,spec_cache=spec,spat_cache=spat)
            run('tools/train_spatial_foundation_teacher_probe.py',dataset=ds,data_root=data,
                pretrained_root=pre,spec_cache=spec,spat_cache=spat,output=teacher,device='cuda:0',
                oof_folds=5,spatial_block=d['spatial_block'],split_strategy='class_aware',**protocol['teacher_bank'])
        if need_student:
            bank_cfg = bankdir/'student_config.yaml'
            if bank_cfg.exists():
                bank_cfg = bankdir/f'student_config_{stamp}.yaml'
            write(bank_cfg,cfg)
            run('tools/build_student_uncertainty_bank.py',dataset=ds,config=bank_cfg,data_root=data,
                output=student,gpu_id=a.gpu_id,folds=5,seed=cfg['seed'],spatial_block=d['spatial_block'],
                conf_threshold=d['conf_threshold'],margin_threshold=d['margin_threshold'],
                split_strategy='class_aware',use_hard_pairs=True,**protocol['student_bank'])
    if a.stage == 'eval':
        ckpt = a.ckpt.resolve() if a.ckpt else alias
        require(ckpt)
        dest=out/'evaluation'
        if dest.exists():
            dest=out/f'evaluation_{stamp}'
        config=out/'config.yaml'
        run('evaluate.py',config=config if config.exists() and not a.ckpt else ROOT/'configs'/f'{low}.yaml',
            ckpt=ckpt,dataset_root=data,gpu_id=a.gpu_id,output_dir=dest)
        return

    require(teacher,student)
    run('tools/verify_kfold_banks.py',dataset=ds,k=5,teacher_bank=teacher,student_bank=student,
        teacher_seed=protocol['teacher_bank']['seed'],student_seed=cfg['seed'],spatial_block=d['spatial_block'],
        student_epochs=protocol['student_bank']['epochs'],student_conf=d['conf_threshold'],
        student_margin=d['margin_threshold'],output=out/(f'verification_{stamp}.json' if (out/'verification.json').exists() else 'verification.json'))
    if a.stage == 'banks':
        return
    write(out/'config.yaml',cfg)
    run('train_sage_dual_teacher.py',config=out/'config.yaml',dataset_root=data,gpu_id=a.gpu_id,
        save_name='full_cerd',teacher_bank=teacher,
        weakness_bank=student,verbose=True)
    if not a.dry_run:
        metrics = out/'checkpoints'/f"{low}_full_cerd_seed{cfg['seed']}"/'metrics/best_metrics.json'
        require(alias,metrics)
        best = json.loads(metrics.read_text(encoding='utf8'))
        print('Best epoch:',best['best_epoch'],{k:round(100*best[k],4) for k in ('oa','aa','macro_f1','kappa')})
        (out/'completed.json').write_text(json.dumps({'checkpoint':str(alias),'metrics':str(metrics)}),encoding='utf8')
        print('Checkpoint:',alias)


if __name__ == '__main__':
    main()
