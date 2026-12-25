import json
import logging
import os
from datetime import datetime


def prepare_experiment(save_root, dataset, seed, save_name):
    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = f'{dataset}_seed{seed}_{save_name}_{ts}'
    exp_dir = os.path.join(save_root, exp_name)
    os.makedirs(exp_dir, exist_ok=True)
    weight_dir = os.path.join(exp_dir, 'weights')
    os.makedirs(weight_dir, exist_ok=True)
    return exp_name, exp_dir, os.path.join(exp_dir, 'train.log'), weight_dir


def build_logger(log_path, console=False):
    logger = logging.getLogger(log_path)
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    fmt = logging.Formatter('%(asctime)s | %(message)s')
    fh = logging.FileHandler(log_path)
    fh.setFormatter(fmt)
    logger.addHandler(fh)
    if console:
        sh = logging.StreamHandler()
        sh.setFormatter(fmt)
        logger.addHandler(sh)
    return logger


def dump_json(logger, payload):
    logger.info(json.dumps(payload, ensure_ascii=False))
