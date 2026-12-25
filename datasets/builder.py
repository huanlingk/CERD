import os
import yaml
import numpy as np
import torch
from torch.utils import data
from scipy.io import loadmat
from sklearn.decomposition import PCA
from .transforms import random_flip


def safe_scale(x, eps=1e-6, clip_value=8.0):
    x = x.astype(np.float32, copy=False)
    mean = np.mean(x, axis=0, keepdims=True)
    std = np.std(x, axis=0, keepdims=True)
    std = np.where(std < eps, 1.0, std)
    x = (x - mean) / std
    x = np.clip(x, -clip_value, clip_value)
    x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
    return x.astype(np.float32, copy=False)

def _covariance_eigh_pca_compat(x, num_components):
    """Compute whitened PCA using the covariance eigendecomposition."""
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

    vt = eigenvectors.T
    max_abs_rows = np.argmax(np.abs(vt), axis=1)
    signs = np.sign(vt[np.arange(vt.shape[0]), max_abs_rows])
    signs[signs == 0] = 1.0
    vt *= signs[:, np.newaxis]

    components = np.array(vt[:num_components, :], copy=True)
    explained_variance = np.array(eigenvalues[:num_components], copy=True)

    transformed = x @ components.T
    transformed -= np.reshape(mean_, (1, -1)) @ components.T

    scale = np.sqrt(explained_variance)
    min_scale = np.finfo(scale.dtype).eps
    scale[scale < min_scale] = min_scale
    transformed /= scale
    return transformed


def apply_pca(hsi, num_components, dataset):
    hsi = hsi.astype(np.float32, copy=False)
    new_x = np.reshape(hsi, (-1, hsi.shape[2]))

    if dataset == 'Houston2013':
        new_x = _covariance_eigh_pca_compat(new_x, num_components)
    else:
        pca = PCA(
            n_components=num_components,
            whiten=True,
            random_state=0,
            svd_solver='randomized',
        )
        new_x = pca.fit_transform(new_x)

    new_x = np.reshape(
        new_x,
        (hsi.shape[0], hsi.shape[1], num_components),
    ).astype(np.float32)
    return new_x


class HXDataset(data.Dataset):
    def __init__(self, hsi, xdata, hsi_pca, index, gt, window_size, category=None):
        modes = ['symmetric', 'reflect']
        self.pad = window_size // 2
        self.window_size = window_size
        self.category = category

        self.hsi = np.pad(hsi, ((self.pad, self.pad), (self.pad, self.pad), (0, 0)), mode=modes[window_size % 2])
        self.hsi_pca = np.pad(hsi_pca, ((self.pad, self.pad), (self.pad, self.pad), (0, 0)), mode=modes[window_size % 2])
        if len(xdata.shape) == 2:
            self.xdata = np.pad(xdata, ((self.pad, self.pad), (self.pad, self.pad)), mode=modes[window_size % 2])
        else:
            self.xdata = np.pad(xdata, ((self.pad, self.pad), (self.pad, self.pad), (0, 0)), mode=modes[window_size % 2])
        self.pos = index
        self.gt = gt

    def __getitem__(self, index):
        h, w = self.pos[index, :]
        hsi = self.hsi[h:h+self.window_size, w:w+self.window_size].astype(np.float32)
        hsi_pca = self.hsi_pca[h:h+self.window_size, w:w+self.window_size].astype(np.float32)
        xdata = self.xdata[h:h+self.window_size, w:w+self.window_size].astype(np.float32)

        hsi = torch.from_numpy(hsi.transpose(2, 0, 1)).float()
        if xdata.ndim == 2:
            xdata = torch.from_numpy(xdata[None, ...]).float()
        else:
            xdata = torch.from_numpy(xdata.transpose(2, 0, 1)).float()
        hsi_pca = torch.from_numpy(hsi_pca.transpose(2, 0, 1)).float()
        if self.category == 'train':
            hsi, xdata, hsi_pca = random_flip(hsi, xdata, hsi_pca)
        gt = torch.tensor(self.gt[h, w] - 1).long()
        sample_id = torch.tensor(index).long()
        return hsi, xdata, hsi_pca, gt, h, w, sample_id

    def __len__(self):
        return self.pos.shape[0]


def build_loaders(dataset, dataset_root, batch_size, num_workers=0, use_val=False, pin_memory=True, test_subset=0, subset_seed=0):
    with open('dataset_info.yaml', 'r') as f:
        info = yaml.safe_load(f)[dataset]

    window_size = info['window_size']
    root = dataset_root
    if not os.path.isdir(root):
        raise FileNotFoundError(f'dataset_root not found: {root}')

    hsi_path = os.path.join(root, info['info'][1])
    x_path = os.path.join(root, info['info'][3])
    gt_path = os.path.join(root, info['info'][0])
    index_path = os.path.join(root, info['info'][2])

    hsi = loadmat(hsi_path)[info['keys'][0]].astype(np.float32)
    xdata = loadmat(x_path)[info['keys'][1]].astype(np.float32)
    gt = loadmat(gt_path)[info['keys'][2]]
    index_mat = loadmat(index_path)
    train_index = index_mat[info['keys'][3]]
    test_index = index_mat[info['keys'][4]]
    trntst_index = np.concatenate((train_index, test_index), axis=0)
    all_index = index_mat[info['keys'][5]]

    rng = np.random.RandomState(int(subset_seed))
    random_indices = rng.choice(test_index.shape[0], size=max(1, test_index.shape[0] // 2), replace=False)
    val_index = test_index[random_indices]
    eval_index = val_index if use_val else test_index
    if int(test_subset) > 0 and eval_index.shape[0] > int(test_subset):
        sub_idx = rng.choice(eval_index.shape[0], size=int(test_subset), replace=False)
        eval_index = eval_index[sub_idx]

    hsi_pca = apply_pca(hsi, info['pca_num'], dataset)
    hsi_pca_all = safe_scale(hsi_pca.reshape(np.prod(hsi_pca.shape[:2]), hsi_pca.shape[2]))
    hsi_pca = hsi_pca_all.reshape(hsi_pca.shape[0], hsi_pca.shape[1], hsi_pca.shape[2]).astype(np.float32)

    if len(xdata.shape) == 2:
        xdata_all = safe_scale(xdata.reshape(np.prod(xdata.shape[:2]), 1))
        xdata = xdata_all.reshape(xdata.shape[0], xdata.shape[1]).astype(np.float32)
    else:
        xdata_all = safe_scale(xdata.reshape(np.prod(xdata.shape[:2]), xdata.shape[2]))
        xdata = xdata_all.reshape(xdata.shape[0], xdata.shape[1], xdata.shape[2]).astype(np.float32)

    train_set = HXDataset(hsi, xdata, hsi_pca, train_index, gt, window_size, category='train')
    test_set = HXDataset(hsi, xdata, hsi_pca, eval_index, gt, window_size, category='test')
    all_set = HXDataset(hsi, xdata, hsi_pca, all_index, gt, window_size, category='all')
    trntst_set = HXDataset(hsi, xdata, hsi_pca, trntst_index, gt, window_size, category='trntst')

    train_loader = data.DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=pin_memory, drop_last=True)
    test_loader = data.DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory, drop_last=False)
    all_loader = data.DataLoader(all_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory, drop_last=False)
    trntst_loader = data.DataLoader(trntst_set, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=pin_memory, drop_last=False)

    stats = {
        'train_num': train_index.shape[0],
        'test_num': test_index.shape[0],
        'eval_num': eval_index.shape[0],
        'trntst_num': trntst_index.shape[0],
        'all_num': all_index.shape[0],
        'num_classes': info['num_classes'],
        'window_size': window_size,
        'pca_num': info['pca_num'],
        'sar_channels': info['slar_channel_num'],
        'hsi_channels': info['hsi_channel_num'],
    }
    return train_loader, test_loader, trntst_loader, all_loader, stats
