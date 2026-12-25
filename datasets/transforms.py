import random
import torch


def random_flip(hsi, xdata, hsi_pca):
    if random.random() < 0.5:
        hsi = torch.flip(hsi, dims=[1])
        xdata = torch.flip(xdata, dims=[1])
        hsi_pca = torch.flip(hsi_pca, dims=[1])
    if random.random() < 0.5:
        hsi = torch.flip(hsi, dims=[2])
        xdata = torch.flip(xdata, dims=[2])
        hsi_pca = torch.flip(hsi_pca, dims=[2])
    return hsi, xdata, hsi_pca
