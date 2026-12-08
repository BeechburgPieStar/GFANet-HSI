# -*- coding: utf-8 -*-
"""Hyperspectral datasets and patch sampling."""
import os

import numpy as np
import torch
import torch.utils.data

from utils_HSI import open_file

DATASETS_CONFIG = {
    'Houston13': {
        'img': 'Houston13.mat',
        'gt': 'Houston13_7gt.mat',
        'transpose': True,
        'rgb_bands': [13, 20, 33],
        'label_values': [
            'grass healthy', 'grass stressed', 'trees',
            'water', 'residential buildings',
            'non-residential buildings', 'road',
        ],
    },
    'Houston18': {
        'img': 'Houston18.mat',
        'gt': 'Houston18_7gt.mat',
        'transpose': True,
        'rgb_bands': [13, 20, 33],
        'label_values': [
            'grass healthy', 'grass stressed', 'trees',
            'water', 'residential buildings',
            'non-residential buildings', 'road',
        ],
    },
    'paviaU': {
        'img': 'paviaU.mat',
        'gt': 'paviaU_7gt.mat',
        'transpose': False,
        'rgb_bands': [20, 30, 30],
        'label_values': [
            'tree', 'asphalt', 'brick',
            'bitumen', 'shadow', 'meadow', 'bare soil',
        ],
    },
    'paviaC': {
        'img': 'paviaC.mat',
        'gt': 'paviaC_7gt.mat',
        'transpose': False,
        'rgb_bands': [20, 30, 30],
        'label_values': [
            'tree', 'asphalt', 'brick',
            'bitumen', 'shadow', 'meadow', 'bare soil',
        ],
    },
}


def get_dataset(dataset_name, target_folder="./", datasets=DATASETS_CONFIG):
    """Return image (H, W, B), labels, class names, ignored labels, RGB bands and palette."""
    if dataset_name not in datasets:
        raise ValueError(f"Unknown dataset: {dataset_name}")

    cfg = datasets[dataset_name]
    img = np.asarray(open_file(os.path.join(target_folder, cfg['img']))['ori_data'])
    if cfg['transpose']:
        img = img.transpose(1, 2, 0)
    gt = np.asarray(open_file(os.path.join(target_folder, cfg['gt']))['map'])
    rgb_bands = cfg['rgb_bands']
    label_values = cfg['label_values']
    ignored_labels = [0]
    palette = None

    # Exclude pixels containing NaN.
    nan_mask = np.isnan(img.sum(axis=-1))
    img[nan_mask] = 0
    gt[nan_mask] = 0

    # Scale globally, then normalize each pixel spectrum.
    img = np.asarray(img, dtype='float32')
    m, n, d = img.shape
    img = img.reshape((m * n, -1))
    img = img / img.max()
    img_temp = np.sqrt(np.asarray((img ** 2).sum(1)))
    img_temp = np.expand_dims(img_temp, axis=1).repeat(d, axis=1)
    img_temp[img_temp == 0] = 1
    img = (img / img_temp).reshape((m, n, -1))

    return img, gt, label_values, ignored_labels, rgb_bands, palette


class HyperX(torch.utils.data.Dataset):
    """Patch dataset for a hyperspectral scene."""

    def __init__(self, data, gt, transform=None, **hyperparams):
        """Build patches from data (H, W, B) and labels (H, W)."""
        super().__init__()
        self.transform = transform
        self.data = data
        self.label = gt
        self.patch_size = hyperparams['patch_size']
        self.ignored_labels = set(hyperparams['ignored_labels'])
        self.flip_augmentation = hyperparams['flip_augmentation']
        self.radiation_augmentation = hyperparams['radiation_augmentation']
        self.mixture_augmentation = hyperparams['mixture_augmentation']
        self.center_pixel = hyperparams['center_pixel']
        supervision = hyperparams['supervision']
        if supervision == 'full':
            mask = np.ones_like(gt)
            for label in self.ignored_labels:
                mask[gt == label] = 0
        elif supervision == 'semi':
            mask = np.ones_like(gt)
        else:
            raise ValueError(f"Unknown supervision mode: {supervision}")

        x_pos, y_pos = np.nonzero(mask)
        p = self.patch_size // 2
        self.indices = np.array([
            (x, y) for x, y in zip(x_pos, y_pos)
            if p < x < data.shape[0] - p and p < y < data.shape[1] - p
        ])
        self.labels = [self.label[x, y] for x, y in self.indices]

        state = np.random.get_state()
        np.random.shuffle(self.indices)
        np.random.set_state(state)
        np.random.shuffle(self.labels)

    @staticmethod
    def flip(*arrays):
        horizontal = np.random.random() > 0.5
        vertical = np.random.random() > 0.5
        if horizontal:
            arrays = [np.fliplr(arr) for arr in arrays]
        if vertical:
            arrays = [np.flipud(arr) for arr in arrays]
        return arrays

    @staticmethod
    def radiation_noise(data, alpha_range=(0.9, 1.1), beta=1 / 25):
        alpha = np.random.uniform(*alpha_range)
        noise = np.random.normal(loc=0.0, scale=1.0, size=data.shape)
        return alpha * data + beta * noise

    def mixture_noise(self, data, label, beta=1 / 25):
        alpha1, alpha2 = np.random.uniform(0.01, 1.0, size=2)
        noise = np.random.normal(loc=0.0, scale=1.0, size=data.shape)
        data2 = np.zeros_like(data)
        for idx, value in np.ndenumerate(label):
            if value not in self.ignored_labels:
                l_indices = np.nonzero(self.labels == value)[0]
                l_indice = np.random.choice(l_indices)
                x, y = self.indices[l_indice]
                data2[idx] = self.data[x, y]
        return (alpha1 * data + alpha2 * data2) / (alpha1 + alpha2) + beta * noise

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        x, y = self.indices[i]
        x1, y1 = x - self.patch_size // 2, y - self.patch_size // 2
        x2, y2 = x1 + self.patch_size, y1 + self.patch_size

        data = self.data[x1:x2, y1:y2]
        label = self.label[x1:x2, y1:y2]

        if self.flip_augmentation and self.patch_size > 1 and np.random.random() < 0.5:
            data, label = self.flip(data, label)
        if self.radiation_augmentation and np.random.random() < 0.5:
            data = self.radiation_noise(data)
        if self.mixture_augmentation and np.random.random() < 0.5:
            data = self.mixture_noise(data, label)

        # Copy flipped views to avoid negative strides in PyTorch.
        data = np.asarray(np.copy(data).transpose((2, 0, 1)), dtype='float32')
        label = np.asarray(np.copy(label), dtype='int64')

        data = torch.from_numpy(data)
        label = torch.from_numpy(label)
        if self.center_pixel and self.patch_size > 1:
            label = label[self.patch_size // 2, self.patch_size // 2]
        elif self.patch_size == 1:
            data = data[:, 0, 0]
            label = label[0, 0]
        else:
            label = self.labels[i]

        return data, label
