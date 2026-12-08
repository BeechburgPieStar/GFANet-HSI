# -*- coding: utf-8 -*-
import os
import random

import numpy as np
import sklearn.model_selection
import torch
from scipy import io
from sklearn.metrics import confusion_matrix


def seed_worker(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def open_file(dataset):
    """Read MAT, TIFF, or ENVI data; HDF5 MAT exposes top-level datasets only."""
    _, ext = os.path.splitext(dataset)
    ext = ext.lower()

    if ext == '.mat':
        import h5py
        if h5py.is_hdf5(dataset):
            out = {}
            with h5py.File(dataset, 'r') as f:
                for k in f.keys():
                    if isinstance(f[k], h5py.Dataset):
                        out[k] = np.array(f[k])
            return out
        return io.loadmat(dataset)
    if ext in ('.tif', '.tiff'):
        import imageio
        return imageio.imread(dataset)
    if ext == '.hdr':
        import spectral
        return spectral.open_image(dataset).load()
    raise ValueError(f"Unsupported file extension: {ext}")


def metrics(prediction, target, ignored_labels=(), n_classes=None):
    """Return the confusion matrix, accuracy, per-class recall, F1, and kappa."""
    results = {}
    n_classes = np.max(target) + 1 if n_classes is None else n_classes
    cm = confusion_matrix(target, prediction, labels=range(n_classes))
    results["Confusion_matrix"] = cm

    fn = cm.sum(axis=1) - np.diag(cm)
    tp = np.diag(cm)
    tpr = tp.astype(float) / (tp.astype(float) + fn.astype(float))
    results["TPR"] = tpr

    total = np.sum(cm)
    accuracy = sum(cm[x][x] for x in range(len(cm))) * 100.0 / float(total)
    results["Accuracy"] = accuracy

    f1_scores = np.zeros(len(cm))
    for i in range(len(cm)):
        f1_scores[i] = 2 * cm[i, i] / (np.sum(cm[i, :]) + np.sum(cm[:, i]))
    results["F1_scores"] = f1_scores

    pa = np.trace(cm) / float(total)
    pe = np.sum(np.sum(cm, axis=0) * np.sum(cm, axis=1)) / float(total * total)
    results["Kappa"] = (pa - pe) / (1 - pe)
    results["prediction"] = prediction
    results["label"] = target
    return results


def sample_gt(gt, train_size, mode='random'):
    """Split labels into training/test masks and coordinate-label arrays."""
    indices = np.nonzero(gt)
    X = list(zip(*indices))
    y = gt[indices].ravel()
    train_gt = np.zeros_like(gt)
    test_gt = np.zeros_like(gt)
    if train_size > 1:
        train_size = int(train_size)
    train_label = []
    test_label = []
    if mode == 'random':
        if train_size == 1:
            random.shuffle(X)
            train_indices = [list(t) for t in zip(*X)]
            [train_label.append(i) for i in gt[tuple(train_indices)]]
            train_set = np.column_stack((train_indices[0], train_indices[1], train_label))
            train_gt[tuple(train_indices)] = gt[tuple(train_indices)]
            test_gt = []
            test_set = []
        else:
            train_indices, test_indices = sklearn.model_selection.train_test_split(
                X, train_size=train_size, stratify=y, random_state=23
            )
            train_indices = [list(t) for t in zip(*train_indices)]
            test_indices = [list(t) for t in zip(*test_indices)]
            train_gt[tuple(train_indices)] = gt[tuple(train_indices)]
            test_gt[tuple(test_indices)] = gt[tuple(test_indices)]

            [train_label.append(i) for i in gt[tuple(train_indices)]]
            train_set = np.column_stack((train_indices[0], train_indices[1], train_label))
            [test_label.append(i) for i in gt[tuple(test_indices)]]
            test_set = np.column_stack((test_indices[0], test_indices[1], test_label))
    elif mode == 'disjoint':
        train_gt = np.copy(gt)
        test_gt = np.copy(gt)
        for c in np.unique(gt):
            mask = gt == c
            for x in range(gt.shape[0]):
                first_half_count = np.count_nonzero(mask[:x, :])
                second_half_count = np.count_nonzero(mask[x:, :])
                try:
                    ratio = first_half_count / second_half_count
                    if 0.9 * train_size < ratio < 1.1 * train_size:
                        break
                except ZeroDivisionError:
                    continue
            mask[:x, :] = 0
            train_gt[mask] = 0
        test_gt[train_gt > 0] = 0
        train_set = []
        test_set = []
    else:
        raise ValueError(f"Unknown sampling mode: {mode}")

    return train_gt, test_gt, train_set, test_set
