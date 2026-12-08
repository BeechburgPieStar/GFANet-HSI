import argparse
import json
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.utils.data as data
from tensorboardX import SummaryWriter
from torch import optim

from datasets import HyperX, get_dataset
from gfa import GFA, GFAConfig
from network.backbone import Backbone
from utils_HSI import metrics, sample_gt, seed_worker


def parse_args():
    parser = argparse.ArgumentParser(description='GFANet training')
    parser.add_argument('--data_root', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--source', type=str, required=True)
    parser.add_argument('--target', type=str, required=True)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--patch_size', type=int, default=13)
    parser.add_argument('--learning_rate', type=float, default=1e-3)
    parser.add_argument('--batch_size', type=int, default=256)
    parser.add_argument('--seed', type=int, default=233)
    parser.add_argument('--source_train_ratio', type=float, default=0.5)
    parser.add_argument('--epochs', type=int, default=400)
    parser.add_argument('--flip', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--radiation', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--mixture', action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument('--tau_l', type=float, required=True)
    parser.add_argument('--tau_h', type=float, default=1.0)
    parser.add_argument('--r_min', type=float, default=0.05)
    parser.add_argument('--r_max', type=float, default=0.5)
    return parser.parse_args()


def dataset_options(args, n_bands, n_classes, ignored_labels, training):
    return {
        'patch_size': args.patch_size,
        'n_bands': n_bands,
        'n_classes': n_classes,
        'ignored_labels': ignored_labels,
        'center_pixel': None,
        'supervision': 'full',
        'flip_augmentation': args.flip if training else False,
        'radiation_augmentation': args.radiation if training else False,
        'mixture_augmentation': args.mixture if training else False,
    }


def pad_scene(image, ground_truth, patch_size):
    radius = patch_size // 2 + 1
    image = np.pad(image, ((radius, radius), (radius, radius), (0, 0)), 'symmetric')
    ground_truth = np.pad(ground_truth, ((radius, radius), (radius, radius)), 'constant')
    return image, ground_truth


def build_source_loaders(args):
    image, ground_truth, _, ignored_labels, _, _ = get_dataset(args.source, args.data_root)
    n_bands = int(image.shape[-1])
    n_classes = int(ground_truth.max())
    image, ground_truth = pad_scene(image, ground_truth, args.patch_size)
    train_gt, val_gt, _, _ = sample_gt(
        ground_truth, args.source_train_ratio, mode='random'
    )
    train_options = dataset_options(args, n_bands, n_classes, ignored_labels, True)
    eval_options = dataset_options(args, n_bands, n_classes, ignored_labels, False)
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = data.DataLoader(
        HyperX(image, train_gt, **train_options),
        batch_size=args.batch_size,
        shuffle=True,
        pin_memory=True,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    val_loader = data.DataLoader(
        HyperX(image, val_gt, **eval_options),
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
    )
    return train_loader, val_loader, n_bands, n_classes


def build_target_loader(args, n_bands, n_classes):
    image, ground_truth, _, ignored_labels, _, _ = get_dataset(args.target, args.data_root)
    image, ground_truth = pad_scene(image, ground_truth, args.patch_size)
    test_gt, _, _, _ = sample_gt(ground_truth, 1, mode='random')
    eval_options = dataset_options(args, n_bands, n_classes, ignored_labels, False)
    return data.DataLoader(
        HyperX(image, test_gt, **eval_options),
        batch_size=args.batch_size,
        shuffle=False,
        pin_memory=True,
    )


def predict(backbone, loader, device):
    predictions, labels = [], []
    backbone.eval()
    with torch.no_grad():
        for x, y in loader:
            labels.append((y.long() - 1).numpy().astype(np.int64))
            logits = backbone(x.to(device, non_blocking=True))
            predictions.append(logits.argmax(1).cpu().numpy().astype(np.int64))
    return np.concatenate(predictions), np.concatenate(labels)


def source_accuracy(backbone, loader, device):
    predictions, labels = predict(backbone, loader, device)
    return float(np.mean(predictions == labels) * 100.0)


def evaluate_target(backbone, loader, device, n_classes):
    predictions, labels = predict(backbone, loader, device)
    result = metrics(predictions, labels, n_classes=n_classes)
    result['AA'] = float(np.nanmean(result['TPR']) * 100.0)
    return result


def load_checkpoint(path):
    return torch.load(path, map_location='cpu', weights_only=True)


def main():
    args = parse_args()
    args.data_root = os.path.join(os.path.abspath(os.path.expanduser(args.data_root)), '')
    output_dir = os.path.abspath(os.path.expanduser(args.output_dir))
    os.makedirs(output_dir, exist_ok=True)
    best_path = os.path.join(output_dir, 'best.pth')
    config = GFAConfig(
        tau_l=args.tau_l, tau_h=args.tau_h, r_min=args.r_min, r_max=args.r_max
    )
    run_config = vars(args).copy()
    run_config.update({
        'method': 'GFA',
        'objective': 'L_ce(f_Theta(x),y)+L_ce(f_Theta(x_a),y)',
        'augmented_views_per_sample': 1,
        'checkpoint_selection': 'source_validation_accuracy',
        'target_usage': 'final_evaluation_only',
        'validation_test_augmentation': 'none',
    })
    with open(os.path.join(output_dir, 'config.json'), 'w', encoding='utf-8') as handle:
        json.dump(run_config, handle, indent=2, ensure_ascii=False)
    seed_worker(args.seed)
    device = torch.device(f'cuda:{args.gpu}')
    train_loader, val_loader, n_bands, n_classes = build_source_loaders(args)
    backbone = Backbone(n_bands, n_classes, args.patch_size).to(device)
    optimizer = optim.Adam(backbone.parameters(), lr=args.learning_rate)
    classification_loss = nn.CrossEntropyLoss()
    gfa = GFA(backbone, config)
    writer = SummaryWriter(output_dir)
    print(f'[GFA] {args.source}->{args.target} seed={args.seed}')
    print('  objective=L_ce(f_Theta(x),y)+L_ce(f_Theta(x_a),y)')
    print(f'  tau_l={args.tau_l} tau_h={args.tau_h} r~U({args.r_min},{args.r_max})')
    print(f'  source augmentation: flip={args.flip} radiation={args.radiation} mixture={args.mixture}')
    print('  validation/test augmentation: disabled')
    print('  target domain: final evaluation only')
    print(f'  epochs={args.epochs} output={output_dir}')
    best_accuracy = float('-inf')
    best_epoch = 0
    for epoch in range(1, args.epochs + 1):
        start = time.time()
        backbone.train()
        history = {'loss': [], 'ce_original': [], 'ce_augmented': []}
        for x, y in train_loader:
            x = x.to(device, non_blocking=True)
            y = (y.to(device, non_blocking=True) - 1).long()
            optimizer.zero_grad(set_to_none=True)
            x_a = gfa(x, y)
            ce_original = classification_loss(backbone(x), y)
            ce_augmented = classification_loss(backbone(x_a), y)
            loss = ce_original + ce_augmented
            loss.backward()
            optimizer.step()
            history['loss'].append(float(loss.detach()))
            history['ce_original'].append(float(ce_original.detach()))
            history['ce_augmented'].append(float(ce_augmented.detach()))
        val_accuracy = source_accuracy(backbone, val_loader, device)
        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            best_epoch = epoch
            torch.save({
                'backbone': backbone.state_dict(),
                'epoch': epoch,
                'source_val': val_accuracy,
                'method': 'GFA',
                'tau_l': args.tau_l,
                'tau_h': args.tau_h,
                'r_min': args.r_min,
                'r_max': args.r_max,
                'seed': args.seed,
            }, best_path)
        mean = {key: float(np.mean(value)) for key, value in history.items()}
        print(
            f'epoch {epoch:03d} | {time.time() - start:.2f}s | '
            f'loss {mean["loss"]:.4f} ceO {mean["ce_original"]:.4f} '
            f'ceA {mean["ce_augmented"]:.4f} | val {val_accuracy:.2f}% | '
            f'best {best_accuracy:.2f}% (epoch {best_epoch})',
            flush=True,
        )
        writer.add_scalar('train/loss', mean['loss'], epoch)
        writer.add_scalar('train/ce_original', mean['ce_original'], epoch)
        writer.add_scalar('train/ce_augmented', mean['ce_augmented'], epoch)
        writer.add_scalar('validation/source_accuracy', val_accuracy, epoch)
    checkpoint = load_checkpoint(best_path)
    backbone.load_state_dict(checkpoint['backbone'], strict=True)
    backbone.to(device)
    test_loader = build_target_loader(args, n_bands, n_classes)
    result = evaluate_target(backbone, test_loader, device, n_classes)
    oa = float(result['Accuracy'])
    aa = float(result['AA'])
    kappa = float(result['Kappa'] * 100.0)
    print('[confusion_matrix]')
    print(result['Confusion_matrix'])
    print('[per_class_accuracy]', np.round(result['TPR'] * 100.0, 2).tolist())
    print(f'[result] OA={oa:.4f}% AA={aa:.4f}% Kappa={kappa:.4f}%')
    print(f'[checkpoint] {best_path} (source-best epoch {best_epoch})')
    with open(os.path.join(output_dir, 'COMPLETED'), 'w', encoding='utf-8') as handle:
        handle.write(
            f'best_epoch={best_epoch}\nsource_val={best_accuracy:.8f}\n'
            f'target_oa={oa:.8f}\ntarget_aa={aa:.8f}\n'
            f'target_kappa={kappa:.8f}\ncheckpoint={best_path}\n'
        )
    writer.close()


if __name__ == '__main__':
    main()
