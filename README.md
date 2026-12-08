# GFANet: Gradient-Guided Frequency Augmentation for Cross-Scene Hyperspectral Image Classification

Official PyTorch implementation of **GFANet**, submitted to *IEEE Geoscience and Remote Sensing Letters (GRSL)*.

## Overview

Cross-scene hyperspectral image (HSI) classification suffers from distribution shifts across scenes. Under the single-source domain generalization (SDG) setting, a model is trained on one labeled source scene and directly evaluated on unseen target scenes.

GFANet is a frequency-domain augmentation method for SDG. It uses the signed gradient of the classification loss with respect to the Fourier amplitude spectrum to decide which frequency coefficients to retain or suppress, while preserving the phase spectrum.

- **Gradient-guided amplitude suppression**: the classification gradient determines the retention probability of each frequency coefficient.
- **Region-wise frequency control**: the spectrum is randomly partitioned into low- and high-frequency regions, with gradients normalized separately and suppression controlled by the thresholds `tau_l` and `tau_h`.
- **No extra inference cost**: the GFA module has no trainable parameters and is used only during training.

## Repository Structure

```
GFANet/
├── train.py              # Training on the source domain and evaluation on the target domain
├── gfa.py                # Gradient-guided frequency augmentation (GFA) module
├── datasets.py           # Dataset loading and patch sampling
├── utils_HSI.py          # Metrics, data splitting, and seeding utilities
├── network/backbone.py   # CNN backbone
└── weights/              # Trained checkpoints (best source-validation model of each seed)
```

## Requirements

- Python >= 3.9
- PyTorch with CUDA (a GPU is required)
- NumPy, SciPy, scikit-learn, h5py, tensorboardX

```bash
pip install torch numpy scipy scikit-learn h5py tensorboardX
```

## Data Preparation

Download the Houston and Pavia cross-scene datasets following previous SDG studies, and place the `.mat` files in one folder, e.g., `./data/`:

```
data/
├── Houston13.mat   Houston13_7gt.mat
├── Houston18.mat   Houston18_7gt.mat
├── paviaU.mat      paviaU_7gt.mat
└── paviaC.mat      paviaC_7gt.mat
```

Each image file stores the data under the key `ori_data`, and each label file stores the ground truth under the key `map`.

| Task | Source domain | Target domain | Bands | Classes | Source train : validation |
|---|---|---|---|---|---|
| Houston | Houston13 | Houston18 | 48 | 7 | 8 : 2 |
| Pavia | paviaU | paviaC | 102 | 7 | 1 : 1 |

## Usage

`train.py` trains GFANet on the source domain, selects the checkpoint with the highest source-validation accuracy, and evaluates it on the target domain. The target domain is used only for the final evaluation.

**Houston13 → Houston18**

```bash
python train.py --data_root ./data --output_dir ./results/Houston13toHouston18/seed_0 \
    --source Houston13 --target Houston18 --source_train_ratio 0.8 \
    --tau_l 0.5 --tau_h 1.0 --seed 0 --gpu 0
```

**PaviaU → PaviaC**

```bash
python train.py --data_root ./data --output_dir ./results/paviaUtopaviaC/seed_0 \
    --source paviaU --target paviaC --source_train_ratio 0.5 \
    --tau_l 0.5 --tau_h 1.0 --seed 0 --gpu 0
```

**Ten random seeds** (as reported in the paper):

```bash
for seed in 0 1 2 3 4 5 43 233 1334 2025; do
    python train.py --data_root ./data --output_dir ./results/Houston13toHouston18/tau_l_0.5/seed_${seed} \
        --source Houston13 --target Houston18 --source_train_ratio 0.8 \
        --tau_l 0.5 --tau_h 1.0 --seed ${seed}
done
```

Main arguments:

| Argument | Default | Description |
|---|---|---|
| `--tau_l` | required | Low-frequency suppression threshold |
| `--tau_h` | 1.0 | High-frequency suppression threshold |
| `--r_min`, `--r_max` | 0.05, 0.5 | Range of the random partition ratio r |
| `--source_train_ratio` | 0.5 | Proportion of source samples used for training (rest for validation) |
| `--patch_size` | 13 | Spatial patch size |
| `--batch_size` | 256 | Batch size |
| `--epochs` | 400 | Number of training epochs |
| `--learning_rate` | 1e-3 | Learning rate of Adam |
| `--seed` | 233 | Random seed |

Each run writes the following files to `--output_dir`:

- `config.json`: full run configuration
- `best.pth`: checkpoint with the highest source-validation accuracy
- `COMPLETED`: best epoch, source-validation accuracy, and target OA / AA / Kappa
- TensorBoard logs of the training loss and validation accuracy

## Results

Mean ± standard deviation over ten random seeds (`tau_h = 1.0`).

**Default setting (`tau_l = 0.5` on both tasks)**

| Task | OA (%) | AA (%) | κ (%) |
|---|---|---|---|
| Houston13 → Houston18 | 75.34 ± 2.24 | 73.49 ± 3.26 | 60.27 ± 3.67 |
| PaviaU → PaviaC | 79.99 ± 2.38 | 77.85 ± 3.05 | 75.93 ± 2.88 |

**Best `tau_l` for each task**

| Task | `tau_l` | OA (%) | AA (%) | κ (%) |
|---|---|---|---|---|
| Houston13 → Houston18 | 0.3 | 76.14 ± 2.31 | 71.74 ± 5.07 | 61.40 ± 3.09 |
| PaviaU → PaviaC | 0.5 | 79.99 ± 2.38 | 77.85 ± 3.05 | 75.93 ± 2.88 |

The checkpoints in `weights/` correspond to these best settings (`tau_l = 0.3` for Houston and `tau_l = 0.5` for Pavia).

## Note on `tau_h`

All results above use `tau_h = 1.0`. On Houston13 → Houston18 with `tau_l = 0.3`, `tau_h = 0.6` gives better results:

| `tau_h` | OA (%) | AA (%) | κ (%) |
|---|---|---|---|
| 0.6 | **76.40 ± 1.96** | **76.74 ± 3.37** | **63.04 ± 1.50** |
| 1.0 (default) | 76.14 ± 2.31 | 71.74 ± 5.07 | 61.40 ± 3.09 |

To use this setting:

```bash
python train.py --data_root ./data --output_dir ./results/Houston13toHouston18/tau_h_0.6/seed_0 \
    --source Houston13 --target Houston18 --source_train_ratio 0.8 \
    --tau_l 0.3 --tau_h 0.6 --seed 0
```

## Citation

The citation information will be provided after the paper is accepted.
