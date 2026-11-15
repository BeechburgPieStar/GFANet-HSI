# GFANet: Gradient-Guided Frequency Augmentation for Cross-Scene Hyperspectral Image Classification

This repository contains the official implementation of **GFANet**, submitted to *IEEE Geoscience and Remote Sensing Letters (GRSL)*.

## Overview

Cross-scene hyperspectral image (HSI) classification suffers from distribution shifts across scenes. Under the single-source domain generalization (SDG) setting, a model is trained on one labeled source scene and directly evaluated on unseen target scenes.

GFANet is a frequency-domain augmentation method for SDG. Instead of perturbing frequency components without regard to the classifier, GFANet uses the signed gradient of the classification loss with respect to the Fourier amplitude spectrum to decide which frequency coefficients to retain or suppress.

Main features:

- **Gradient-guided amplitude suppression**: the classification gradient determines the retention probability of each frequency coefficient, while the phase spectrum is preserved.
- **Region-wise frequency control**: the spectrum is randomly partitioned into low- and high-frequency regions, with gradients normalized separately and suppression controlled by region-specific thresholds.
- **No extra inference cost**: the GFA module has no trainable parameters and is used only during training.

## Datasets

| Task | Source domain | Target domain | Bands | Classes |
|---|---|---|---|---|
| Houston | Houston13 | Houston18 | 48 | 7 |
| Pavia | PaviaU | PaviaC | 102 | 7 |

The cross-scene settings follow previous SDG studies. Please download the datasets from their official sources and place them under `./data/`.

## Results

Mean ± standard deviation over ten random seeds, with the default setting τ_l = 0.5:

| Task | OA (%) | AA (%) | κ (%) |
|---|---|---|---|
| Houston13 → Houston18 | 75.34 ± 2.24 | 73.49 ± 3.26 | 60.27 ± 3.67 |
| PaviaU → PaviaC | 79.99 ± 2.38 | 77.85 ± 3.05 | 75.93 ± 2.88 |

## Requirements

- Python 3
- PyTorch
- NumPy, SciPy

## Usage

```bash
# Training and evaluation on Houston13 -> Houston18
python train.py --dataset Houston --tau_l 0.5 --tau_h 1.0

# Training and evaluation on PaviaU -> PaviaC
python train.py --dataset Pavia --tau_l 0.5 --tau_h 1.0
```

Main hyperparameters:

| Parameter | Value |
|---|---|
| Patch size | 13 × 13 |
| Batch size | 256 |
| Epochs | 400 |
| Optimizer / learning rate | Adam / 1e-3 |
| Partition ratio r | U(0.05, 0.5) |
| Low-frequency threshold τ_l | 0.5 (default) |
| High-frequency threshold τ_h | 1.0 |

## Citation

The citation information will be provided after the paper is accepted.
