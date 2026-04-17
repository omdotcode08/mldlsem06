# Experiment 10 — Convolutional Autoencoder for Image Denoising

## Objective
Design and optimize a **Convolutional Autoencoder** that removes Gaussian noise from digit images.

## Dataset
**MNIST** — 70 000 grayscale 28×28 digit images. Gaussian noise (factor=0.4) added to inputs.

## Architecture
### Encoder
```
Input (28×28×1)
  → Conv2D(32, 3, ReLU, same) → BatchNorm
  → Conv2D(64, 3, ReLU, same) → BatchNorm
  → Conv2D(64, 3, ReLU, same, strides=2)   # → 14×14×64
  → Conv2D(32, 3, ReLU, same)              # Bottleneck: 14×14×32
```
### Decoder
```
  → Conv2DTranspose(64, 3, ReLU, same, strides=2)  # → 28×28×64
  → BatchNorm
  → Conv2DTranspose(32, 3, ReLU, same)
  → BatchNorm
  → Conv2DTranspose(1, 3, Sigmoid, same)   # Output: 28×28×1
```
- **Loss**: MSE (pixel-level reconstruction)
- **Optimizer**: Adam (lr=1e-3)
- **Callbacks**: EarlyStopping (patience=8), ReduceLROnPlateau (patience=4)

## Key Steps
1. Add Gaussian noise (σ·N(0,1), clipped to [0,1]) to training and test images
2. Train autoencoder: input=noisy, target=clean
3. Reconstruct test images and compare visually
4. Analyse pixel intensity distributions and per-digit denoising quality

## Generated Plots
| File | Description |
|------|-------------|
| `autoencoder_training.png` | MSE & MAE loss curves (train vs val) |
| `autoencoder_denoising.png` | Grid: Noisy → Denoised → Clean (15 samples) |
| `autoencoder_pixel_dist.png` | Pixel intensity histograms (noisy/denoised/clean) |
| `autoencoder_per_digit.png` | Denoising quality for each digit class 0–9 |

## Expected MSE
~0.003–0.008 on MNIST test set.

## Run
```bash
python experiment10.py
```
