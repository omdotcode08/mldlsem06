# Experiment 07 — Artificial Neural Network (ANN) using Keras/TensorFlow

## Objective
Build, train, and evaluate a **multi-layer fully-connected ANN** for digit classification.

## Dataset
**MNIST** — 70 000 grayscale 28×28 digit images (0–9); built-in Keras dataset.

## Architecture
```
Input(784)
  → Dense(512, ReLU) → BatchNorm → Dropout(0.3)
  → Dense(256, ReLU) → BatchNorm → Dropout(0.3)
  → Dense(128, ReLU)
  → Dense(10, Softmax)
```
- **Optimizer**: Adam (lr=1e-3)
- **Loss**: Categorical Cross-Entropy
- **Callbacks**: EarlyStopping (patience=5), ReduceLROnPlateau (patience=3)

## Key Steps
1. Load & normalise pixels to [0,1]
2. Flatten 28×28 → 784; one-hot encode labels
3. Train with validation_split=0.1, up to 30 epochs
4. Evaluate on unseen test set
5. Generate confusion matrix and sample predictions

## Generated Plots
| File | Description |
|------|-------------|
| `ann_training_history.png` | Accuracy & Loss curves (train vs val) |
| `ann_confusion_matrix.png` | 10×10 confusion matrix |
| `ann_sample_predictions.png` | 40 sample predictions (green=correct, red=wrong) |

## Expected Accuracy
~98–99% on MNIST test set.

## Run
```bash
python experiment07.py
```
