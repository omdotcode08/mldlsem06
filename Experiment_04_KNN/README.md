# Experiment 04 — K-Nearest Neighbours (KNN)

## Objective
Implement KNN classification and evaluate model performance with systematic k-tuning.

## Dataset
**Digits Dataset** (sklearn) — 1797 samples of 8×8 grayscale hand-written digit images (0–9), 64 features.

## Algorithm
- **KNN** — classifies by majority vote among k nearest neighbours (Euclidean distance)
- k swept from 1 to 30; optimal k selected by test accuracy and 5-fold CV silhouette

## Key Steps
1. Load & standardise pixel features
2. Sweep k (1–30), record train/test/CV accuracy
3. Train final KNN with best k
4. PCA (2D) projection for decision boundary visualization
5. Confusion matrix + classification report

## Generated Plots
| File | Description |
|------|-------------|
| `knn_k_vs_accuracy.png` | Train/Test/CV accuracy vs k (elbow curve) |
| `knn_confusion_matrix.png` | Confusion matrix for 10 digit classes |
| `knn_decision_boundary.png` | 2D PCA decision boundary (colour regions) |
| `knn_sample_predictions.png` | Sample digit images with true/predicted labels |

## Run
```bash
python experiment04.py
```
