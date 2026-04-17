# Experiment 05 — Support Vector Machine (SVM)

## Objective
Implement SVM for binary classification with kernel comparison and hyperparameter tuning via GridSearchCV.

## Dataset
**Breast Cancer Wisconsin** (sklearn) — 569 samples, 30 features, binary labels (Malignant / Benign).

## Algorithm
- **SVM** — finds the maximum-margin hyperplane separating classes
- Kernels tested: `linear`, `rbf`, `poly`
- **GridSearchCV**: 5-fold CV over C ∈ {0.01, 0.1, 1, 10, 100} × γ ∈ {0.001, 0.01, 0.1, 1, scale}

## Key Steps
1. Standardise features
2. Compare three kernels (default params)
3. Grid search for best C and γ (RBF kernel)
4. Evaluate best model: accuracy, confusion matrix, classification report
5. Visualise decision boundary via 2D PCA projection

## Generated Plots
| File | Description |
|------|-------------|
| `svm_kernel_and_grid.png` | Kernel comparison bar chart + GridSearch heatmap (C × γ) |
| `svm_confusion_matrix.png` | Confusion matrix of best SVM |
| `svm_decision_boundary.png` | 2D PCA decision boundary (RBF kernel) |

## Run
```bash
python experiment05.py
```
