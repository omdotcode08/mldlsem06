# Experiment 03 — Decision Tree & Random Forest

## Objective
Apply **Decision Tree** and **Random Forest** classifiers to a multi-class classification problem.

## Dataset
**Wine Recognition Dataset** (sklearn) — 178 samples, 13 chemical feature, 3 wine classes.

## Algorithms
| Model | Description |
|-------|-------------|
| Decision Tree | Greedy top-down induction using Gini impurity, max_depth=4 |
| Random Forest | Ensemble of 100 trees (bagging + feature randomness) |

## Metrics
Accuracy, Precision, Recall, F1, 5-fold Cross-Validation, Confusion Matrix, Feature Importance

## Generated Plots
| File | Description |
|------|-------------|
| `decision_tree_plot.png` | Full tree visualization (colour-coded nodes) |
| `confusion_matrices.png` | Side-by-side confusion matrices (DT vs RF) |
| `feature_importances.png` | Random Forest feature importance bar chart |
| `dt_depth_vs_accuracy.png` | Train/Test accuracy vs max depth (bias-variance tradeoff) |

## Run
```bash
python experiment03.py
```
