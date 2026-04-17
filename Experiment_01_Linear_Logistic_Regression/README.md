# Experiment 01 — Linear Regression & Logistic Regression

## Objective
Implement and demonstrate **Linear Regression** and **Logistic Regression** on real-world datasets.

## Datasets
| Model | Dataset | Task |
|-------|---------|------|
| Linear Regression | **California Housing** (sklearn) | Predict median house value |
| Logistic Regression | **Breast Cancer Wisconsin** (sklearn) | Classify tumour as Malignant/Benign |

## Algorithms
- **Linear Regression** — minimises MSE, fits a hyperplane y = Xβ
- **Logistic Regression** — models P(y=1|X) via sigmoid, maximises log-likelihood

## Metrics
- Linear: MSE, RMSE, R²
- Logistic: Accuracy, Precision, Recall, F1-Score, Confusion Matrix

## Generated Plots
| File | Description |
|------|-------------|
| `linear_regression_results.png` | Actual vs Predicted + Residual Plot |
| `logistic_regression_cm.png` | Confusion Matrix Heatmap |

## Run
```bash
python experiment01.py
```
