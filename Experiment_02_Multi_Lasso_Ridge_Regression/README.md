# Experiment 02 — Multiple, Lasso & Ridge Regression

## Objective
Implement **Multiple Linear Regression**, **Lasso (L1)**, and **Ridge (L2)** regression with regularization tuning.

## Dataset
**Diabetes Dataset** (sklearn) — 442 patients, 10 physiological features, target = disease progression score.

## Algorithms
| Model | Regularization | Effect |
|-------|---------------|--------|
| Multiple Linear Regression | None | Baseline |
| Ridge | L2 (sum of squares) | Shrinks all coefficients, no zeroing |
| Lasso | L1 (sum of absolutes) | Can zero out coefficients (feature selection) |

## Key Steps
1. Load & standardise features
2. Multiple Linear Regression baseline
3. `RidgeCV` — 5-fold CV across 100 alpha values to find best α
4. `LassoCV` — same for Lasso
5. Compare coefficients, RMSE, R², and regularization paths

## Generated Plots
| File | Description |
|------|-------------|
| `regression_comparison.png` | Coefficient bar chart + Actual vs Predicted overlay |
| `regularization_paths.png` | Ridge & Lasso coefficient paths vs alpha |

## Run
```bash
python experiment02.py
```
