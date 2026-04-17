"""
Experiment 02: Multiple Regression, Lasso, and Ridge Regression
================================================================
Dataset: Diabetes Dataset (sklearn)
- Multiple Linear Regression (baseline)
- Ridge Regression  (L2 regularization)
- Lasso Regression  (L1 regularization)
- Cross-validation & coefficient comparison

Run:
    python experiment02.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LinearRegression, Ridge, Lasso, RidgeCV, LassoCV
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, r2_score

# ─────────────────────────────────────────────────────────────
# Load & Prepare Dataset
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("Experiment 02 — Multi / Ridge / Lasso Regression")
print("Dataset : Diabetes (sklearn)")
print("=" * 60)

diabetes = load_diabetes()
X = pd.DataFrame(diabetes.data, columns=diabetes.feature_names)
y = diabetes.target

print(f"\nDataset shape: {X.shape}")
print(f"Target range : {y.min():.1f} — {y.max():.1f}")
print(X.describe().T[["mean", "std", "min", "max"]].round(3))

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────────
# Helper: evaluate a model
# ─────────────────────────────────────────────────────────────
def evaluate(name, model, X_tr, y_tr, X_te, y_te):
    model.fit(X_tr, y_tr)
    y_pred = model.predict(X_te)
    mse  = mean_squared_error(y_te, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_te, y_pred)
    cv   = cross_val_score(model, X_tr, y_tr, cv=5, scoring="r2").mean()
    print(f"\n{name}")
    print(f"  RMSE        : {rmse:.4f}")
    print(f"  R²  (test)  : {r2:.4f}")
    print(f"  R²  (5-fold): {cv:.4f}")
    return y_pred, r2

# ─────────────────────────────────────────────────────────────
# A — Multiple Linear Regression
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 40)
print("A. Multiple Linear Regression")
mlr = LinearRegression()
y_pred_mlr, r2_mlr = evaluate("Multiple Linear Regression", mlr,
                               X_train_sc, y_train, X_test_sc, y_test)

# ─────────────────────────────────────────────────────────────
# B — Ridge Regression (tune alpha with RidgeCV)
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 40)
print("B. Ridge Regression (L2)")
alphas = np.logspace(-3, 3, 100)
ridge_cv = RidgeCV(alphas=alphas, cv=5, scoring="r2")
ridge_cv.fit(X_train_sc, y_train)
best_alpha_ridge = ridge_cv.alpha_
print(f"  Best alpha (RidgeCV): {best_alpha_ridge:.4f}")

ridge = Ridge(alpha=best_alpha_ridge)
y_pred_ridge, r2_ridge = evaluate("Ridge Regression", ridge,
                                   X_train_sc, y_train, X_test_sc, y_test)

# ─────────────────────────────────────────────────────────────
# C — Lasso Regression (tune alpha with LassoCV)
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 40)
print("C. Lasso Regression (L1)")
lasso_cv = LassoCV(cv=5, max_iter=10000, random_state=42)
lasso_cv.fit(X_train_sc, y_train)
best_alpha_lasso = lasso_cv.alpha_
print(f"  Best alpha (LassoCV): {best_alpha_lasso:.4f}")

lasso = Lasso(alpha=best_alpha_lasso, max_iter=10000)
y_pred_lasso, r2_lasso = evaluate("Lasso Regression", lasso,
                                   X_train_sc, y_train, X_test_sc, y_test)

# ─────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────
feature_names = diabetes.feature_names

# 1 — Coefficient Comparison
mlr.fit(X_train_sc, y_train)
ridge.fit(X_train_sc, y_train)
lasso.fit(X_train_sc, y_train)

coef_df = pd.DataFrame({
    "Feature"  : feature_names,
    "MLR"      : mlr.coef_,
    "Ridge"    : ridge.coef_,
    "Lasso"    : lasso.coef_,
})
coef_df = coef_df.set_index("Feature")

fig, axes = plt.subplots(1, 2, figsize=(16, 6))
fig.suptitle("Experiment 02 — Regression Comparison (Diabetes Dataset)",
             fontsize=14, fontweight="bold")

# Coefficient bar chart
coef_df.plot(kind="bar", ax=axes[0], colormap="coolwarm", edgecolor="black", linewidth=0.5)
axes[0].set_title("Feature Coefficients: MLR vs Ridge vs Lasso")
axes[0].set_ylabel("Coefficient Value")
axes[0].set_xticklabels(feature_names, rotation=45, ha="right")
axes[0].axhline(0, color="black", lw=0.8, linestyle="--")
axes[0].legend(loc="upper right")

# Actual vs Predicted for all three
results = {
    f"MLR (R²={r2_mlr:.3f})"      : y_pred_mlr,
    f"Ridge (R²={r2_ridge:.3f})"  : y_pred_ridge,
    f"Lasso (R²={r2_lasso:.3f})"  : y_pred_lasso,
}
colors = ["steelblue", "darkorange", "seagreen"]
for (label, pred), color in zip(results.items(), colors):
    axes[1].scatter(y_test, pred, alpha=0.4, s=20, label=label, color=color)

axes[1].plot([y_test.min(), y_test.max()],
             [y_test.min(), y_test.max()], "r--", lw=1.5, label="Perfect fit")
axes[1].set_xlabel("Actual Target")
axes[1].set_ylabel("Predicted Target")
axes[1].set_title("Actual vs Predicted — All Models")
axes[1].legend(fontsize=9)

plt.tight_layout()
plt.savefig("regression_comparison.png", dpi=150)
plt.show()
print("\n[Saved] regression_comparison.png")

# 2 — Ridge & Lasso coefficient paths vs alpha
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

ridge_coefs = []
lasso_coefs = []
alpha_range = np.logspace(-3, 3, 200)

for a in alpha_range:
    r = Ridge(alpha=a).fit(X_train_sc, y_train)
    ridge_coefs.append(r.coef_)
    l = Lasso(alpha=a, max_iter=10000).fit(X_train_sc, y_train)
    lasso_coefs.append(l.coef_)

ridge_coefs = np.array(ridge_coefs)
lasso_coefs = np.array(lasso_coefs)

for i, feat in enumerate(feature_names):
    axes[0].plot(alpha_range, ridge_coefs[:, i], label=feat)
axes[0].set_xscale("log")
axes[0].axvline(best_alpha_ridge, color="red", linestyle="--", label=f"Best α={best_alpha_ridge:.3f}")
axes[0].set_xlabel("Alpha (log scale)")
axes[0].set_ylabel("Coefficient")
axes[0].set_title("Ridge — Coefficient Path")
axes[0].legend(fontsize=7, loc="upper right")

for i, feat in enumerate(feature_names):
    axes[1].plot(alpha_range, lasso_coefs[:, i], label=feat)
axes[1].set_xscale("log")
axes[1].axvline(best_alpha_lasso, color="red", linestyle="--", label=f"Best α={best_alpha_lasso:.3f}")
axes[1].set_xlabel("Alpha (log scale)")
axes[1].set_ylabel("Coefficient")
axes[1].set_title("Lasso — Coefficient Path (Feature Selection)")
axes[1].legend(fontsize=7, loc="upper right")

plt.suptitle("Regularization Paths", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("regularization_paths.png", dpi=150)
plt.show()
print("[Saved] regularization_paths.png")

print("\n✅  Experiment 02 Completed Successfully!")
