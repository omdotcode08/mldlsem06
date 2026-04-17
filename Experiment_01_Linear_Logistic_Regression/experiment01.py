"""
Experiment 01: Linear Regression and Logistic Regression
=========================================================
Linear Regression  -> California Housing Dataset  (sklearn)
Logistic Regression -> Breast Cancer Wisconsin Dataset (sklearn)

Run:
    python experiment01.py
"""

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('TkAgg')      # use interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
plt.ion()                    # non-blocking interactive mode

from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    mean_squared_error, r2_score,
    accuracy_score, confusion_matrix, classification_report
)

# ─────────────────────────────────────────────────────────────
# PART A  —  LINEAR REGRESSION  (California Housing)
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("PART A: Linear Regression — California Housing Dataset")
print("=" * 60)

housing = fetch_california_housing(as_frame=True)
X_house = housing.data
y_house = housing.target          # Median house value

X_train_h, X_test_h, y_train_h, y_test_h = train_test_split(
    X_house, y_house, test_size=0.2, random_state=42
)

scaler_h = StandardScaler()
X_train_h_sc = scaler_h.fit_transform(X_train_h)
X_test_h_sc  = scaler_h.transform(X_test_h)

lr_model = LinearRegression()
lr_model.fit(X_train_h_sc, y_train_h)

y_pred_h = lr_model.predict(X_test_h_sc)

mse = mean_squared_error(y_test_h, y_pred_h)
rmse = np.sqrt(mse)
r2   = r2_score(y_test_h, y_pred_h)

print(f"\nLinear Regression Results:")
print(f"  MSE  : {mse:.4f}")
print(f"  RMSE : {rmse:.4f}")
print(f"  R²   : {r2:.4f}")
print(f"\nFeature Coefficients:")
for feat, coef in zip(X_house.columns, lr_model.coef_):
    print(f"  {feat:<20s}: {coef:+.4f}")

# --- Plot: Actual vs Predicted ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Experiment 01 — Linear Regression (California Housing)", fontsize=14, fontweight="bold")

axes[0].scatter(y_test_h, y_pred_h, alpha=0.3, color="steelblue", edgecolors="white", s=20)
axes[0].plot([y_test_h.min(), y_test_h.max()],
             [y_test_h.min(), y_test_h.max()], 'r--', lw=2, label="Perfect fit")
axes[0].set_xlabel("Actual Price (×$100K)")
axes[0].set_ylabel("Predicted Price (×$100K)")
axes[0].set_title(f"Actual vs Predicted  (R² = {r2:.3f})")
axes[0].legend()

# Residual plot
residuals = y_test_h - y_pred_h
axes[1].scatter(y_pred_h, residuals, alpha=0.3, color="coral", edgecolors="white", s=20)
axes[1].axhline(0, color="black", lw=1.5, linestyle="--")
axes[1].set_xlabel("Predicted Price")
axes[1].set_ylabel("Residuals")
axes[1].set_title("Residual Plot")

plt.tight_layout()
plt.savefig("linear_regression_results.png", dpi=150)
plt.show()
plt.pause(1)                 # display for 1 second then continue
print("\n[Saved] linear_regression_results.png")

# ─────────────────────────────────────────────────────────────
# PART B  —  LOGISTIC REGRESSION  (Breast Cancer)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 60)
print("PART B: Logistic Regression — Breast Cancer Dataset")
print("=" * 60)

cancer = load_breast_cancer()
X_cancer = pd.DataFrame(cancer.data, columns=cancer.feature_names)
y_cancer = cancer.target          # 0 = Malignant, 1 = Benign

X_train_c, X_test_c, y_train_c, y_test_c = train_test_split(
    X_cancer, y_cancer, test_size=0.2, random_state=42, stratify=y_cancer
)

scaler_c = StandardScaler()
X_train_c_sc = scaler_c.fit_transform(X_train_c)
X_test_c_sc  = scaler_c.transform(X_test_c)

log_model = LogisticRegression(max_iter=1000, random_state=42)
log_model.fit(X_train_c_sc, y_train_c)

y_pred_c = log_model.predict(X_test_c_sc)

acc  = accuracy_score(y_test_c, y_pred_c)
cm   = confusion_matrix(y_test_c, y_pred_c)
cr   = classification_report(y_test_c, y_pred_c, target_names=cancer.target_names)

print(f"\nLogistic Regression Results:")
print(f"  Accuracy : {acc:.4f} ({acc*100:.2f}%)")
print("\nClassification Report:")
print(cr)

# --- Plot: Confusion Matrix ---
fig, ax = plt.subplots(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=cancer.target_names,
            yticklabels=cancer.target_names,
            linewidths=0.5, ax=ax)
ax.set_title(f"Logistic Regression — Confusion Matrix\n(Accuracy = {acc:.3f})", fontsize=13)
ax.set_xlabel("Predicted Label")
ax.set_ylabel("True Label")
plt.tight_layout()
plt.savefig("logistic_regression_cm.png", dpi=150)
plt.show()
plt.pause(1)
plt.close('all')
print("[Saved] logistic_regression_cm.png")

print("\n✅  Experiment 01 Completed Successfully!")
