"""
Experiment 05: Support Vector Machine (SVM) with Hyperparameter Tuning
=======================================================================
Dataset: Breast Cancer Wisconsin (sklearn)
- SVM with Linear, RBF, Polynomial kernels
- GridSearchCV for C and gamma tuning
- Decision boundary on 2D PCA projection
- Metrics: Accuracy, Confusion Matrix, Classification Report

Run:
    python experiment05.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
)

# ─────────────────────────────────────────────────────────────
# Load Dataset
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("Experiment 05 — SVM with Hyperparameter Tuning")
print("Dataset: Breast Cancer Wisconsin (sklearn)")
print("=" * 60)

cancer = load_breast_cancer()
X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
y = cancer.target
class_names = cancer.target_names

print(f"\nSamples: {X.shape[0]}  |  Features: {X.shape[1]}")
print(f"Classes: {list(class_names)}  |  Distribution: {dict(zip(*np.unique(y, return_counts=True)))}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────────
# A — Compare Kernels
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 40)
print("A. Comparing Kernels (default hyper-params)")
kernels = ["linear", "rbf", "poly"]
kernel_results = {}

for kernel in kernels:
    svm = SVC(kernel=kernel, random_state=42, max_iter=5000)
    svm.fit(X_train_sc, y_train)
    acc = svm.score(X_test_sc, y_test)
    cv  = cross_val_score(svm, X_train_sc, y_train, cv=5, scoring="accuracy").mean()
    kernel_results[kernel] = {"accuracy": acc, "cv_accuracy": cv}
    print(f"  Kernel={kernel:8s}: Test Acc={acc:.4f}  |  5-CV Acc={cv:.4f}")

# ─────────────────────────────────────────────────────────────
# B — GridSearchCV (RBF kernel)
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 40)
print("B. GridSearchCV — RBF Kernel (C × gamma)")
param_grid = {
    "C"    : [0.01, 0.1, 1, 10, 100],
    "gamma": [0.001, 0.01, 0.1, 1, "scale"],
    "kernel": ["rbf"]
}

grid_search = GridSearchCV(
    SVC(random_state=42, max_iter=5000),
    param_grid,
    cv=5,
    scoring="accuracy",
    n_jobs=-1,
    verbose=0
)
grid_search.fit(X_train_sc, y_train)

print(f"  Best Params   : {grid_search.best_params_}")
print(f"  Best CV Score : {grid_search.best_score_:.4f}")

best_svm = grid_search.best_estimator_
y_pred   = best_svm.predict(X_test_sc)
acc      = accuracy_score(y_test, y_pred)
cm       = confusion_matrix(y_test, y_pred)
cr       = classification_report(y_test, y_pred, target_names=class_names)

print(f"\nBest SVM Test Accuracy : {acc:.4f} ({acc*100:.2f}%)")
print("\nClassification Report:")
print(cr)

# ─────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────

# 1 — Kernel comparison bar chart
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Experiment 05 — SVM Analysis (Breast Cancer Dataset)",
             fontsize=14, fontweight="bold")

df_kernels = pd.DataFrame(kernel_results).T
df_kernels.plot(kind="bar", ax=axes[0], color=["steelblue", "coral"], rot=0, edgecolor="black")
axes[0].set_title("SVM Kernel Comparison")
axes[0].set_ylabel("Accuracy")
axes[0].set_ylim(0.9, 1.0)
axes[0].legend(["Test Accuracy", "5-CV Accuracy"])
axes[0].grid(True, axis="y", alpha=0.4)

# 2 — GridSearch heatmap (C vs gamma for numeric gammas only)
results = grid_search.cv_results_
numeric_gammas = [0.001, 0.01, 0.1, 1]
C_vals  = [0.01, 0.1, 1, 10, 100]
heat_data = np.zeros((len(C_vals), len(numeric_gammas)))

for i, c in enumerate(C_vals):
    for j, g in enumerate(numeric_gammas):
        mask = ((np.array(results["param_C"]) == c) &
                (np.array(results["param_gamma"]) == g))
        if mask.any():
            heat_data[i, j] = results["mean_test_score"][mask][0]

sns.heatmap(heat_data,
            xticklabels=[f"γ={g}" for g in numeric_gammas],
            yticklabels=[f"C={c}" for c in C_vals],
            annot=True, fmt=".3f", cmap="YlOrRd",
            linewidths=0.5, ax=axes[1])
axes[1].set_title("GridSearchCV — RBF: C × γ (Mean CV Accuracy)")
axes[1].set_xlabel("Gamma")
axes[1].set_ylabel("C")

plt.tight_layout()
plt.savefig("svm_kernel_and_grid.png", dpi=150)
plt.show()
print("\n[Saved] svm_kernel_and_grid.png")

# 3 — Confusion Matrix
fig, ax = plt.subplots(figsize=(6, 5))
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
disp.plot(ax=ax, cmap="Blues", colorbar=False)
ax.set_title(f"Best SVM Confusion Matrix\nRBF  |  {grid_search.best_params_}  |  Acc={acc:.3f}",
             fontsize=11)
plt.tight_layout()
plt.savefig("svm_confusion_matrix.png", dpi=150)
plt.show()
print("[Saved] svm_confusion_matrix.png")

# 4 — Decision Boundary (2D PCA)
pca = PCA(n_components=2, random_state=42)
X_train_2d = pca.fit_transform(X_train_sc)
X_test_2d  = pca.transform(X_test_sc)

svm_2d = SVC(kernel="rbf",
             C=grid_search.best_params_["C"],
             gamma=grid_search.best_params_["gamma"],
             random_state=42)
svm_2d.fit(X_train_2d, y_train)

x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 400),
                     np.linspace(y_min, y_max, 400))
Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

fig, ax = plt.subplots(figsize=(9, 6))
ax.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")
scatter = ax.scatter(X_test_2d[:, 0], X_test_2d[:, 1],
                     c=y_test, cmap="coolwarm", edgecolors="black",
                     linewidths=0.4, s=50)
legend1 = ax.legend(*scatter.legend_elements(), title="Class",
                    labels=list(class_names))
ax.add_artist(legend1)
ax.set_title("SVM (RBF) Decision Boundary — 2D PCA Projection", fontsize=13, fontweight="bold")
ax.set_xlabel("PCA Component 1")
ax.set_ylabel("PCA Component 2")
plt.tight_layout()
plt.savefig("svm_decision_boundary.png", dpi=150)
plt.show()
print("[Saved] svm_decision_boundary.png")

print("\n✅  Experiment 05 Completed Successfully!")
