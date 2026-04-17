"""
Experiment 04: K-Nearest Neighbours (KNN) — Evaluation & Tuning
================================================================
Dataset: Digits Dataset (sklearn) — 8×8 hand-written digits, 10 classes
- KNN Classifier with optimal k selection (k = 1 to 30)
- Elbow / accuracy curve for k selection
- Confusion Matrix, Classification Report
- Decision boundary on 2D PCA projection

Run:
    python experiment04.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.metrics import (
    accuracy_score, confusion_matrix, classification_report, ConfusionMatrixDisplay
)

# ─────────────────────────────────────────────────────────────
# Load Dataset
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("Experiment 04 — K-Nearest Neighbours (KNN)")
print("Dataset: Digits (sklearn) — 10 classes (0-9)")
print("=" * 60)

digits = load_digits()
X = digits.data          # (1797, 64)
y = digits.target        # 0–9

print(f"\nDataset shape: {X.shape}")
print(f"Classes      : {np.unique(y)}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

scaler = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

# ─────────────────────────────────────────────────────────────
# A — Find Optimal k
# ─────────────────────────────────────────────────────────────
print("\nSearching for optimal k (1 to 30)...")
k_range = range(1, 31)
train_scores, test_scores, cv_scores = [], [], []

for k in k_range:
    knn = KNeighborsClassifier(n_neighbors=k, metric="euclidean")
    knn.fit(X_train_sc, y_train)
    train_scores.append(knn.score(X_train_sc, y_train))
    test_scores.append(knn.score(X_test_sc, y_test))
    cv_scores.append(cross_val_score(knn, X_train_sc, y_train, cv=5, scoring="accuracy").mean())

best_k = k_range.start + np.argmax(test_scores)
print(f"  Best k (by test accuracy) : {best_k}  →  {max(test_scores):.4f}")
print(f"  Best k (by 5-fold CV)     : {k_range.start + np.argmax(cv_scores)}  →  {max(cv_scores):.4f}")

# ─────────────────────────────────────────────────────────────
# B — Final Model with Best k
# ─────────────────────────────────────────────────────────────
knn_best = KNeighborsClassifier(n_neighbors=best_k, metric="euclidean")
knn_best.fit(X_train_sc, y_train)
y_pred = knn_best.predict(X_test_sc)

acc = accuracy_score(y_test, y_pred)
cm  = confusion_matrix(y_test, y_pred)
cr  = classification_report(y_test, y_pred)

print(f"\nFinal KNN (k={best_k}) Results:")
print(f"  Accuracy : {acc:.4f} ({acc*100:.2f}%)")
print("\nClassification Report:")
print(cr)

# ─────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────

# 1 — k vs Accuracy curve
fig, ax = plt.subplots(figsize=(11, 5))
ax.plot(k_range, train_scores, "o-", color="steelblue", label="Train Accuracy", markersize=4)
ax.plot(k_range, test_scores,  "s-", color="coral",     label="Test Accuracy",  markersize=4)
ax.plot(k_range, cv_scores,    "^-", color="seagreen",  label="5-Fold CV Accuracy", markersize=4)
ax.axvline(best_k, color="black", linestyle="--", label=f"Best k={best_k}")
ax.set_xlabel("Number of Neighbours (k)")
ax.set_ylabel("Accuracy")
ax.set_title("KNN — Accuracy vs k  (Digits Dataset)", fontsize=13, fontweight="bold")
ax.legend(); ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("knn_k_vs_accuracy.png", dpi=150)
plt.show()
print("\n[Saved] knn_k_vs_accuracy.png")

# 2 — Confusion Matrix
fig, ax = plt.subplots(figsize=(9, 7))
disp = ConfusionMatrixDisplay(confusion_matrix=cm)
disp.plot(ax=ax, cmap="Blues", colorbar=True)
ax.set_title(f"KNN (k={best_k}) — Confusion Matrix  (Accuracy={acc:.3f})", fontsize=13)
plt.tight_layout()
plt.savefig("knn_confusion_matrix.png", dpi=150)
plt.show()
print("[Saved] knn_confusion_matrix.png")

# 3 — Decision Boundary on 2-D PCA projection
pca = PCA(n_components=2, random_state=42)
X_train_2d = pca.fit_transform(X_train_sc)
X_test_2d  = pca.transform(X_test_sc)

knn_2d = KNeighborsClassifier(n_neighbors=best_k)
knn_2d.fit(X_train_2d, y_train)

x_min, x_max = X_train_2d[:, 0].min() - 1, X_train_2d[:, 0].max() + 1
y_min, y_max = X_train_2d[:, 1].min() - 1, X_train_2d[:, 1].max() + 1
xx, yy = np.meshgrid(np.linspace(x_min, x_max, 300),
                     np.linspace(y_min, y_max, 300))
Z = knn_2d.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

fig, ax = plt.subplots(figsize=(10, 7))
ax.contourf(xx, yy, Z, alpha=0.25, cmap="tab10")
scatter = ax.scatter(X_test_2d[:, 0], X_test_2d[:, 1],
                     c=y_test, cmap="tab10", edgecolors="black",
                     linewidths=0.4, s=40)
plt.colorbar(scatter, ax=ax, label="Digit Class")
ax.set_title(f"KNN Decision Boundary (k={best_k}) — PCA 2D Projection", fontsize=13, fontweight="bold")
ax.set_xlabel("PCA Component 1")
ax.set_ylabel("PCA Component 2")
plt.tight_layout()
plt.savefig("knn_decision_boundary.png", dpi=150)
plt.show()
print("[Saved] knn_decision_boundary.png")

# 4 — Sample digit images
fig, axes = plt.subplots(2, 10, figsize=(15, 4))
fig.suptitle("Sample Digits from Dataset", fontsize=12, fontweight="bold")
for i, (ax_row, label) in enumerate(zip(axes, ["True", "Pred"])):
    for j, ax in enumerate(ax_row):
        idx = j * 2
        img = X_test[idx * (len(X_test)//20)].reshape(8, 8)
        ax.imshow(img, cmap="gray_r", interpolation="nearest")
        true_l = y_test[idx * (len(X_test)//20)]
        pred_l = y_pred[idx * (len(X_test)//20)]
        color = "green" if true_l == pred_l else "red"
        if i == 0:
            ax.set_title(f"T:{true_l}", fontsize=8)
        else:
            ax.set_title(f"P:{pred_l}", fontsize=8, color=color)
        ax.axis("off")
plt.tight_layout()
plt.savefig("knn_sample_predictions.png", dpi=150)
plt.show()
print("[Saved] knn_sample_predictions.png")

print("\n✅  Experiment 04 Completed Successfully!")
