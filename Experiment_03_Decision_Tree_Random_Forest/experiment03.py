"""
Experiment 03: Decision Tree and Random Forest for Classification
=================================================================
Dataset: Wine Recognition Dataset (sklearn) — 3 classes, 13 features
- Decision Tree Classifier  (with tree visualization)
- Random Forest Classifier  (with feature importance)
- Metrics: Accuracy, Precision, Recall, F1, Confusion Matrix

Run:
    python experiment03.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (
    accuracy_score, confusion_matrix,
    classification_report, ConfusionMatrixDisplay
)

# ─────────────────────────────────────────────────────────────
# Load Dataset
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("Experiment 03 — Decision Tree & Random Forest")
print("Dataset: Wine Recognition (sklearn)")
print("=" * 60)

wine = load_wine()
X = pd.DataFrame(wine.data, columns=wine.feature_names)
y = wine.target
class_names = wine.target_names

print(f"\nSamples: {X.shape[0]}  |  Features: {X.shape[1]}  |  Classes: {len(class_names)}")
print(f"Classes: {list(class_names)}")
print(f"Class distribution:\n{pd.Series(y).value_counts().rename(index=dict(enumerate(class_names)))}")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42, stratify=y
)

# ─────────────────────────────────────────────────────────────
# PART A — Decision Tree
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 40)
print("A. Decision Tree Classifier")

dt = DecisionTreeClassifier(max_depth=4, random_state=42, criterion="gini")
dt.fit(X_train, y_train)
y_pred_dt = dt.predict(X_test)

acc_dt  = accuracy_score(y_test, y_pred_dt)
cv_dt   = cross_val_score(dt, X, y, cv=5, scoring="accuracy").mean()
cm_dt   = confusion_matrix(y_test, y_pred_dt)
cr_dt   = classification_report(y_test, y_pred_dt, target_names=class_names)

print(f"  Accuracy  (test) : {acc_dt:.4f}")
print(f"  Accuracy  (5-CV) : {cv_dt:.4f}")
print("\nClassification Report — Decision Tree:")
print(cr_dt)

# ─────────────────────────────────────────────────────────────
# PART B — Random Forest
# ─────────────────────────────────────────────────────────────
print("─" * 40)
print("B. Random Forest Classifier")

rf = RandomForestClassifier(n_estimators=100, max_depth=5, random_state=42)
rf.fit(X_train, y_train)
y_pred_rf = rf.predict(X_test)

acc_rf  = accuracy_score(y_test, y_pred_rf)
cv_rf   = cross_val_score(rf, X, y, cv=5, scoring="accuracy").mean()
cm_rf   = confusion_matrix(y_test, y_pred_rf)
cr_rf   = classification_report(y_test, y_pred_rf, target_names=class_names)

print(f"  Accuracy  (test) : {acc_rf:.4f}")
print(f"  Accuracy  (5-CV) : {cv_rf:.4f}")
print("\nClassification Report — Random Forest:")
print(cr_rf)

# ─────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────

# 1 — Decision Tree Visualization
fig, ax = plt.subplots(figsize=(22, 10))
plot_tree(dt, feature_names=wine.feature_names, class_names=class_names,
          filled=True, rounded=True, fontsize=9, ax=ax)
ax.set_title("Decision Tree (max_depth=4) — Wine Dataset", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig("decision_tree_plot.png", dpi=120)
plt.show()
print("\n[Saved] decision_tree_plot.png")

# 2 — Confusion Matrices
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Experiment 03 — Confusion Matrices", fontsize=14, fontweight="bold")

for ax, cm, title in zip(axes,
                          [cm_dt, cm_rf],
                          [f"Decision Tree (Acc={acc_dt:.3f})",
                           f"Random Forest (Acc={acc_rf:.3f})"]):
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=class_names)
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(title)

plt.tight_layout()
plt.savefig("confusion_matrices.png", dpi=150)
plt.show()
print("[Saved] confusion_matrices.png")

# 3 — Feature Importance (Random Forest)
importances = pd.Series(rf.feature_importances_, index=wine.feature_names)
importances = importances.sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(9, 7))
importances.plot(kind="barh", color="steelblue", edgecolor="black", linewidth=0.5, ax=ax)
ax.set_title("Random Forest — Feature Importances (Wine Dataset)", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
plt.tight_layout()
plt.savefig("feature_importances.png", dpi=150)
plt.show()
print("[Saved] feature_importances.png")

# 4 — Accuracy vs max_depth (DT)
depths = range(1, 16)
train_accs, test_accs = [], []
for d in depths:
    m = DecisionTreeClassifier(max_depth=d, random_state=42)
    m.fit(X_train, y_train)
    train_accs.append(m.score(X_train, y_train))
    test_accs.append(m.score(X_test, y_test))

fig, ax = plt.subplots(figsize=(9, 5))
ax.plot(depths, train_accs, "o-", color="steelblue", label="Train Accuracy")
ax.plot(depths, test_accs,  "s-", color="coral",     label="Test Accuracy")
ax.axvline(4, color="green", linestyle="--", label="Selected depth=4")
ax.set_xlabel("Max Depth")
ax.set_ylabel("Accuracy")
ax.set_title("Decision Tree — Accuracy vs Max Depth", fontsize=13, fontweight="bold")
ax.legend()
ax.grid(True, alpha=0.4)
plt.tight_layout()
plt.savefig("dt_depth_vs_accuracy.png", dpi=150)
plt.show()
print("[Saved] dt_depth_vs_accuracy.png")

print("\n✅  Experiment 03 Completed Successfully!")
