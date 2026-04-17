"""
Experiment 06: K-Means and Hierarchical Clustering
===================================================
Dataset: Iris Dataset (sklearn) — used without labels for clustering
- K-Means Clustering  : Elbow method, Silhouette score, cluster visualization
- Hierarchical/Agglomerative Clustering : Dendrogram + cluster labels
- Evaluation with Ground-truth comparison

Run:
    python experiment06.py
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, adjusted_rand_score
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist

# ─────────────────────────────────────────────────────────────
# Load Dataset (drop labels — unsupervised)
# ─────────────────────────────────────────────────────────────
print("=" * 60)
print("Experiment 06 — K-Means & Hierarchical Clustering")
print("Dataset: Iris (sklearn) — treated as unlabelled")
print("=" * 60)

iris = load_iris()
X = pd.DataFrame(iris.data, columns=iris.feature_names)
y_true = iris.target      # kept only for evaluation, not used in training

scaler = StandardScaler()
X_sc = scaler.fit_transform(X)

print(f"\nSamples: {X.shape[0]}  |  Features: {X.shape[1]}")

# ─────────────────────────────────────────────────────────────
# PART A — K-Means Clustering
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 40)
print("A. K-Means Clustering — Elbow Method")

inertia      = []
silhouettes  = []
k_range      = range(2, 11)

for k in k_range:
    km = KMeans(n_clusters=k, random_state=42, n_init=10)
    km.fit(X_sc)
    inertia.append(km.inertia_)
    silhouettes.append(silhouette_score(X_sc, km.labels_))
    print(f"  k={k:2d}  |  Inertia={km.inertia_:8.2f}  |  Silhouette={silhouettes[-1]:.4f}")

best_k_sil = k_range.start + np.argmax(silhouettes)
print(f"\n  Best k by Silhouette score: {best_k_sil}  (score={max(silhouettes):.4f})")

# Final KMeans with k=3 (ground truth has 3 classes; also best by silhouette)
km_final = KMeans(n_clusters=3, random_state=42, n_init=10)
km_labels = km_final.fit_predict(X_sc)
ari_km = adjusted_rand_score(y_true, km_labels)
print(f"  K-Means (k=3) Adjusted Rand Index vs true labels: {ari_km:.4f}")

# ─────────────────────────────────────────────────────────────
# PART B — Hierarchical / Agglomerative Clustering
# ─────────────────────────────────────────────────────────────
print("\n" + "─" * 40)
print("B. Hierarchical Clustering (Agglomerative, Ward linkage)")

agg = AgglomerativeClustering(n_clusters=3, linkage="ward")
agg_labels = agg.fit_predict(X_sc)
sil_agg    = silhouette_score(X_sc, agg_labels)
ari_agg    = adjusted_rand_score(y_true, agg_labels)
print(f"  Silhouette Score (Agglomerative): {sil_agg:.4f}")
print(f"  Adjusted Rand Index vs true labels: {ari_agg:.4f}")

# ─────────────────────────────────────────────────────────────
# Plots
# ─────────────────────────────────────────────────────────────

# 1 — Elbow + Silhouette
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Experiment 06 — Clustering Analysis (Iris Dataset)",
             fontsize=14, fontweight="bold")

axes[0].plot(k_range, inertia, "o-", color="steelblue", linewidth=2, markersize=6)
axes[0].set_xlabel("Number of Clusters (k)"); axes[0].set_ylabel("Inertia (WCSS)")
axes[0].set_title("Elbow Method — K-Means Inertia")
axes[0].grid(True, alpha=0.4)

axes[1].plot(k_range, silhouettes, "s-", color="coral", linewidth=2, markersize=6)
axes[1].axvline(best_k_sil, color="green", linestyle="--", label=f"Best k={best_k_sil}")
axes[1].set_xlabel("Number of Clusters (k)"); axes[1].set_ylabel("Silhouette Score")
axes[1].set_title("Silhouette Score vs k")
axes[1].legend(); axes[1].grid(True, alpha=0.4)

plt.tight_layout()
plt.savefig("clustering_elbow_silhouette.png", dpi=150)
plt.show()
print("\n[Saved] clustering_elbow_silhouette.png")

# 2 — PCA 2D cluster visualization
pca = PCA(n_components=2, random_state=42)
X_2d = pca.fit_transform(X_sc)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Cluster Visualization (PCA 2D)", fontsize=14, fontweight="bold")

datasets = [
    (y_true,    "True Labels (ground truth)", ["#4E79A7","#F28E2B","#E15759"]),
    (km_labels, f"K-Means (k=3,  ARI={ari_km:.3f})", ["#76B7B2","#59A14F","#EDC948"]),
    (agg_labels,f"Agglomerative (ARI={ari_agg:.3f})", ["#B07AA1","#FF9DA7","#9C755F"]),
]
for ax, (labels, title, colors) in zip(axes, datasets):
    for cls in np.unique(labels):
        mask = labels == cls
        ax.scatter(X_2d[mask, 0], X_2d[mask, 1],
                   color=colors[cls], label=f"Cluster {cls}",
                   edgecolors="white", linewidths=0.4, s=60, alpha=0.85)
    ax.set_title(title, fontsize=11); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
    ax.set_xlabel("PC 1"); ax.set_ylabel("PC 2")

plt.tight_layout()
plt.savefig("clustering_visualization.png", dpi=150)
plt.show()
print("[Saved] clustering_visualization.png")

# 3 — Dendrogram
Z = linkage(X_sc, method="ward")
fig, ax = plt.subplots(figsize=(16, 7))
dendrogram(Z, ax=ax, color_threshold=6,
           above_threshold_color="grey", leaf_font_size=7)
ax.set_title("Hierarchical Clustering Dendrogram (Ward Linkage) — Iris Dataset",
             fontsize=13, fontweight="bold")
ax.set_xlabel("Sample Index"); ax.set_ylabel("Distance")
ax.axhline(6, color="red", linestyle="--", linewidth=1.5, label="Cut threshold (k=3)")
ax.legend()
plt.tight_layout()
plt.savefig("dendrogram.png", dpi=150)
plt.show()
print("[Saved] dendrogram.png")

# 4 — Feature pair scatter (KMeans labels)
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("K-Means Cluster Assignments — Feature Pairs", fontsize=14, fontweight="bold")
colors_km = {0: "#4E79A7", 1: "#F28E2B", 2: "#E15759"}
feature_pairs = [
    (0, 1), (0, 2), (0, 3),
    (1, 2), (1, 3), (2, 3)
]
for ax, (i, j) in zip(axes.ravel(), feature_pairs):
    for c in [0, 1, 2]:
        mask = km_labels == c
        ax.scatter(X.iloc[mask, i], X.iloc[mask, j],
                   color=colors_km[c], label=f"C{c}", alpha=0.7, s=35, edgecolors="white")
    ax.set_xlabel(iris.feature_names[i], fontsize=8)
    ax.set_ylabel(iris.feature_names[j], fontsize=8)
    ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig("kmeans_feature_pairs.png", dpi=150)
plt.show()
print("[Saved] kmeans_feature_pairs.png")

print("\n✅  Experiment 06 Completed Successfully!")
