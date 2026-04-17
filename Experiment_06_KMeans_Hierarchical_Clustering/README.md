# Experiment 06 — K-Means & Hierarchical Clustering

## Objective
Implement K-Means and Hierarchical (Agglomerative) Clustering on an unlabelled dataset and compare cluster quality.

## Dataset
**Iris Dataset** (sklearn) — 150 samples, 4 features, 3 true classes (used only for evaluation, not training).

## Algorithms
| Algorithm | Type | Linkage/Init |
|-----------|------|-------------|
| K-Means | Partitional | k-means++ init, n_init=10 |
| AgglomerativeClustering | Hierarchical | Ward linkage |

## Key Steps
1. Standardise features, strip labels
2. K-Means: Elbow method (Inertia vs k=2..10) + Silhouette score
3. Select best k; evaluate with Adjusted Rand Index vs ground truth
4. Agglomerative: fit with k=3; compute Silhouette + ARI
5. Draw full dendrogram with cut line

## Generated Plots
| File | Description |
|------|-------------|
| `clustering_elbow_silhouette.png` | Elbow curve (inertia) + Silhouette score vs k |
| `clustering_visualization.png` | PCA 2D scatter: True Labels / K-Means / Agglomerative |
| `dendrogram.png` | Full Ward linkage dendrogram with k=3 cut |
| `kmeans_feature_pairs.png` | All 6 feature-pair scatter plots coloured by K-Means label |

## Run
```bash
python experiment06.py
```
