"""Unsupervised extra: what kinds of reports are there?

1. UMAP squeezes the 768-dimensional report symptom vectors into 2D so we can look at them.
2. K-means groups reports by their symptom vectors; k (number of clusters) is chosen with the
   silhouette score (how much closer each point is to its own cluster than to the next one).
No labels are used to build the clusters; we only look at the serious rate afterwards.
"""
from collections import Counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from . import config
from .plots import CATEGORICAL, GREY, ORANGE, save


def normalise_rows(X):
    """Scale every vector to length 1, so Euclidean k-means behaves like cosine similarity."""
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


def umap_2d(X, seed=config.SEED):
    import umap
    reducer = umap.UMAP(n_components=2, metric="cosine", n_neighbors=30, min_dist=0.1, random_state=seed)
    return reducer.fit_transform(X)


def plot_umap_serious(xy, serious):
    fig, ax = plt.subplots(figsize=(9, 7.5))
    for value, color, label in [(0, GREY, "not serious"), (1, ORANGE, "serious")]:
        m = serious == value
        ax.scatter(xy[m, 0], xy[m, 1], s=4, alpha=0.5 if value == 0 else 0.7, color=color,
                   label=f"{label} (n={m.sum():,})", linewidths=0)
    ax.set_title("UMAP of report symptom embeddings, coloured by ANY_SERIOUS")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(markerscale=4, loc="best")
    ax.grid(False)
    return save(fig, "clusters_umap_serious")


def plot_umap_categories(xy, categories, top=6):
    top_cats = pd.Series(categories).value_counts().head(top).index.tolist()
    fig, ax = plt.subplots(figsize=(9, 7.5))
    other = ~np.isin(categories, top_cats)
    ax.scatter(xy[other, 0], xy[other, 1], s=3, color="#d6d5cf", label="other", linewidths=0)
    for cat, color in zip(top_cats, CATEGORICAL):
        m = categories == cat
        ax.scatter(xy[m, 0], xy[m, 1], s=4, alpha=0.7, color=color, label=f"{cat[:30]} (n={m.sum():,})",
                   linewidths=0)
    ax.set_title(f"UMAP of report symptom embeddings, top {top} product categories")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(markerscale=4, fontsize=9, loc="best")
    ax.grid(False)
    return save(fig, "clusters_umap_categories")


def choose_k(X, k_values=range(4, 11), sample=5000, seed=config.SEED):
    """Fit k-means for each k on a random sample and compute the silhouette score."""
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=min(sample, len(X)), replace=False)
    Xs = X[idx]
    rows = []
    for k in k_values:
        labels = KMeans(n_clusters=k, n_init=10, random_state=seed).fit_predict(Xs)
        rows.append({"k": k, "silhouette": silhouette_score(Xs, labels)})
    table = pd.DataFrame(rows)
    best_k = int(table.loc[table["silhouette"].idxmax(), "k"])
    return table, best_k


def plot_silhouette(table, best_k):
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.plot(table["k"], table["silhouette"], marker="o", color=CATEGORICAL[0], linewidth=2, markersize=8)
    ax.axvline(best_k, color=GREY, linestyle="--", linewidth=1)
    ax.set_title(f"Choosing k for k-means (best k = {best_k})")
    ax.set_xlabel("Number of clusters k")
    ax.set_ylabel("Silhouette score (higher = better separated)")
    return save(fig, "clusters_silhouette")


def cluster_summary(cluster_ids, reports, top_n=8):
    """Size, serious rate, most common symptoms and most common category of every cluster."""
    rows = []
    for c in sorted(set(cluster_ids)):
        sub = reports[cluster_ids == c]
        counts = Counter(s for lst in sub["symptom_list"] for s in lst)
        rows.append({
            "cluster": c,
            "size": len(sub),
            "serious_rate": sub["ANY_SERIOUS"].mean(),
            "top_category": sub["industry_name"].value_counts().index[0],
            "top_symptoms": ", ".join(s for s, _ in counts.most_common(top_n)),
        })
    return pd.DataFrame(rows).sort_values("size", ascending=False).reset_index(drop=True)


def plot_umap_clusters(xy, cluster_ids, names):
    fig, ax = plt.subplots(figsize=(9, 7.5))
    for c in sorted(set(cluster_ids)):
        m = cluster_ids == c
        color = CATEGORICAL[c % len(CATEGORICAL)]
        ax.scatter(xy[m, 0], xy[m, 1], s=4, alpha=0.6, color=color, linewidths=0,
                   label=f"{c}: {names.get(c, '')}")
    ax.set_title("K-means clusters shown on the UMAP map")
    ax.set_xlabel("UMAP 1")
    ax.set_ylabel("UMAP 2")
    ax.legend(markerscale=4, fontsize=9, loc="best")
    ax.grid(False)
    return save(fig, "clusters_umap_kmeans")
