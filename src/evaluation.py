"""Candidate-k metrics and stability checks for K-Means."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score,
                             davies_bouldin_score, silhouette_score)
from sklearn.preprocessing import StandardScaler

SEED = 42


def stability(X, base, k, runs=30, frac=0.8):
    """Mean and minimum ARI: refit on 80% samples, compare on the sampled rows."""
    rng = np.random.default_rng(SEED)
    scores = []
    for i in range(runs):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        labels = KMeans(k, n_init=10, random_state=i).fit_predict(X[idx])
        scores.append(adjusted_rand_score(base[idx], labels))
    return np.mean(scores), np.min(scores)


def evaluate(df_features, ks=range(2, 11)):
    X = StandardScaler().fit_transform(df_features)
    rows = []
    for k in ks:
        model = KMeans(k, n_init=20, random_state=SEED).fit(X)
        labels = model.labels_
        mean_ari, min_ari = stability(X, labels, k)
        rows.append(dict(k=k, inertia=model.inertia_,
                         silhouette=silhouette_score(X, labels),
                         davies_bouldin=davies_bouldin_score(X, labels),
                         calinski_harabasz=calinski_harabasz_score(X, labels),
                         stability_mean_ari=mean_ari, stability_min_ari=min_ari,
                         smallest_cluster=np.bincount(labels).min()))
    return pd.DataFrame(rows)