"""Train and save the K-Means segmentation. Run: python -m src.segmentation"""
import json
from pathlib import Path

import joblib
import matplotlib
import matplotlib.pyplot as plt
import pandas as pd
import sklearn
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.evaluation import SEED, evaluate

FEATURES = ["Income", "Total_Spending", "Recency", "NumWebPurchases",
            "NumStorePurchases", "NumCatalogPurchases"]
K = 3
FIG, TAB = Path("outputs/figures"), Path("outputs/tables")


def save_fig(name):
    plt.tight_layout()
    plt.savefig(FIG / name, dpi=150)
    plt.close()


def main():
    for p in (FIG, TAB, Path("models"), Path("data/processed")):
        p.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv("data/processed/customers_cleaned.csv")
    assert df["ID"].is_unique and df[FEATURES].notna().all().all()

    metrics = evaluate(df[FEATURES])
    metrics.to_csv(TAB / "model_evaluation.csv", index=False)
    for col, title in [("inertia", "Elbow method"), ("silhouette", "Silhouette score")]:
        plt.plot(metrics.k, metrics[col], marker="o")
        plt.title(title); plt.xlabel("Number of clusters (k)"); plt.ylabel(col.title())
        save_fig(f"{'elbow' if col == 'inertia' else col}.png")

    pipe = Pipeline([("scaler", StandardScaler()),
                     ("kmeans", KMeans(K, n_init=20, random_state=SEED))])
    df["Cluster"] = pipe.fit_predict(df[FEATURES])
    joblib.dump(pipe, "models/clustering_pipeline.pkl")
    Path("models/model_metadata.json").write_text(json.dumps(
        {"features": FEATURES, "k": K, "seed": SEED, "n_init": 20,
         "preprocessing": ["StandardScaler"], "training_rows": len(df),
         "sklearn_version": sklearn.__version__}, indent=2))
    df.to_csv("data/processed/customers_segmented.csv", index=False)

    profiles = df.groupby("Cluster")[FEATURES].agg(["mean", "median"]).round(2)
    profiles.columns = [f"{f}_{s}" for f, s in profiles.columns]
    profiles.insert(0, "customers", df.Cluster.value_counts().sort_index())
    profiles.to_csv(TAB / "cluster_profiles.csv")

    pca = PCA(2)
    xy = pca.fit_transform(pipe.named_steps["scaler"].transform(df[FEATURES]))
    for c in range(K):
        plt.scatter(*xy[df.Cluster == c].T, s=8, label=f"Cluster {c}")
    var = pca.explained_variance_ratio_
    plt.title("Clusters in PCA projection"); plt.legend()
    plt.xlabel(f"PC1 ({var[0]:.0%} of variance)"); plt.ylabel(f"PC2 ({var[1]:.0%})")
    save_fig("pca_clusters.png")
    df.Cluster.value_counts().sort_index().plot.bar(rot=0)
    plt.title("Cluster sizes"); plt.ylabel("Customers"); save_fig("cluster_sizes.png")
    return metrics, profiles


if __name__ == "__main__":
    matplotlib.use("Agg")
    main()