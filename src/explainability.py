"""Explain the saved K-Means segmentation. Run: python -m src.explainability

Nothing is retrained here: every explanation is computed from the scaler and
centroids inside models/clustering_pipeline.pkl.

For one customer, with z the standardised features, a the assigned centroid and
b the nearest alternative centroid, each feature contributes

    contribution_f = (z_f - b_f)^2 - (z_f - a_f)^2

Positive values favour the assigned segment, negative values the alternative,
and the contributions sum exactly to the margin d(z, b)^2 - d(z, a)^2.
"""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
MODEL_PATH = ROOT / "models" / "clustering_pipeline.pkl"
META_PATH = ROOT / "models" / "model_metadata.json"
CLEANED_PATH = ROOT / "data" / "processed" / "customers_cleaned.csv"
SEGMENTED_PATH = ROOT / "data" / "processed" / "customers_segmented.csv"
FIG, TAB = ROOT / "outputs" / "figures", ROOT / "outputs" / "tables"

LABELS = {
    "Income": "income",
    "Total_Spending": "total spending",
    "Recency": "days since last purchase",
    "NumWebPurchases": "web purchases",
    "NumStorePurchases": "store purchases",
    "NumCatalogPurchases": "catalogue purchases",
}
CHANNELS = {
    "NumWebPurchases": "web-leaning",
    "NumStorePurchases": "store-leaning",
    "NumCatalogPurchases": "catalogue-leaning",
}
# A centroid this many standard deviations from the average customer is
# described as high/low. A naming convention, not a statistical test.
NOTABLE_Z = 0.5
# Distance to own centroid / distance to alternative. 1.0 = on the boundary.
CLOSE_RATIO = 0.9
LIMITATION = ("Explains the distance calculation behind the segment assignment. "
              "It is not a probability and does not show what causes behaviour.")


# ---------- loading ----------

def load_model():
    """Return (pipeline, ordered feature list), checking that they agree."""
    for path in (MODEL_PATH, META_PATH):
        if not path.exists():
            raise FileNotFoundError(f"Required model file not found: {path}")
    pipeline = joblib.load(MODEL_PATH)
    features = json.loads(META_PATH.read_text())["features"]
    if list(pipeline.feature_names_in_) != features:
        raise ValueError("Feature order in model_metadata.json does not match the saved pipeline.")
    return pipeline, features


def load_segmented(pipeline, features):
    """Customers with a Cluster column that is guaranteed to match the saved model.

    Uses customers_segmented.csv when present; otherwise labels the cleaned
    data with the saved pipeline (predict only, no training).
    """
    if SEGMENTED_PATH.exists():
        df = pd.read_csv(SEGMENTED_PATH)
        if not np.array_equal(df["Cluster"], pipeline.predict(check_inputs(df, features))):
            raise ValueError("customers_segmented.csv does not match the saved model; "
                             "re-run python -m src.segmentation.")
        return df
    if not CLEANED_PATH.exists():
        raise FileNotFoundError(f"Required data file not found: {CLEANED_PATH}")
    df = pd.read_csv(CLEANED_PATH)
    df["Cluster"] = pipeline.predict(check_inputs(df, features))
    return df


def check_inputs(data, features):
    """Select features in model order; reject absent, missing or non-numeric values."""
    absent = [f for f in features if f not in data.columns]
    if absent:
        raise ValueError(f"Missing model features: {', '.join(absent)}")
    X = data[features].apply(pd.to_numeric, errors="coerce").astype(float)
    bad = [f for f in features if not np.isfinite(X[f]).all()]
    if bad:
        raise ValueError(f"Missing or non-numeric values in: {', '.join(bad)}")
    return X


# ---------- segment level ----------

def centroids(pipeline, features):
    """Centroids as (standardised, original units), one row per cluster."""
    z = pipeline.named_steps["kmeans"].cluster_centers_
    raw = pipeline.named_steps["scaler"].inverse_transform(z)
    index = pd.RangeIndex(len(z), name="Cluster")
    return pd.DataFrame(z, index, features), pd.DataFrame(raw, index, features)


def spending_tier(z_spending):
    return "high" if z_spending >= NOTABLE_Z else "low" if z_spending <= -NOTABLE_Z else "mid"


def name_segments(pipeline, features):
    """Derive {cluster: name} from the observed centroids.

    Spending gives the tier; the most over-used channel, if notable, the suffix.
    """
    z, _ = centroids(pipeline, features)
    names = {}
    for cluster, row in z.iterrows():
        tier = spending_tier(row["Total_Spending"])
        channel = row[list(CHANNELS)].astype(float)
        name = {"high": "High-value", "mid": "Mid-value", "low": "Low-spend"}[tier]
        if channel.max() >= NOTABLE_Z:
            name += f", {CHANNELS[channel.idxmax()]}"
        elif channel.max() <= -NOTABLE_Z:
            name += ", infrequent"
        names[cluster] = name
    repeated = {n for n in names.values() if list(names.values()).count(n) > 1}
    return {c: f"{n} ({c})" if n in repeated else n for c, n in names.items()}


def explain_segments(df, pipeline, features):
    """Long table: one row per segment and feature, strongest difference first."""
    z, _ = centroids(pipeline, features)
    names, overall = name_segments(pipeline, features), df[features].mean()
    rows = []
    for cluster, group in df.groupby("Cluster"):
        for f in z.loc[cluster].abs().sort_values(ascending=False).index:
            score, mean = z.loc[cluster, f], group[f].mean()
            if abs(score) >= NOTABLE_Z:
                position = "well above" if score > 0 else "well below"
            else:
                position = "close to"
            rows.append({
                "Cluster": cluster, "Segment": names[cluster], "Customers": len(group),
                "Feature": f, "Segment_Mean": round(mean, 2),
                "Segment_Median": round(group[f].median(), 2),
                "Overall_Mean": round(overall[f], 2), "Standardised_Centroid": round(score, 3),
                "Distinguishing": abs(score) >= NOTABLE_Z,
                "Explanation": f"Average {LABELS.get(f, f)} is {mean:,.1f}, {position} "
                               f"the overall average of {overall[f]:,.1f}.",
            })
    return pd.DataFrame(rows)


# ---------- customer level ----------

def contribution_matrix(X, pipeline, features):
    """Vectorised explanation for many customers.

    Returns (summary, contributions), both indexed like X. Ties go to the
    lowest cluster number, as in scikit-learn, and are flagged.
    """
    X = check_inputs(X, features)
    Z = pipeline.named_steps["scaler"].transform(X)
    sq = (Z[:, None, :] - pipeline.named_steps["kmeans"].cluster_centers_[None]) ** 2
    dist = sq.sum(axis=2)
    order = np.argsort(dist, axis=1, kind="stable")
    own, alt, rows = order[:, 0], order[:, 1], np.arange(len(X))
    d_own, d_alt = dist[rows, own], dist[rows, alt]
    ratio = np.sqrt(np.divide(d_own, d_alt, out=np.ones_like(d_own), where=d_alt > 0))
    summary = pd.DataFrame({
        "Cluster": own, "Alternative": alt, "Sq_Distance_Assigned": d_own,
        "Sq_Distance_Alternative": d_alt, "Margin": d_alt - d_own,
        "Distance_Ratio": ratio, "Close_Assignment": ratio >= CLOSE_RATIO,
        "Tie": np.isclose(d_own, d_alt, rtol=1e-9, atol=1e-12)}, index=X.index)
    contributions = pd.DataFrame(sq[rows, alt] - sq[rows, own], X.index, features)
    return summary, contributions


def explain_customer(customer, pipeline, features, top_n=3):
    """Explain one customer given as a dict or Series; key order does not matter."""
    customer = pd.Series(customer)
    X = check_inputs(customer.to_frame().T, features)
    summary, contributions = contribution_matrix(X, pipeline, features)
    s, contrib, x = summary.iloc[0], contributions.iloc[0], X.iloc[0]
    _, raw = centroids(pipeline, features)
    names = name_segments(pipeline, features)
    own, alt = int(s.Cluster), int(s.Alternative)

    table = pd.DataFrame({
        "Feature": features, "Customer_Value": x.values,
        "Assigned_Average": raw.loc[own].values, "Alternative_Average": raw.loc[alt].values,
        "Contribution": contrib.values,
        "Favours": np.where(contrib > 0, "assigned", np.where(contrib < 0, "alternative", "neither")),
    }).sort_values("Contribution", key=abs, ascending=False, ignore_index=True)

    def sentence(r, nearer, further):
        return (f"{LABELS.get(r.Feature, r.Feature).capitalize()} ({r.Customer_Value:,.0f}): closer to the "
                f"'{names[nearer]}' average ({raw.loc[nearer, r.Feature]:,.1f}) than to the "
                f"'{names[further]}' average ({raw.loc[further, r.Feature]:,.1f}).")

    reasons = [sentence(r, own, alt) for r in table[table.Contribution > 0].head(top_n).itertuples()]
    against = [sentence(r, alt, own) for r in table[table.Contribution < 0].head(top_n).itertuples()]
    if s.Tie:
        clarity = f"Exactly between '{names[own]}' and '{names[alt]}'; the lower cluster number is used."
    elif s.Close_Assignment:
        clarity = f"Less clearly separated: almost as near to '{names[alt]}' as to '{names[own]}'."
    else:
        clarity = f"Clearly nearer to '{names[own]}' than to the next segment, '{names[alt]}'."
    notes = [LIMITATION]
    if str(customer.get("Income_Imputed", False)).lower() == "true":
        notes.insert(0, "This customer's income was estimated during cleaning, not observed.")
    return {
        "cluster": own, "segment": names[own],
        "alternative_cluster": alt, "alternative_segment": names[alt],
        "margin": float(s.Margin), "distance_ratio": float(s.Distance_Ratio),
        "close_assignment": bool(s.Close_Assignment), "tie": bool(s.Tie),
        "contributions": table, "reasons": reasons, "counter_evidence": against,
        "clarity": clarity, "notes": notes,
        "text": " ".join([f"Assigned to '{names[own]}'."] + reasons + [clarity]),
    }


def explain_customer_id(customer_id, df, pipeline, features, top_n=3):
    match = df[df["ID"] == customer_id]
    if match.empty:
        raise KeyError(f"Customer ID not found: {customer_id}")
    return explain_customer(match.iloc[0], pipeline, features, top_n)


def example_customers(df, pipeline, features):
    """Per segment: the customer nearest its centroid and the one nearest a boundary."""
    summary, _ = contribution_matrix(df, pipeline, features)
    picks = []
    for _, g in summary.groupby("Cluster"):
        picks += [("typical", g.Sq_Distance_Assigned.idxmin()), ("borderline", g.Margin.idxmin())]
    rows = []
    for kind, i in picks:
        e = explain_customer(df.loc[i], pipeline, features)
        rows.append({"ID": df.loc[i, "ID"], "Example": kind, "Cluster": e["cluster"],
                     "Segment": e["segment"], "Nearest_Alternative": e["alternative_segment"],
                     "Margin": round(e["margin"], 4), "Distance_Ratio": round(e["distance_ratio"], 3),
                     "Explanation": e["text"],
                     "Counter_Evidence": " ".join(e["counter_evidence"])})
    return pd.DataFrame(rows)


# ---------- figures ----------

def plot_heatmap(pipeline, features):
    import matplotlib.pyplot as plt
    z, raw = centroids(pipeline, features)
    names = name_segments(pipeline, features)
    limit = np.abs(z.values).max()
    fig, ax = plt.subplots(figsize=(10, 4))
    image = ax.imshow(z, cmap="RdBu_r", vmin=-limit, vmax=limit, aspect="auto")
    ax.set_xticks(range(len(features)), [LABELS.get(f, f).capitalize() for f in features],
                  rotation=20, ha="right")
    ax.set_yticks(range(len(z)), [f"{c}: {names[c]}" for c in z.index])
    for i in range(len(z)):
        for j in range(len(features)):
            dark = abs(z.iloc[i, j]) > 0.6 * limit
            ax.text(j, i, f"{raw.iloc[i, j]:,.1f}\n({z.iloc[i, j]:+.2f} SD)", ha="center",
                    va="center", fontsize=9, color="white" if dark else "black")
    ax.set_title("Segment averages in original units, coloured by distance from the overall average")
    fig.colorbar(image, label="Standard deviations from average")
    fig.tight_layout()
    return fig


def plot_centroids(pipeline, features):
    import matplotlib.pyplot as plt
    z, _ = centroids(pipeline, features)
    names = name_segments(pipeline, features)
    fig, ax = plt.subplots(figsize=(9, 5))
    y, height = np.arange(len(features)), 0.8 / len(z)
    for i, c in enumerate(z.index):
        ax.barh(y + (i - (len(z) - 1) / 2) * height, z.loc[c], height, label=f"{c}: {names[c]}")
    ax.set_yticks(y, [LABELS.get(f, f).capitalize() for f in features])
    ax.invert_yaxis()
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel("Standardised centroid (0 = average customer)")
    ax.set_title("What distinguishes each segment")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3, fontsize=8, frameon=False)
    fig.tight_layout()
    return fig


def plot_contributions(explanation, title="Why this segment?"):
    import matplotlib.pyplot as plt
    t = explanation["contributions"].iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.barh([LABELS.get(f, f).capitalize() for f in t.Feature], t.Contribution,
            color=np.where(t.Contribution >= 0, "#2166ac", "#b2182b"))
    ax.axvline(0, color="black", lw=0.8)
    ax.set_xlabel(f"Favours '{explanation['alternative_segment']}'  ←  contribution  →  "
                  f"favours '{explanation['segment']}'", fontsize=9)
    ax.set_title(f"{title}\nTotal margin {explanation['margin']:.2f} (sum of bars)")
    fig.tight_layout()
    return fig


def main():
    import matplotlib
    matplotlib.use("Agg")
    pipeline, features = load_model()
    df = load_segmented(pipeline, features)
    for p in (FIG, TAB):
        p.mkdir(parents=True, exist_ok=True)
    explain_segments(df, pipeline, features).to_csv(TAB / "segment_explanations.csv", index=False)
    examples = example_customers(df, pipeline, features)
    examples.to_csv(TAB / "customer_explanation_examples.csv", index=False)
    plot_heatmap(pipeline, features).savefig(FIG / "xai_segment_heatmap.png", dpi=150)
    plot_centroids(pipeline, features).savefig(FIG / "xai_centroid_comparison.png", dpi=150)
    for kind in ("typical", "borderline"):
        cid = examples[examples.Example == kind].iloc[-1].ID
        e = explain_customer_id(cid, df, pipeline, features)
        plot_contributions(e, f"Customer {cid} ({kind} example)").savefig(
            FIG / f"xai_contributions_{kind}.png", dpi=150)
    summary, _ = contribution_matrix(df, pipeline, features)
    print("Segments:", name_segments(pipeline, features))
    print(f"Close assignments: {summary.Close_Assignment.sum()} of {len(df)}")


if __name__ == "__main__":
    main()
