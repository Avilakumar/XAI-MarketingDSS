"""Transparent segment ranking and advice. Run: python -m src.decision_engine

Scaling: each customer gets a percentile (0-100) on each criterion and a segment
scores the average percentile of its customers, so 50 means "like the average
customer". Min-max scaling across segments is available for comparison, but it
always stretches the gap to 0-100, however small the real difference is.
"""
import numpy as np
import pandas as pd

from src.explainability import (TAB, centroids, load_model, load_segmented,
                                name_segments, spending_tier)

CAMPAIGNS = ["AcceptedCmp1", "AcceptedCmp2", "AcceptedCmp3", "AcceptedCmp4",
             "AcceptedCmp5", "Response"]
CRITERIA = ["campaign_response", "spending", "purchase_frequency", "recency"]

# Weights are starting points the manager can change. "low" marks criteria where
# a LOWER raw value scores higher for that objective.
OBJECTIVES = {
    "balanced": {
        "description": "Overall attractiveness, using the example weights in the team plan.",
        "weights": dict(campaign_response=30, spending=25, purchase_frequency=25, recency=20),
        "low": ["recency"]},
    "retention": {
        "description": "Protect customers who already buy often and spend most.",
        "weights": dict(campaign_response=15, spending=40, purchase_frequency=30, recency=15),
        "low": ["recency"]},
    "increase_frequency": {
        "description": "Find recent, responsive customers who still buy infrequently.",
        "weights": dict(campaign_response=25, spending=15, purchase_frequency=40, recency=20),
        "low": ["recency", "purchase_frequency"]},
    "re_engagement": {
        "description": "Win back customers with a long gap since their last purchase.",
        "weights": dict(campaign_response=20, spending=25, purchase_frequency=15, recency=40),
        "low": []},
}

# (objective, observed spending tier) -> suggested action
ACTIONS = {
    ("balanced", "high"): "Offer loyalty rewards and early access rather than discounts.",
    ("balanced", "mid"): "Offer cross-category bundles through the segment's preferred channel.",
    ("balanced", "low"): "Use low-cost contact such as email with small entry offers.",
    ("retention", "high"): "Prioritise a loyalty programme and personal service.",
    ("retention", "mid"): "Offer points or a next-purchase benefit to build a habit.",
    ("retention", "low"): "Keep retention spending small; use automated low-cost contact.",
    ("increase_frequency", "high"): "Suggest replenishment reminders; frequency is already high.",
    ("increase_frequency", "mid"): "Test time-limited bundles that encourage one extra order.",
    ("increase_frequency", "low"): "Test a low-value second-purchase incentive.",
    ("re_engagement", "high"): "Send personal win-back contact to the long-inactive customers listed.",
    ("re_engagement", "mid"): "Send a reactivation offer to the long-inactive customers listed.",
    ("re_engagement", "low"): "Send one low-cost reactivation email to the long-inactive customers listed.",
}
LIMITATION = ("Advisory only: based on past behaviour in one historical dataset. It does not "
              "predict response or prove that the action will work; a manager decides.")
LONG_INACTIVE_QUANTILE = 0.75


def customer_criteria(df):
    """Raw criterion values per customer. Missing inputs stay missing."""
    needed = CAMPAIGNS + ["Total_Spending", "Total_Purchases", "Recency", "Cluster"]
    absent = [c for c in needed if c not in df.columns]
    if absent:
        raise ValueError(f"Missing columns for ranking: {', '.join(absent)}")
    return pd.DataFrame({
        "campaign_response": df[CAMPAIGNS].mean(axis=1, skipna=False) * 100,
        "spending": df["Total_Spending"],
        "purchase_frequency": df["Total_Purchases"],
        "recency": df["Recency"]}, index=df.index).astype(float)


def segment_criteria(df):
    """Average raw criteria per segment, in original units (for display)."""
    return customer_criteria(df).groupby(df["Cluster"]).mean()


def normalise(df, low=("recency",), method="percentile"):
    """Segment scores, 0-100. Criteria in `low` are reversed.

    Equal values score 50. Customers missing a criterion are left out of that
    criterion; a segment with no values at all for it is an error.
    """
    raw = customer_criteria(df)
    if method == "percentile":
        scores = ((raw.rank() - 0.5) / raw.count() * 100).groupby(df["Cluster"]).mean()
    elif method == "minmax":
        means = raw.groupby(df["Cluster"]).mean()
        span = means.max() - means.min()
        scores = ((means - means.min()) / span.where(span > 0) * 100).where(means.isna() | (span > 0), 50.0)
    else:
        raise ValueError(f"Unknown scaling method: {method}")
    if scores.isna().any().any():
        raise ValueError("A segment has no data for: "
                         + ", ".join(scores.columns[scores.isna().any()]))
    for c in low:
        scores[c] = 100 - scores[c]
    return scores


def validate_weights(weights):
    """Return weights as fractions summing to 1, or raise ValueError."""
    if set(weights) != set(CRITERIA):
        raise ValueError(f"Weights must be given for exactly: {', '.join(CRITERIA)}")
    w = pd.Series(weights, dtype=float)[CRITERIA]
    if not np.isfinite(w).all():
        raise ValueError("Weights must be finite numbers.")
    if (w < 0).any():
        raise ValueError("Weights cannot be negative.")
    if w.sum() == 0:
        raise ValueError("At least one weight must be greater than zero.")
    return w / w.sum()


def get_objective(objective):
    if objective not in OBJECTIVES:
        raise ValueError(f"Unknown objective '{objective}'. Choose from: {', '.join(OBJECTIVES)}")
    return OBJECTIVES[objective]


def rank_segments(df, objective="balanced", weights=None, names=None, method="percentile"):
    """Rank segments for an objective.

    Columns: Rank, Cluster, Segment, Score, <criterion>_score, <criterion>_points.
    The points add up to Score. Equal scores share a rank, ordered by cluster number.
    """
    goal = get_objective(objective)
    w = validate_weights(goal["weights"] if weights is None else weights)
    scores = normalise(df, goal["low"], method)[CRITERIA]
    points = scores * w
    out = pd.DataFrame({"Score": points.sum(axis=1).round(6)})
    out.insert(0, "Rank", out["Score"].rank(ascending=False, method="min").astype(int))
    out["Segment"] = [(names or {}).get(c, f"Cluster {c}") for c in out.index]
    out = out.join(scores.add_suffix("_score")).join(points.add_suffix("_points"))
    out = out.reset_index().sort_values(["Rank", "Cluster"], ignore_index=True)
    first = ["Rank", "Cluster", "Segment", "Score"]
    return out[first + [c for c in out if c not in first]]


def recommend(df, pipeline, features, objective="balanced", weights=None):
    """Ranking plus suggested action, evidence and limitation for each segment."""
    ranking = rank_segments(df, objective, weights, name_segments(pipeline, features))
    z, _ = centroids(pipeline, features)
    raw, overall = segment_criteria(df), customer_criteria(df).mean()
    cutoff = df["Recency"].quantile(LONG_INACTIVE_QUANTILE)
    inactive = df["Recency"].ge(cutoff).groupby(df["Cluster"]).sum()
    rows = []
    for r in ranking.itertuples():
        s = raw.loc[r.Cluster]
        rows.append({
            "Objective": objective, "Rank": r.Rank, "Cluster": r.Cluster, "Segment": r.Segment,
            "Customers": int((df["Cluster"] == r.Cluster).sum()), "Score": round(r.Score, 1),
            "Recommendation": ACTIONS[objective, spending_tier(z.loc[r.Cluster, "Total_Spending"])],
            "Evidence": (
                f"Average spending {s.spending:,.0f} (overall {overall.spending:,.0f}); "
                f"{s.purchase_frequency:.1f} purchases (overall {overall.purchase_frequency:.1f}); "
                f"accepted {s.campaign_response:.1f}% of campaigns (overall {overall.campaign_response:.1f}%); "
                f"{s.recency:.0f} days since last purchase (overall {overall.recency:.0f}); "
                f"{inactive[r.Cluster]} customers inactive for {cutoff:.0f}+ days."),
            "Long_Inactive_Customers": int(inactive[r.Cluster]),
            "Limitation": LIMITATION})
    return pd.DataFrame(rows)


def long_inactive_customers(df, cluster):
    """IDs behind the long-inactive count, longest gap first."""
    cutoff = df["Recency"].quantile(LONG_INACTIVE_QUANTILE)
    hit = df[(df["Cluster"] == cluster) & (df["Recency"] >= cutoff)]
    return hit.sort_values(["Recency", "ID"], ascending=[False, True])[["ID", "Recency", "Total_Spending"]]


def sensitivity(df, names=None, draws=5000, seed=42):
    """How far each objective's top segment depends on the weights and the scaling."""
    random_weights = np.random.default_rng(seed).dirichlet(np.ones(len(CRITERIA)), draws)
    rows = []
    for objective, goal in OBJECTIVES.items():
        scores = normalise(df, goal["low"])[CRITERIA]
        winners = scores.index.to_numpy()[(scores.to_numpy() @ random_weights.T).argmax(axis=0)]
        default = rank_segments(df, objective, names=names).set_index("Cluster")
        minmax = rank_segments(df, objective, method="minmax").set_index("Cluster")
        for c in scores.index:
            rows.append({"Objective": objective, "Cluster": c, "Segment": default.loc[c, "Segment"],
                         "Default_Score": round(default.loc[c, "Score"], 1),
                         "Default_Rank": default.loc[c, "Rank"],
                         "Rank_With_MinMax_Scaling": minmax.loc[c, "Rank"],
                         "Top_Rank_Share_Random_Weights": round((winners == c).mean(), 3)})
    return pd.DataFrame(rows)


def demographic_profile(df, names=None):
    """Who is in each segment, on fields not used by the model or the ranking."""
    share = lambda mask: mask.groupby(df["Cluster"]).mean().mul(100).round(1)
    out = pd.DataFrame({
        "Customers": df.groupby("Cluster").size(),
        "Median_Birth_Year": df.groupby("Cluster")["Year_Birth"].median(),
        "Pct_With_Children": share(df["Total_Children"] > 0),
        "Pct_Living_With_Partner": share(df["Marital_Status"].isin(["Married", "Together"])),
        "Pct_Postgraduate": share(df["Education"].isin(["2n Cycle", "Master", "PhD"])),
        "Pct_Basic_Education": share(df["Education"].eq("Basic")),
        "Pct_Income_Imputed": share(df["Income_Imputed"].astype(bool))})
    out.insert(0, "Segment", [(names or {}).get(c, f"Cluster {c}") for c in out.index])
    return out.reset_index()


def main():
    pipeline, features = load_model()
    df = load_segmented(pipeline, features)
    names = name_segments(pipeline, features)
    TAB.mkdir(parents=True, exist_ok=True)
    recommendations = pd.concat([recommend(df, pipeline, features, o) for o in OBJECTIVES])
    recommendations.to_csv(TAB / "segment_recommendations.csv", index=False)
    checks = sensitivity(df, names)
    checks.to_csv(TAB / "ranking_sensitivity.csv", index=False)
    demographic_profile(df, names).to_csv(TAB / "segment_demographics.csv", index=False)
    print(recommendations[["Objective", "Rank", "Segment", "Score"]].to_string(index=False))
    print(checks.to_string(index=False))


if __name__ == "__main__":
    main()
