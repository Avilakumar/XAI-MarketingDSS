# Team handoff contract

**Dashboard owner:** Bhavishya Gottipati. This is a proposed interface, not a claim that the currently inspected repository already implements it. Confirm the contract with Parvathy and Manideep.

## Avila: existing files (verified)

- data/processed/customers_cleaned.csv — 2,240 rows, 34 columns, unique `ID`.
- Required fields: ID, Total_Spending, Total_Purchases, Recency, Response, NumWebPurchases, NumCatalogPurchases, NumStorePurchases.
- notebooks/rfm_segment_summary.csv — existing aggregate RFM summary.
- notebooks/customer_marketing_strategy_summary.csv — existing aggregate RFM strategies.
- The row-level RFM exports do not contain ID, so the dashboard does not infer a customer-level RFM segment by row position.

## Parvathy: model files

| Path | Required contents |
|---|---|
| data/processed/customers_segmented.csv | ID, Cluster; optional additional original-scale feature columns. IDs must match cleaned CSV exactly once. |
| models/clustering_pipeline.pkl | Trusted fitted scikit-learn Pipeline: preprocessing transformation(s) then fitted KMeans. It must predict the stored Cluster labels using the model feature order. |
| models/model_metadata.json | Ordered feature_names list; recommended additional k, random_state, sklearn_version, model_version and training procedure. |
| outputs/tables/model_evaluation.csv | k, inertia, silhouette, stability_ari if available. Additional Davies-Bouldin and Calinski-Harabasz columns welcome. |

Example schema only, not project results:

```json
{"feature_names": ["Income", "Total_Spending", "Recency", "NumWebPurchases", "NumStorePurchases", "NumCatalogPurchases"]}
```

Use the actual selected training columns, not necessarily this example. If the pipeline was trained with a DataFrame, its feature_names_in_ must match the metadata. Bundle the fitted scaling and other transformations; do not save only the bare estimator. If a separate scaler and K-Means object were saved, Parvathy should export the complete fitted Pipeline. The dashboard will reject missing/duplicated IDs, unmatched row sets, incompatible features and any mismatch between stored and predicted cluster labels.

Suggested export interface (Parvathy's responsibility; use actual fitted objects):

```python
import json
from pathlib import Path
import joblib
Path("models").mkdir(exist_ok=True)
joblib.dump(fitted_pipeline, "models/clustering_pipeline.pkl")
Path("models/model_metadata.json").write_text(
    json.dumps({"feature_names": actual_feature_names}, indent=2)
)
```

Do not load joblib or pickle files from untrusted sources. Match scikit-learn and other model-training versions.

## Manideep: explainability module

**File:** src/explainability.py

Expected callable:

```python
def explain_customer(pipeline, customer_features, feature_names):
    # customer_features: exactly one DataFrame row, ordered as feature_names.
    # Return the actual explanations from the supplied model.
    return {
        "assigned_cluster": assigned_cluster,
        "alternative_cluster": alternative_cluster,
        "contributions": contributions,
        "explanation": explanation_text,
        # Optional: "distance_margin": actual_margin,
    }
```

`contributions` must be a DataFrame or records with `Feature` (transformed feature name) and `Contribution` (signed numeric value). The sign convention is positive favours assigned cluster and negative favours nearest alternative. State if using a different explanation method and coordinate corresponding chart labeling. Use the same pipeline and identity. The app verifies the assigned cluster and finite contribution values.

The dashboard can use a direct centroid-distance diagnostic as a temporary fallback when this module is absent, with a prominent source label. It is not a substitute for Manideep's contribution. If the file exists but has an incompatible contract, fix it rather than silently switching methods.

## Manideep: marketing decision engine

**File:** src/decision_engine.py

Expected callable:

```python
def rank_segments(profiles, weights, objective):
    # profiles: one row per Cluster, with Customer_Count and original-scale means:
    # Total_Spending, Total_Purchases, Recency, Response and channel counts.
    # Response is a rate 0..1. Recency is days; objective determines direction.
    # weights: dict of nonnegative weights for the four fields below.
    # objective: "Retention", "Increase purchases" or "Re-engagement".
    # Return a DataFrame with the required columns (below).
    ...
```

Required output columns: Cluster, Score (0–100), Recommendation (text), Total_Spending_Contribution, Total_Purchases_Contribution, Response_Contribution, Recency_Contribution. Contributions must be numerical and sum to Score within floating-point tolerance. Exactly one row per original cluster; all clusters must be covered.

The app normalizes slider weights in its clearly labelled weighted-score preview, which is used only while Manideep's module is absent. If the decision engine exists, it uses the real module and validates its response. The final demonstration must use Manideep's implementation. Explain the normalization, recency direction, and tie policy in the report. Scores are prioritization measures, not predicted ROI.

## Final acceptance

- New outputs arrive in the exact paths, with feature order and model versions confirmed.
- Run tests after merging, then open all six dashboard pages.
- Model Evaluation confirms all stored labels equal predictions.
- Explainable AI indicates Manideep's module and shows real signed contributions.
- Marketing Decisions indicates Manideep's engine; ranking recomputes when weights change.
- All-zero weights and unknown customer IDs show clear errors.
- Record/export manager decision; verify the JSON contains the selected segment, objective, weights and ranking.
- Confirm actual labels/metrics, remove any temporary screenshots, and record final results.
