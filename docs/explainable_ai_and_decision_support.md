# Explainable AI and Marketing Decision Support

**Author:** Galipelli Manideep

## 1. Purpose

This part explains the K-Means segments produced by the machine-learning workstream and turns them into a transparent, adjustable segment ranking. It uses the saved pipeline in `models/`; no second model is trained.

## 2. Segments

Names are derived from the saved centroids. A segment is "high" or "low" when its spending centroid is at least 0.5 standard deviations from the average customer, and the most over-used channel supplies the suffix. The 0.5 threshold is a naming convention, not a statistical test.

| Cluster | Name | Customers | Mean spending | Mean purchases | Campaigns accepted | Days since last purchase |
|---|---|---:|---:|---:|---:|---:|
| 0 | Low-spend, infrequent | 1,022 | 94 | 5.8 | 3.0% | 50 |
| 1 | High-value, catalogue-leaning | 588 | 1,431 | 20.3 | 16.9% | 52 |
| 2 | Mid-value, web-leaning | 630 | 665 | 16.3 | 5.9% | 46 |

Recency is nearly the same in every segment, so no segment is described as inactive. Long-inactive customers (top quarter of recency, 74 days or more) exist in all three and are listed individually instead.

## 3. Explaining one customer

With standardised features *z*, assigned centroid *a* and nearest alternative centroid *b*, each feature contributes:

`contribution = (z - b)² - (z - a)²`

Positive values favour the assigned segment and negative values favour the alternative. The contributions add up to the difference between the two squared distances, so nothing is approximated.

An assignment is called "less clearly separated" when the distance to its own centroid is at least 90% of the distance to the alternative. This applies to 189 of 2,240 customers (8.4%). The ratio is not a probability.

**Fidelity checks:** the nearest centroid equals the model's prediction for all 2,240 customers, and contributions sum to the margin within floating-point error.

SHAP was not used. It would need a surrogate classifier and would explain that classifier, while the distance method explains K-Means directly.

## 4. Ranking segments

| Criterion | Source | Balanced weight |
|---|---|---:|
| Campaign response | Share of the six recorded campaigns accepted | 30% |
| Spending | `Total_Spending` | 25% |
| Purchase frequency | `Total_Purchases` (web, catalogue, store) | 25% |
| Recency | `Recency`, reversed so recent scores higher | 20% |

1. Each customer gets a 0-100 percentile on each criterion. Equal values share a percentile.
2. A segment scores the average percentile of its customers; 50 is average.
3. Criteria where lower is better are reversed (100 minus score).
4. The final score is the weighted average. Weights are rescaled to sum to 1.

**Why not min-max scaling?** With three segments, min-max always gives one segment 0 and another 100. The recency gap of about 5 days would count as much as a fifteen-fold spending gap. It is kept only as a comparison.

**Edge cases:** negative, non-numeric, incomplete or all-zero weights are rejected. Tied segments share a rank. Customers missing a criterion are left out of that criterion, and a segment with no data for it raises an error.

### Results

| Objective | First | Second | Third | First-place segment also leads under random weights |
|---|---|---|---|---:|
| Balanced | High-value (69.8) | Mid-value (56.8) | Low-spend (34.4) | 98.7% |
| Retention | High-value (74.8) | Mid-value (59.2) | Low-spend (30.1) | 98.7% |
| Increase frequency | Low-spend (54.9) | High-value (46.2) | Mid-value (45.6) | 35.1% |
| Re-engagement | High-value (67.0) | Mid-value (53.5) | Low-spend (38.0) | 100% |

The last column uses 5,000 random weightings. The increase-frequency ranking is **sensitive to the weights**: the high-value segment leads in 62.5% of random weightings. It should be treated as a judgement call.

The objective weights other than "balanced" are proposals and need team agreement.

## 5. Responsible use

- **Advisory only.** Recommendations are fixed rules linked to observed profiles. They do not predict response or prove uplift. A manager decides.
- **Fairness.** Demographics are not used by the model or ranking, but segments still differ: 32% of high-value customers have children at home, against 88% of low-spend and 83% of mid-value customers. Different offers can therefore affect these groups differently. See `outputs/tables/segment_demographics.csv`.
- **Indirect use of demographics.** Income was imputed for 25 customers using education and marital status. Their explanations say the income is estimated.
- **Privacy.** Customer-level output should be limited to people who need it, and should show the ID and model features only.
- **Representativeness.** This is one historical dataset and may not represent other markets or current customers.
- **Model limits.** Three clusters were chosen for usefulness; two clusters had a higher silhouette score (0.41 against 0.31). Segments are overlapping groups, not natural types.

## 6. Dashboard handoff

```python
from src import explainability as xai, decision_engine as de

pipe, features = xai.load_model()
df = xai.load_segmented(pipe, features)

result = xai.explain_customer_id(5524, df, pipe, features)
ranking = de.recommend(df, pipe, features, objective="retention",
                       weights={"campaign_response": 20, "spending": 40,
                                "purchase_frequency": 30, "recency": 10})
```

| Function | Returns |
|---|---|
| `xai.explain_customer_id(id, df, pipe, features)` | Dict: `segment`, `alternative_segment`, `margin`, `close_assignment`, `contributions` (table), `reasons`, `counter_evidence`, `clarity`, `notes`, `text` |
| `xai.explain_segments(df, pipe, features)` | One row per segment and feature |
| `xai.plot_heatmap`, `plot_centroids`, `plot_contributions` | Matplotlib figures for `st.pyplot` |
| `de.OBJECTIVES` | Objectives with descriptions and default weights |
| `de.rank_segments(df, objective, weights, names)` | Ranking with `_score` and `_points` for each criterion |
| `de.recommend(df, pipe, features, objective, weights)` | Ranking with recommendation, evidence and limitation |
| `de.long_inactive_customers(df, cluster)` | IDs for reactivation |

Show the message to the user when these raise `ValueError` (bad weights or features), `KeyError` (unknown ID) or `FileNotFoundError` (missing file).

## 7. Reproducing

```bash
python -m src.explainability
python -m src.decision_engine
python -m pytest tests
```

`load_segmented` reads `data/processed/customers_segmented.csv` and checks that every label matches the saved model. If the file is absent, it labels the cleaned data with the saved model instead. The model was saved with scikit-learn 1.6.1 while `requirements.txt` pins 1.10.0; results match, but re-saving it under the pinned version would remove the warning.
