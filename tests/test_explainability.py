import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import src.explainability as xai


def test_model_reproduces_the_delivered_profiles(customers):
    """The handed-over model still gives the cluster sizes and means it was delivered with."""
    delivered = pd.read_csv(xai.TAB / "cluster_profiles.csv", index_col="Cluster")
    assert customers.Cluster.value_counts().sort_index().tolist() == delivered.customers.tolist()
    means = customers.groupby("Cluster").Total_Spending.mean().round(2)
    assert np.allclose(means, delivered.Total_Spending_mean)


def test_every_explanation_matches_the_model_prediction(model, customers):
    pipe, features = model
    summary, _ = xai.contribution_matrix(customers, pipe, features)
    assert (summary.Cluster == pipe.predict(customers[features])).all()
    assert (summary.Alternative != summary.Cluster).all()
    distances = np.sort(pipe.transform(customers[features]), axis=1)
    assert np.allclose(np.sqrt(summary.Sq_Distance_Assigned), distances[:, 0])
    assert np.allclose(np.sqrt(summary.Sq_Distance_Alternative), distances[:, 1])


def test_contributions_sum_to_the_margin(model, customers):
    summary, contributions = xai.contribution_matrix(customers, *model)
    assert np.allclose(contributions.sum(axis=1), summary.Margin)
    assert (summary.Margin >= 0).all()


def test_sign_agrees_with_original_unit_closeness(model, customers):
    for i in customers.sample(50, random_state=1).index:
        t = xai.explain_customer(customers.loc[i], *model)["contributions"]
        nearer_own = (t.Customer_Value - t.Assigned_Average).abs() < (t.Customer_Value - t.Alternative_Average).abs()
        assert (nearer_own == (t.Contribution > 0)).all()


def test_input_order_does_not_matter(model, customers):
    pipe, features = model
    row = customers.iloc[0]
    a = xai.explain_customer(row[features].to_dict(), pipe, features)
    b = xai.explain_customer(row[features[::-1]].to_dict(), pipe, features)
    assert a["text"] == b["text"] and a["margin"] == b["margin"]


@pytest.mark.parametrize("bad", [np.nan, None, "unknown", np.inf])
def test_missing_or_invalid_value_is_rejected(model, customers, bad):
    row = customers.iloc[0].copy()
    row["Income"] = bad
    with pytest.raises(ValueError, match="Income"):
        xai.explain_customer(row, *model)


def test_absent_feature_and_unknown_id_are_rejected(model, customers):
    with pytest.raises(ValueError, match="Recency"):
        xai.explain_customer(customers.iloc[0].drop("Recency"), *model)
    with pytest.raises(KeyError, match="-1"):
        xai.explain_customer_id(-1, customers, *model)


def test_missing_model_file_is_reported(monkeypatch, tmp_path):
    monkeypatch.setattr(xai, "MODEL_PATH", tmp_path / "none.pkl")
    with pytest.raises(FileNotFoundError, match="none.pkl"):
        xai.load_model()


def test_exact_tie_is_flagged_and_uses_lowest_cluster():
    features = list(xai.LABELS)
    X = pd.DataFrame([[-1.0] * 6, [1.0] * 6], columns=features)
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("kmeans", KMeans(2, n_init=1, random_state=0))]).fit(X)
    e = xai.explain_customer(dict.fromkeys(features, 0.0), pipe, features)
    assert e["tie"] and e["close_assignment"] and e["cluster"] == 0
    assert "Exactly between" in e["clarity"]


def test_close_assignment_wording(model, customers):
    summary, _ = xai.contribution_matrix(customers, *model)
    close = xai.explain_customer(customers.loc[summary.Distance_Ratio.idxmax()], *model)
    clear = xai.explain_customer(customers.loc[summary.Distance_Ratio.idxmin()], *model)
    assert "Less clearly separated" in close["clarity"]
    assert "Clearly nearer" in clear["clarity"]


def test_imputed_income_is_disclosed(model, customers):
    imputed = customers[customers.Income_Imputed].iloc[0]
    observed = customers[~customers.Income_Imputed].iloc[0]
    assert any("estimated" in n for n in xai.explain_customer(imputed, *model)["notes"])
    assert not any("estimated" in n for n in xai.explain_customer(observed, *model)["notes"])


def test_segment_names_follow_observed_spending(model, customers):
    names = xai.name_segments(*model)
    spend = customers.groupby("Cluster").Total_Spending.mean()
    assert len(set(names.values())) == len(names)
    assert names[spend.idxmax()].startswith("High-value")
    assert names[spend.idxmin()].startswith("Low-spend")
