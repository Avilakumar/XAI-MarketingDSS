import numpy as np
import pandas as pd
import pytest

import src.decision_engine as de

EQUAL = dict.fromkeys(de.CRITERIA, 1)


def toy(**overrides):
    """Two segments of two customers; segment 1 spends and buys more."""
    data = {c: [0, 0, 0, 0] for c in de.CAMPAIGNS}
    data.update(Cluster=[0, 0, 1, 1], Total_Spending=[10, 20, 30, 40],
                Total_Purchases=[1, 2, 3, 4], Recency=[10, 10, 10, 10])
    data.update(overrides)
    return pd.DataFrame(data)


def test_scores_worked_by_hand():
    s = de.normalise(toy())
    # Percentiles of 4 ordered customers are 12.5, 37.5, 62.5, 87.5.
    assert s["spending"].tolist() == [25, 75]
    r = de.rank_segments(toy(), weights=dict(campaign_response=0, spending=3, purchase_frequency=0, recency=1))
    assert r.Cluster.tolist() == [1, 0]
    assert r.Score.tolist() == [68.75, 31.25]  # 0.75*75 + 0.25*50, 0.75*25 + 0.25*50


@pytest.mark.parametrize("method", ["percentile", "minmax"])
def test_equal_values_score_fifty(method):
    s = de.normalise(toy(), method=method)
    assert (s["recency"] == 50).all() and (s["campaign_response"] == 50).all()


def test_recency_is_reversed_only_where_recent_is_better():
    df = toy(Recency=[5, 5, 90, 90])
    recent, inactive = de.normalise(df, low=["recency"]), de.normalise(df, low=[])
    assert recent.loc[0, "recency"] > recent.loc[1, "recency"]
    assert inactive.loc[0, "recency"] < inactive.loc[1, "recency"]
    assert "recency" not in de.OBJECTIVES["re_engagement"]["low"]


@pytest.mark.parametrize("weights, message", [
    (dict.fromkeys(de.CRITERIA, 0), "greater than zero"),
    ({**EQUAL, "spending": -1}, "negative"),
    ({**EQUAL, "spending": np.nan}, "finite"),
    ({"spending": 1}, "exactly"),
    ({**EQUAL, "age": 1}, "exactly"),
])
def test_invalid_weights_are_rejected(weights, message):
    with pytest.raises(ValueError, match=message):
        de.rank_segments(toy(), weights=weights)


def test_weight_scale_does_not_matter(customers):
    w = de.OBJECTIVES["balanced"]["weights"]
    a = de.rank_segments(customers, weights=w)
    b = de.rank_segments(customers, weights={k: v / 100 for k, v in w.items()})
    pd.testing.assert_frame_equal(a, b)


def test_ties_share_a_rank_in_cluster_order():
    r = de.rank_segments(toy(Total_Spending=[1] * 4, Total_Purchases=[1] * 4), weights=EQUAL)
    assert r.Rank.tolist() == [1, 1] and r.Cluster.tolist() == [0, 1]


def test_missing_values():
    partly = de.normalise(toy(Total_Spending=[10, np.nan, 30, 40]))
    assert partly.notna().all().all()
    with pytest.raises(ValueError, match="spending"):
        de.normalise(toy(Total_Spending=[np.nan, np.nan, 30, 40]))
    with pytest.raises(ValueError, match="Recency"):
        de.normalise(toy().drop(columns="Recency"))


def test_unknown_objective_is_rejected():
    with pytest.raises(ValueError, match="Unknown objective"):
        de.rank_segments(toy(), "profit")


@pytest.mark.parametrize("objective", de.OBJECTIVES)
def test_ranking_can_be_rebuilt_from_displayed_columns(customers, objective):
    r = de.rank_segments(customers, objective)
    w = de.validate_weights(de.OBJECTIVES[objective]["weights"])
    rebuilt = sum(r[f"{c}_score"] * w[c] for c in de.CRITERIA)
    assert np.allclose(rebuilt, r.Score)
    assert np.allclose(r[[f"{c}_points" for c in de.CRITERIA]].sum(axis=1), r.Score)
    assert r.Score.is_monotonic_decreasing and r.Score.between(0, 100).all()


def test_changing_weights_changes_the_ranking(customers):
    only = lambda c: {**dict.fromkeys(de.CRITERIA, 0), c: 1}
    by_spend = de.rank_segments(customers, weights=only("spending"))
    by_recency = de.rank_segments(customers, weights=only("recency"))
    assert by_spend.Cluster[0] == customers.groupby("Cluster").Total_Spending.mean().idxmax()
    assert by_recency.Cluster[0] == customers.groupby("Cluster").Recency.mean().idxmin()
    assert by_spend.Cluster[0] != by_recency.Cluster[0]


@pytest.mark.parametrize("objective", de.OBJECTIVES)
def test_recommendations_carry_evidence_and_limits(model, customers, objective):
    r = de.recommend(customers, *model, objective)
    assert sorted(r.Cluster) == sorted(customers.Cluster.unique())
    assert r[["Recommendation", "Evidence", "Limitation"]].notna().all().all()
    assert r.Limitation.str.contains("Advisory").all()
    for row in r.itertuples():
        assert len(de.long_inactive_customers(customers, row.Cluster)) == row.Long_Inactive_Customers


def test_demographics_do_not_affect_ranking(customers):
    changed = customers.assign(Year_Birth=1900, Education="x", Marital_Status="x", Total_Children=0)
    pd.testing.assert_frame_equal(de.rank_segments(customers), de.rank_segments(changed))
