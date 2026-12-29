"""Bhavishya's integration checks. Synthetic fixtures never become project outputs."""
from pathlib import Path
import json
import shutil

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.cluster import KMeans
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from dashboard.integration import (
    IntegrationError, attach_segments, centroid_contributions, get_customer,
    load_bundle, normalize, pca_projection, profiles, rank_segments, read_cleaned,
    weighted_preview, OBJECTIVES,
)

ROOT = Path(__file__).resolve().parents[1]
CLEAN = ROOT / "data/processed/customers_cleaned.csv"

@pytest.fixture
def fixture_root(tmp_path):
    """Small deterministic, synthetic test-only data with deliberately separated clusters."""
    p=tmp_path/"data/processed"
    p.mkdir(parents=True)
    (tmp_path/"models").mkdir()
    df=pd.DataFrame({
        "ID":[str(i) for i in range(10,18)],
        "Total_Spending":[12,15,20,18,800,900,950,850],
        "Total_Purchases":[1,2,2,3,14,16,19,18],
        "Recency":[87,91,78,82,5,8,7,9],
        "Response":[0,0,1,0,1,1,0,1],
        "NumWebPurchases":[1,1,1,2,7,8,9,8],
        "NumCatalogPurchases":[0,0,0,1,3,4,5,4],
        "NumStorePurchases":[0,1,1,0,4,4,5,6],
        "Income":[20000,21000,22000,21500,75000,80000,83000,81000],
    })
    df.to_csv(p/"customers_cleaned.csv",index=False)
    features=["Total_Spending","Total_Purchases","Recency"]
    model=Pipeline([("scaler",StandardScaler()),("kmeans",KMeans(n_clusters=2,random_state=42,n_init=10))]).fit(df[features])
    segmented=df.copy()
    segmented["Cluster"]=model.predict(df[features])
    # Deliberately reverse row order to test identifier joins.
    segmented.iloc[::-1].to_csv(p/"customers_segmented.csv",index=False)
    joblib.dump(model,tmp_path/"models/clustering_pipeline.pkl")
    (tmp_path/"models/model_metadata.json").write_text(json.dumps({"feature_names":features}))
    return tmp_path

def test_missing_clean_file(tmp_path):
    with pytest.raises(IntegrationError, match="Missing"):
        load_bundle(tmp_path)

def test_real_cleaned_data():
    if not CLEAN.exists():pytest.skip("Run inside actual project after Avila's handoff.")
    d=read_cleaned(CLEAN)
    assert d.ID.nunique()==len(d)
    assert d.Response.isin([0,1]).all()
    assert d.Total_Spending.ge(0).all()

def test_missing_model_is_pending(fixture_root):
    (fixture_root/"models/clustering_pipeline.pkl").unlink()
    b=load_bundle(fixture_root)
    assert not b.verified_model and any("Awaiting Parvathy" in msg for msg in b.messages)

def test_duplicate_ids_rejected(fixture_root):
    d=read_cleaned(fixture_root/"data/processed/customers_cleaned.csv")
    s=d.assign(Cluster=0)
    s=pd.concat([s,s.iloc[0:1]])
    with pytest.raises(IntegrationError,match="unique"):
        attach_segments(d,s)

def test_wrong_id_coverage_rejected(fixture_root):
    d=read_cleaned(fixture_root/"data/processed/customers_cleaned.csv")
    with pytest.raises(IntegrationError,match="ID coverage"):
        attach_segments(d,d.iloc[:-1].assign(Cluster=0))

def test_join_model_and_prediction_agree(fixture_root):
    b=load_bundle(fixture_root)
    assert b.verified_model,b.messages
    assert b.segmented.ID.tolist()==b.cleaned.ID.tolist()
    assert profiles(b.segmented).Customer_Count.sum()==len(b.cleaned)

def test_bad_stored_cluster_detected(fixture_root):
    p=fixture_root/"data/processed/customers_segmented.csv"
    s=pd.read_csv(p);s.loc[0,"Cluster"]=99;s.to_csv(p,index=False)
    b=load_bundle(fixture_root)
    assert not b.verified_model and any("do not match" in msg for msg in b.messages)

def test_unknown_customer(fixture_root):
    b=load_bundle(fixture_root)
    with pytest.raises(IntegrationError,match="not found"):
        get_customer(b.cleaned,"unknown")

def test_explanation_margin(fixture_root):
    b=load_bundle(fixture_root)
    result=centroid_contributions(b,b.cleaned.ID.iloc[0])
    assert np.isclose(result["contributions"].Contribution.sum(),result["distance_margin"])
    assert result["assigned_cluster"]==get_customer(b.segmented,b.cleaned.ID.iloc[0]).Cluster

def test_pca_matches_rows(fixture_root):
    b=load_bundle(fixture_root)
    result=pca_projection(b)
    assert len(result)==len(b.cleaned)
    assert np.isfinite(result[["PC1","PC2"]]).all().all()

def test_zero_weights_rejected(fixture_root):
    profile=profiles(load_bundle(fixture_root).segmented)
    with pytest.raises(IntegrationError,match="at least one"):
        weighted_preview(profile,{k:0 for k in OBJECTIVES["Retention"]},"Retention")

def test_weights_change_ranking(fixture_root):
    profile=profiles(load_bundle(fixture_root).segmented)
    weights={k:0 for k in OBJECTIVES["Retention"]}
    weights["Total_Spending"]=100
    a=weighted_preview(profile,weights,"Retention")
    weights["Total_Spending"]=0;weights["Recency"]=100
    b=weighted_preview(profile,weights,"Re-engagement")
    assert a.Cluster.iloc[0]!=b.Cluster.iloc[0]
    assert a.Score.between(0,100).all()
    assert np.allclose(a.filter(regex="_Contribution$").sum(axis=1),a.Score)

def test_no_variation_neutral():
    assert normalize(pd.Series([5,5])).tolist()==[50,50]

def test_streamlit_pages_real():
    if not CLEAN.exists():pytest.skip("Actual project data required.")
    from streamlit.testing.v1 import AppTest
    app=AppTest.from_file(str(ROOT/"app.py"),default_timeout=30).run()
    assert not app.exception
    for page in ["Customer Segments","Customer Explorer","Explainable AI","Marketing Decisions","Model Evaluation","Executive Overview"]:
        app.radio[0].set_value(page).run()
        assert not app.exception, (page, app.exception)
    app.radio[0].set_value("Customer Explorer").run()
    app.text_input[0].set_value("not-a-customer").run()
    assert any("not found" in error.value for error in app.error)

def test_streamlit_full_model_fixture(fixture_root):
    """Integration screen test with test-only model; never delivered as team results."""
    from streamlit.testing.v1 import AppTest
    appfile=fixture_root/"app.py"
    shutil.copyfile(ROOT/"app.py",appfile)
    app=AppTest.from_file(str(appfile),default_timeout=30).run()
    assert not app.exception
    for page in ["Customer Segments","Customer Explorer","Explainable AI","Marketing Decisions","Model Evaluation"]:
        app.radio[0].set_value(page).run()
        assert not app.exception, (page, app.exception)
    app.radio[0].set_value("Marketing Decisions").run()
    for slider in app.slider:
        slider.set_value(0)
    app.run()
    assert any("at least one" in error.value for error in app.error)

def test_team_xai_adapter(fixture_root, monkeypatch):
    from dashboard import integration
    b=load_bundle(fixture_root)
    customer_id=b.cleaned.ID.iloc[0]
    expected=centroid_contributions(b,customer_id)
    def teammate(pipeline,customer_features,features):
        assert pipeline is b.pipeline
        assert list(customer_features.columns)==features==b.features
        return expected
    monkeypatch.setattr(integration,"team_callable",lambda module,name: teammate)
    actual=integration.explain_customer(b,customer_id)
    assert actual["source"]=="Manideep's explanation module"
    assert actual["assigned_cluster"]==expected["assigned_cluster"]

def test_team_decision_adapter(fixture_root, monkeypatch):
    from dashboard import integration
    p=profiles(load_bundle(fixture_root).segmented)
    weights=OBJECTIVES["Retention"]
    def teammate(profile,weights,objective):
        return weighted_preview(profile,weights,objective)
    monkeypatch.setattr(integration,"team_callable",lambda module,name: teammate)
    ranked,source=rank_segments(p,weights,"Retention")
    assert source=="Manideep's decision engine"
    assert set(ranked.Cluster)==set(p.Cluster)
