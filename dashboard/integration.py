
"""XAI-MarketingDSS: Dashboard integration and data validation.
Dashboard and integration: Bhavishya Gottipati.
"""

from __future__ import annotations

import importlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd


# ==========================================================
# CONFIGURATION
# ==========================================================

REQUIRED = [
    "ID",
    "Total_Spending",
    "Total_Purchases",
    "Recency",
    "Response",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
]

PROFILE_FIELDS = [
    "Total_Spending",
    "Total_Purchases",
    "Recency",
    "Response",
    "NumWebPurchases",
    "NumCatalogPurchases",
    "NumStorePurchases",
    "Income",
]

PRODUCT_FIELDS = [
    "MntWines",
    "MntFruits",
    "MntMeatProducts",
    "MntFishProducts",
    "MntSweetProducts",
    "MntGoldProds",
]

FEATURE_KEYS = (
    "feature_names",
    "features",
    "feature_columns",
    "feature_order",
)

OBJECTIVES = {
    "balanced": dict(
        campaign_response=30,
        spending=25,
        purchase_frequency=25,
        recency=20,
    ),
    "retention": dict(
        campaign_response=15,
        spending=40,
        purchase_frequency=30,
        recency=15,
    ),
    "increase_frequency": dict(
        campaign_response=25,
        spending=15,
        purchase_frequency=40,
        recency=20,
    ),
    "re_engagement": dict(
        campaign_response=20,
        spending=25,
        purchase_frequency=15,
        recency=40,
    ),
}

OBJECTIVE_LABELS = {
    "balanced": "Balanced",
    "retention": "Retention",
    "increase_frequency": "Increase purchase frequency",
    "re_engagement": "Re-engagement",
}

LABELS = {
    "Total_Spending": "Spending",
    "Total_Purchases": "Purchases",
    "Response": "Historical response",
    "Recency": "Recency (days)",
    "NumWebPurchases": "Web purchases",
    "NumCatalogPurchases": "Catalogue purchases",
    "NumStorePurchases": "Store purchases",
    "Income": "Income",
    "campaign_response": "Campaign acceptance",
    "spending": "Spending",
    "purchase_frequency": "Purchase frequency",
    "recency": "Recency (days)",
}


# ==========================================================
# CUSTOM EXCEPTION
# ==========================================================

class IntegrationError(ValueError):
    pass


# ==========================================================
# DATA LOADING AND VALIDATION
# ==========================================================

def read_csv(path: Path) -> pd.DataFrame:

    try:
        df = pd.read_csv(path, dtype={"ID": "string"})

    except Exception as exc:
        raise IntegrationError(
            f"Cannot read {path.name}: {exc}"
        ) from exc

    if df.empty:
        raise IntegrationError(f"{path.name} is empty.")

    return df


def check_columns(
    df: pd.DataFrame,
    cols: list[str],
    name: str,
) -> None:

    missing = [c for c in cols if c not in df]

    if missing:
        raise IntegrationError(
            f"{name} missing columns: {', '.join(missing)}"
        )


def check_ids(
    df: pd.DataFrame,
    name: str,
) -> pd.DataFrame:

    check_columns(df, ["ID"], name)

    df = df.copy()

    df["ID"] = df["ID"].astype("string").str.strip()

    if (
        df["ID"].isna().any()
        or df["ID"].eq("").any()
        or df["ID"].duplicated().any()
    ):
        raise IntegrationError(
            f"{name} must have nonempty, unique customer IDs."
        )

    return df


def read_cleaned(path: Path) -> pd.DataFrame:

    if not path.is_file():
        raise IntegrationError(
            f"Missing {path}. Run Avila's preprocessing first."
        )

    data = check_ids(read_csv(path), path.name)

    check_columns(data, REQUIRED, path.name)

    numeric = [
        c for c in REQUIRED if c != "ID"
    ] + [
        c for c in ["Income", *PRODUCT_FIELDS]
        if c in data
    ]

    for c in numeric:

        values = pd.to_numeric(data[c], errors="coerce")

        if (
            not np.isfinite(values.to_numpy(dtype=float)).all()
            or (values < 0).any()
        ):
            raise IntegrationError(
                f"Invalid or missing values in {c}. "
                "Ask Avila to validate the data."
            )

        data[c] = values

    if not data["Response"].isin([0, 1]).all():
        raise IntegrationError(
            "Response must contain only 0 and 1."
        )

    return data


# ==========================================================
# CUSTOMER SEGMENTATION INTEGRATION
# ==========================================================

def attach_segments(
    cleaned: pd.DataFrame,
    segmented: pd.DataFrame,
) -> pd.DataFrame:

    segmented = check_ids(
        segmented,
        "customers_segmented.csv",
    )

    check_columns(
        segmented,
        ["Cluster"],
        "customers_segmented.csv",
    )

    if set(cleaned.ID) != set(segmented.ID):
        raise IntegrationError(
            "Segmented and cleaned files have different "
            "customer ID coverage."
        )

    if segmented["Cluster"].isna().any():
        raise IntegrationError(
            "The segmented file has missing cluster labels."
        )

    extras = [
        c for c in segmented
        if c != "ID" and c not in cleaned.columns
    ]

    if "Cluster" not in extras:
        raise IntegrationError(
            "Cleaned data must not already contain Cluster."
        )

    data = cleaned.merge(
        segmented[["ID", *extras]],
        on="ID",
        validate="one_to_one",
        sort=False,
    )

    data["Cluster"] = data["Cluster"].astype(str)

    return data


def profiles(data: pd.DataFrame) -> pd.DataFrame:

    check_columns(
        data,
        ["Cluster", *REQUIRED[1:]],
        "segmented data",
    )

    cols = [
        c for c in PROFILE_FIELDS
        if c in data
    ]

    grouped = data.groupby(
        "Cluster",
        sort=True,
        observed=True,
    )

    out = grouped[cols].mean().reset_index()

    out.insert(
        1,
        "Customer_Count",
        grouped.size().reindex(out["Cluster"]).to_numpy(),
    )

    return out


# ==========================================================
# DATA AND MODEL BUNDLE
# ==========================================================

@dataclass
class Bundle:

    root: Path
    cleaned: pd.DataFrame

    segmented: pd.DataFrame | None = None
    rfm: pd.DataFrame | None = None
    strategies: pd.DataFrame | None = None
    evaluation: pd.DataFrame | None = None

    pipeline: Any = None

    features: list[str] = field(default_factory=list)

    verified_model: bool = False

    messages: list[str] = field(default_factory=list)


def _optional_csv(
    root: Path,
    relative: str,
    messages: list[str],
) -> pd.DataFrame | None:

    path = root / relative

    if not path.exists():
        return None

    try:
        return read_csv(path)

    except IntegrationError as exc:

        messages.append(str(exc))

        return None


# ==========================================================
# MODEL LOADING AND VERIFICATION
# ==========================================================

def _load_model(bundle: Bundle) -> None:

    metadata = bundle.root / "models/model_metadata.json"

    model = bundle.root / "models/clustering_pipeline.pkl"

    if not metadata.is_file() or not model.is_file():

        bundle.messages.append(
            "Awaiting Parvathy: "
            "models/clustering_pipeline.pkl and "
            "models/model_metadata.json."
        )

        return

    if bundle.segmented is None:

        bundle.messages.append(
            "Cannot verify model assignments until "
            "customers_segmented.csv is available."
        )

        return

    try:

        info = json.loads(
            metadata.read_text(encoding="utf-8")
        )

        feature_names = next(
            (
                info[k]
                for k in FEATURE_KEYS
                if k in info
            ),
            None,
        )

        if (
            not isinstance(feature_names, list)
            or not feature_names
            or not all(
                isinstance(x, str)
                for x in feature_names
            )
        ):
            raise IntegrationError(
                "Metadata must provide ordered feature names."
            )

        if (
            len(set(feature_names)) != len(feature_names)
            or "ID" in feature_names
            or "Cluster" in feature_names
        ):
            raise IntegrationError(
                "Model feature list contains duplicate "
                "or forbidden ID/Cluster columns."
            )

        check_columns(
            bundle.segmented,
            feature_names,
            "model input data",
        )

        import sklearn

        training_version = info.get("sklearn_version")

        if (
            training_version
            and sklearn.__version__ != training_version
        ):
            bundle.messages.append(
                f"Model trained with scikit-learn "
                f"{training_version}; installed "
                f"{sklearn.__version__}. "
                "Use the training version before the final demo."
            )

        # Only load trusted team-generated model files.
        pipeline = joblib.load(model)

        if not hasattr(pipeline, "predict"):
            raise IntegrationError(
                "The saved artifact is not a prediction pipeline."
            )

        trained_names = getattr(
            pipeline,
            "feature_names_in_",
            None,
        )

        if (
            trained_names is not None
            and list(trained_names) != feature_names
        ):
            raise IntegrationError(
                "Pipeline feature names/order differ from metadata."
            )

        predicted = pipeline.predict(
            bundle.segmented[feature_names]
        )

        if not np.array_equal(
            np.asarray(predicted).astype(str),
            bundle.segmented.Cluster.to_numpy(dtype=str),
        ):
            raise IntegrationError(
                "Stored clusters do not match pipeline "
                "predictions for every customer."
            )

        bundle.features = feature_names

        bundle.pipeline = pipeline

        bundle.verified_model = True

    except Exception as exc:

        bundle.messages.append(
            f"Model verification failed: {exc}"
        )


# ==========================================================
# LOAD COMPLETE PROJECT DATA
# ==========================================================

def load_bundle(root: Path) -> Bundle:

    root = Path(root)

    bundle = Bundle(
        root=root,
        cleaned=read_cleaned(
            root / "data/processed/customers_cleaned.csv"
        ),
    )

    seg = _optional_csv(
        root,
        "data/processed/customers_segmented.csv",
        bundle.messages,
    )

    if seg is not None:

        try:
            bundle.segmented = attach_segments(
                bundle.cleaned,
                seg,
            )

        except IntegrationError as exc:
            bundle.messages.append(str(exc))

    else:

        bundle.messages.append(
            "Awaiting Parvathy: "
            "data/processed/customers_segmented.csv."
        )

    bundle.rfm = _optional_csv(
        root,
        "notebooks/rfm_segment_summary.csv",
        bundle.messages,
    )

    bundle.strategies = _optional_csv(
        root,
        "notebooks/customer_marketing_strategy_summary.csv",
        bundle.messages,
    )

    bundle.evaluation = _optional_csv(
        root,
        "outputs/tables/model_evaluation.csv",
        bundle.messages,
    )

    if bundle.rfm is not None:

        try:

            check_columns(
                bundle.rfm,
                [
                    "Customer_Segment",
                    "Customer_Count",
                    "Average_Recency",
                    "Average_Frequency",
                    "Average_Spending",
                ],
                "RFM summary",
            )

            if (
                bundle.rfm.Customer_Segment.isna().any()
                or bundle.rfm.Customer_Segment.duplicated().any()
            ):
                raise IntegrationError(
                    "Invalid RFM segment labels."
                )

            for c in [
                "Customer_Count",
                "Average_Recency",
                "Average_Frequency",
                "Average_Spending",
            ]:

                vals = pd.to_numeric(
                    bundle.rfm[c],
                    errors="coerce",
                )

                if (
                    not np.isfinite(
                        vals.to_numpy(dtype=float)
                    ).all()
                    or (vals < 0).any()
                ):
                    raise IntegrationError(
                        f"Invalid RFM summary field {c}."
                    )

                bundle.rfm[c] = vals

            if bundle.rfm.Customer_Count.sum() != len(
                bundle.cleaned
            ):
                raise IntegrationError(
                    "RFM summary total does not match "
                    "cleaned customer count."
                )

        except IntegrationError as exc:

            bundle.messages.append(str(exc))

            bundle.rfm = None

    _load_model(bundle)

    return bundle


# ==========================================================
# CUSTOMER SEARCH
# ==========================================================

def get_customer(
    data: pd.DataFrame,
    customer_id: str,
) -> pd.Series:

    match = data.loc[
        data.ID.eq(str(customer_id).strip())
    ]

    if len(match) != 1:
        raise IntegrationError(
            f"Customer ID {customer_id!r} "
            "was not found or is not unique."
        )

    return match.iloc[0]


# ==========================================================
# TEAM MODULE IMPORT
# ==========================================================

def team_callable(module: str, name: str):

    try:

        mod = importlib.import_module(module)

    except ModuleNotFoundError as exc:

        if (
            exc.name == module
            or exc.name == module.split(".")[0]
        ):
            return None

        raise IntegrationError(
            f"{module} dependency missing: {exc}"
        ) from exc

    except Exception as exc:

        raise IntegrationError(
            f"Cannot import {module}: {exc}"
        ) from exc

    fn = getattr(mod, name, None)

    if not callable(fn):
        raise IntegrationError(
            f"{module} must define {name}(). "
            "See README_DASHBOARD.md."
        )

    return fn


# ==========================================================
# CENTROID-DISTANCE VALIDATION AND FALLBACK
# ==========================================================

def centroid_contributions(
    bundle: Bundle,
    customer_id: str,
) -> dict:

    if (
        not bundle.verified_model
        or bundle.segmented is None
    ):
        raise IntegrationError(
            "A verified trained K-Means pipeline is required."
        )

    p = bundle.pipeline

    if (
        not hasattr(p, "steps")
        or not hasattr(
            p.steps[-1][1],
            "cluster_centers_",
        )
    ):
        raise IntegrationError(
            "Fallback requires a scikit-learn "
            "K-Means Pipeline."
        )

    row = get_customer(
        bundle.segmented,
        customer_id,
    )

    input_df = bundle.segmented.loc[
        bundle.segmented.ID.eq(row.ID),
        bundle.features,
    ]

    transformer = p[:-1]

    transformed = transformer.transform(input_df)

    transformed = (
        transformed.toarray()
        if hasattr(transformed, "toarray")
        else np.asarray(transformed)
    )

    centroids = np.asarray(
        p.steps[-1][1].cluster_centers_
    )

    if len(centroids) < 2:
        raise IntegrationError(
            "At least two cluster centroids are required."
        )

    try:

        names = list(
            transformer.get_feature_names_out(
                bundle.features
            )
        )

    except (AttributeError, ValueError):

        if transformed.shape[1] != len(bundle.features):
            raise IntegrationError(
                "Transformed feature names are unavailable."
            )

        names = bundle.features

    if len(names) != transformed.shape[1]:
        raise IntegrationError(
            "Transformed feature names do not match "
            "model dimensions."
        )

    squared = (
        centroids - transformed[0]
    ) ** 2

    distance = squared.sum(axis=1)

    assigned = int(
        p.predict(input_df)[0]
    )

    alternative = int(
        min(
            (
                i for i in range(len(distance))
                if i != assigned
            ),
            key=lambda i: distance[i],
        )
    )

    contributions = (
        squared[alternative] - squared[assigned]
    )

    return {
        "assigned_cluster": str(assigned),

        "alternative_cluster": str(alternative),

        "contributions": pd.DataFrame(
            {
                "Feature": names,
                "Contribution": contributions,
            }
        ),

        "distance_margin": float(
            distance[alternative]
            - distance[assigned]
        ),

        "explanation": (
            "Positive contributions favour the assigned "
            "centroid over its closest alternative; "
            "negative contributions favour the alternative. "
            "Values are squared-distance differences, "
            "not probabilities."
        ),

        "source": (
            "Dashboard centroid-distance fallback "
            "(not Manideep's final XAI module)"
        ),
    }


# ==========================================================
# CORRECTED EXPLAINABLE AI INTEGRATION
# ==========================================================

def explain_customer(
    bundle: Bundle,
    customer_id: str,
) -> dict:

    if (
        not bundle.verified_model
        or bundle.segmented is None
    ):
        raise IntegrationError(
            "A verified K-Means pipeline and "
            "segmented dataset are required."
        )

    fn = team_callable(
        "src.explainability",
        "explain_customer",
    )

    if fn is None:
        return centroid_contributions(
            bundle,
            customer_id,
        )

    row = get_customer(
        bundle.segmented,
        customer_id,
    )

    try:

        # FIX: Customer record must be the first argument.
        # Passing the full row preserves Income_Imputed.
        result = fn(
            row,
            bundle.pipeline,
            bundle.features,
        )

    except Exception as exc:

        raise IntegrationError(
            f"Team explanation failed: {exc}"
        ) from exc

    required = [
        "cluster",
        "alternative_cluster",
        "contributions",
        "text",
        "margin",
        "segment",
        "alternative_segment",
        "notes",
        "counter_evidence",
        "clarity",
    ]

    if (
        not isinstance(result, dict)
        or any(c not in result for c in required)
    ):
        raise IntegrationError(
            "Explanation output is missing required fields."
        )

    if str(result["cluster"]) != str(row.Cluster):
        raise IntegrationError(
            "Explanation assignment disagrees "
            "with verified cluster."
        )

    contributions = pd.DataFrame(
        result["contributions"]
    ).copy()

    check_columns(
        contributions,
        ["Feature", "Contribution"],
        "explanation",
    )

    values = pd.to_numeric(
        contributions.Contribution,
        errors="coerce",
    )

    if (
        contributions.Feature.duplicated().any()
        or set(contributions.Feature) != set(bundle.features)
        or not np.isfinite(
            values.to_numpy(dtype=float)
        ).all()
    ):
        raise IntegrationError(
            "Explanation contains missing, duplicate "
            "or invalid feature contributions."
        )

    margin = float(result["margin"])

    if (
        not np.isfinite(margin)
        or not np.isclose(
            values.sum(),
            margin,
            atol=1e-8,
        )
    ):
        raise IntegrationError(
            "Explanation contributions do not sum "
            "to the documented distance margin."
        )

    reference = centroid_contributions(
        bundle,
        customer_id,
    )

    if (
        str(result["alternative_cluster"])
        != reference["alternative_cluster"]
        and not result.get("tie")
    ):
        raise IntegrationError(
            "Explanation alternative disagrees "
            "with model distances."
        )

    if not np.isclose(
        margin,
        reference["distance_margin"],
        atol=1e-8,
    ):
        raise IntegrationError(
            "Explanation margin disagrees "
            "with model distances."
        )

    contributions["Contribution"] = values

    # FIX: Map Manideep's output keys to dashboard keys.
    return {
        **result,

        "assigned_cluster": str(
            result["cluster"]
        ),

        "alternative_cluster": str(
            result["alternative_cluster"]
        ),

        "explanation": result["text"],

        "distance_margin": margin,

        "contributions": contributions,

        "source": "Manideep's explanation module",
    }


# ==========================================================
# CUSTOMER-LEVEL DATA FOR TEAM MODULES
# ==========================================================

def team_customer_data(
    bundle: Bundle,
) -> pd.DataFrame:

    if (
        not bundle.verified_model
        or bundle.segmented is None
    ):
        raise IntegrationError(
            "A verified K-Means pipeline and "
            "segmented dataset are required."
        )

    data = bundle.segmented.copy()

    labels = pd.to_numeric(
        data.Cluster,
        errors="raise",
    )

    if (
        not np.isfinite(labels).all()
        or not (labels % 1 == 0).all()
    ):
        raise IntegrationError(
            "K-Means cluster IDs must be integers."
        )

    data["Cluster"] = labels.astype(int)

    return data


# ==========================================================
# SEGMENT NAMES
# ==========================================================

def segment_names(bundle: Bundle) -> dict:

    fn = team_callable(
        "src.explainability",
        "name_segments",
    )

    if fn is None:

        return {
            str(c): f"Cluster {c}"
            for c in bundle.segmented.Cluster.unique()
        }

    try:

        return {
            str(c): str(name)
            for c, name in fn(
                bundle.pipeline,
                bundle.features,
            ).items()
        }

    except Exception as exc:

        raise IntegrationError(
            f"Cannot load team segment names: {exc}"
        ) from exc


# ==========================================================
# GLOBAL EXPLAINABLE AI
# ==========================================================

def global_explanations(
    bundle: Bundle,
) -> tuple[pd.DataFrame, pd.DataFrame]:

    data = team_customer_data(bundle)

    centroid_fn = team_callable(
        "src.explainability",
        "centroids",
    )

    explain_fn = team_callable(
        "src.explainability",
        "explain_segments",
    )

    if centroid_fn is None or explain_fn is None:
        raise IntegrationError(
            "Team global explanation functions are unavailable."
        )

    try:

        z, _ = centroid_fn(
            bundle.pipeline,
            bundle.features,
        )

        table = explain_fn(
            data,
            bundle.pipeline,
            bundle.features,
        )

    except Exception as exc:

        raise IntegrationError(
            f"Team global explanation failed: {exc}"
        ) from exc

    return z, table


# ==========================================================
# CORRECTED MARKETING DECISION ENGINE
# ==========================================================

def rank_segments(
    bundle: Bundle,
    weights: dict,
    objective: str,
) -> tuple[pd.DataFrame, str]:

    if objective not in OBJECTIVES:
        raise IntegrationError(
            "Unknown marketing objective."
        )

    keys = list(OBJECTIVES[objective])

    if (
        set(weights) != set(keys)
        or any(
            not np.isfinite(v) or v < 0
            for v in weights.values()
        )
        or sum(weights.values()) <= 0
    ):
        raise IntegrationError(
            "Weights must be nonnegative and "
            "at least one must be positive."
        )

    # FIX: Use individual customer-level data,
    # not aggregated segment profiles.
    data = team_customer_data(bundle)

    rank_fn = team_callable(
        "src.decision_engine",
        "rank_segments",
    )

    recommend_fn = team_callable(
        "src.decision_engine",
        "recommend",
    )

    if rank_fn is None or recommend_fn is None:
        raise IntegrationError(
            "Manideep's decision engine is unavailable. "
            "No substitute ranking is displayed."
        )

    try:

        names = {
            int(c): name
            for c, name in segment_names(bundle).items()
        }

        # FIX: Use correct argument names and order.
        ranking = pd.DataFrame(
            rank_fn(
                data,
                objective=objective,
                weights=dict(weights),
                names=names,
            )
        )

        # Obtain recommendations separately.
        advice = pd.DataFrame(
            recommend_fn(
                data,
                bundle.pipeline,
                bundle.features,
                objective=objective,
                weights=dict(weights),
            )
        )

    except Exception as exc:

        raise IntegrationError(
            f"Team decision engine failed: {exc}"
        ) from exc

    points = [
        f"{k}_points"
        for k in keys
    ]

    check_columns(
        ranking,
        [
            "Rank",
            "Cluster",
            "Segment",
            "Score",
            *points,
        ],
        "team ranking",
    )

    check_columns(
        advice,
        [
            "Cluster",
            "Recommendation",
            "Evidence",
            "Limitation",
        ],
        "team recommendations",
    )

    if (
        ranking.Cluster.duplicated().any()
        or advice.Cluster.duplicated().any()
        or set(ranking.Cluster) != set(data.Cluster)
        or set(advice.Cluster) != set(data.Cluster)
    ):
        raise IntegrationError(
            "Decision engine must rank and recommend "
            "for every cluster exactly once."
        )

    result = ranking.merge(
        advice[
            [
                "Cluster",
                "Recommendation",
                "Evidence",
                "Limitation",
            ]
        ],
        on="Cluster",
        validate="one_to_one",
    )

    values = pd.to_numeric(
        result.Score,
        errors="coerce",
    )

    contributions = result[points].apply(
        pd.to_numeric,
        errors="coerce",
    )

    if (
        not np.isfinite(values).all()
        or not values.between(0, 100).all()
    ):
        raise IntegrationError(
            "Decision engine scores must be "
            "finite values from 0 to 100."
        )

    if (
        not np.isfinite(
            contributions.to_numpy(dtype=float)
        ).all()
        or not np.allclose(
            contributions.sum(axis=1),
            values,
            atol=1e-4,
        )
    ):
        raise IntegrationError(
            "Decision engine contributions do not "
            "sum to its scores."
        )

    result[points] = contributions

    result["Cluster"] = result.Cluster.astype(str)

    result["Score"] = values

    return (
        result.sort_values(
            ["Rank", "Cluster"]
        ).reset_index(drop=True),

        "Manideep's decision engine",
    )


# ==========================================================
# PCA VISUALIZATION
# ==========================================================

def pca_projection(
    bundle: Bundle,
) -> pd.DataFrame:

    if (
        not bundle.verified_model
        or bundle.segmented is None
    ):
        raise IntegrationError(
            "PCA requires the verified model pipeline."
        )

    from sklearn.decomposition import PCA

    pipe = bundle.pipeline

    if not hasattr(pipe, "steps"):
        raise IntegrationError(
            "Saved pipeline must contain "
            "the transformation steps."
        )

    x = pipe[:-1].transform(
        bundle.segmented[bundle.features]
    )

    x = (
        x.toarray()
        if hasattr(x, "toarray")
        else np.asarray(x)
    )

    if x.shape[1] < 2:
        raise IntegrationError(
            "At least two transformed features are required."
        )

    p = PCA(n_components=2).fit_transform(x)

    return pd.DataFrame(
        {
            "PC1": p[:, 0],
            "PC2": p[:, 1],
            "Cluster": bundle.segmented.Cluster.to_numpy(),
        }
    )
