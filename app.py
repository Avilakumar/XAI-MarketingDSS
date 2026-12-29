
"""XAI-MarketingDSS | Streamlit interface
Dashboard and integration: Bhavishya Gottipati.

Run: python -m streamlit run app.py
"""

from pathlib import Path
import json

import pandas as pd
import plotly.express as px
import streamlit as st

from dashboard.integration import (
    LABELS,
    OBJECTIVES,
    OBJECTIVE_LABELS,
    PRODUCT_FIELDS,
    IntegrationError,
    explain_customer,
    get_customer,
    load_bundle,
    pca_projection,
    profiles,
    rank_segments,
    team_callable,
    global_explanations,
    segment_names,
)


# ==========================================================
# APPLICATION CONFIGURATION
# ==========================================================

ROOT = Path(__file__).resolve().parent

PAGES = [
    "Executive Overview",
    "Customer Segments",
    "Customer Explorer",
    "Explainable AI",
    "Marketing Decisions",
    "Model Evaluation",
]

PALETTE = [
    "#146E73",
    "#407BBA",
    "#D7A145",
    "#8867A9",
    "#C85C68",
    "#3C9C97",
    "#577C99",
    "#A9A145",
    "#886353",
]

st.set_page_config(
    page_title="XAI-MarketingDSS",
    page_icon=None,
    layout="wide",
)

st.markdown(
    """
    <style>
    [data-testid="stMainBlockContainer"] {
        max-width: 1440px;
        padding-top: 2rem;
    }

    [data-testid="stMetric"] {
        padding: 1rem 1.15rem;
        border: 1px solid #DCE5E9;
        border-radius: 12px;
        background: #FFFFFF;
    }

    [data-testid="stMetricLabel"] {
        color: #526977;
    }

    div[data-testid="stSidebar"] {
        border-right: 1px solid #DCE5E9;
    }

    h1 {
        letter-spacing: -0.035em;
    }

    h2, h3 {
        letter-spacing: -0.02em;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ==========================================================
# COMMON CHART FUNCTIONS
# ==========================================================

def chart(fig):

    fig.update_layout(
        template="plotly_white",
        margin=dict(l=12, r=12, t=30, b=14),
        font=dict(
            color="#243C4B",
            family="Arial",
        ),
        legend_title_text="",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hoverlabel=dict(bgcolor="white"),
        colorway=PALETTE,
    )

    fig.update_xaxes(showgrid=False)

    fig.update_yaxes(gridcolor="#E4EAED")

    st.plotly_chart(
        fig,
        use_container_width=True,
        config={"displayModeBar": False},
    )


def section(title, text=None):

    st.title(title)

    if text:
        st.caption(text)


def profile_chart(data):

    counts = data.sort_values(
        "Customer_Count",
        ascending=True,
    )

    label_col = (
        "Customer_Segment"
        if "Customer_Segment" in counts
        else "Cluster"
    )

    chart(
        px.bar(
            counts,
            x="Customer_Count",
            y=label_col,
            orientation="h",
            labels={
                "Customer_Count": "Customers",
                label_col: "Segment",
            },
            color_discrete_sequence=[PALETTE[0]],
            height=350,
        )
    )


# ==========================================================
# PAGE 1: EXECUTIVE OVERVIEW
# ==========================================================

def overview(bundle):

    section(
        "Executive overview",
        "Customer behaviour and marketing engagement "
        "from the validated dataset.",
    )

    d = bundle.cleaned

    cols = st.columns(5)

    cols[0].metric(
        "Customers",
        f"{len(d):,}",
    )

    cols[1].metric(
        "Average spending",
        f"{d.Total_Spending.mean():,.2f}",
    )

    cols[2].metric(
        "Average purchases",
        f"{d.Total_Purchases.mean():.2f}",
    )

    cols[3].metric(
        "Historical response",
        f"{100 * d.Response.mean():.1f}%",
    )

    cols[4].metric(
        "K-Means clusters",
        bundle.segmented.Cluster.nunique()
        if bundle.verified_model
        else "Pending",
    )

    st.caption(
        "Spending is reported in dataset currency units; "
        "response is the observed binary campaign outcome, "
        "not predicted conversion."
    )

    left, right = st.columns([1.1, 1])

    with left:

        st.subheader("Segment distribution")

        if bundle.verified_model:

            profile_chart(
                profiles(bundle.segmented)
            )

            st.caption("Verified K-Means segments")

        elif bundle.rfm is not None:

            profile_chart(bundle.rfm)

            st.caption(
                "Avila's existing RFM segments — "
                "descriptive baseline, not K-Means."
            )

        else:

            st.info(
                "No validated segment distribution "
                "is available yet."
            )

    with right:

        st.subheader("Shopping channels")

        fields = [
            "NumWebPurchases",
            "NumCatalogPurchases",
            "NumStorePurchases",
        ]

        chan = pd.DataFrame(
            {
                "Channel": [
                    "Web",
                    "Catalogue",
                    "Store",
                ],
                "Purchases": [
                    d[c].sum()
                    for c in fields
                ],
            }
        )

        chart(
            px.bar(
                chan,
                x="Channel",
                y="Purchases",
                color="Channel",
                color_discrete_sequence=PALETTE,
                height=350,
            ).update_layout(showlegend=False)
        )

    left, right = st.columns([1.1, 1])

    with left:

        st.subheader("Spending distribution")

        chart(
            px.histogram(
                d,
                x="Total_Spending",
                nbins=35,
                labels={
                    "Total_Spending":
                    "Spending (dataset units)"
                },
                color_discrete_sequence=[PALETTE[1]],
                height=300,
            )
        )

    with right:

        st.subheader("Recent purchase activity")

        chart(
            px.histogram(
                d,
                x="Recency",
                nbins=20,
                labels={
                    "Recency":
                    "Days since last purchase"
                },
                color_discrete_sequence=[PALETTE[0]],
                height=300,
            )
        )

    st.subheader("Product category spending")

    if all(c in d for c in PRODUCT_FIELDS):

        totals = d[PRODUCT_FIELDS].sum().rename(
            index=dict(
                zip(
                    PRODUCT_FIELDS,
                    [
                        "Wine",
                        "Fruit",
                        "Meat",
                        "Fish",
                        "Sweets",
                        "Gold products",
                    ],
                )
            )
        )

        products = (
            totals.rename("Spending")
            .reset_index()
            .rename(columns={"index": "Product"})
        )

        chart(
            px.bar(
                products.sort_values("Spending"),
                x="Spending",
                y="Product",
                orientation="h",
                labels={
                    "Spending":
                    "Total spending (dataset units)"
                },
                height=300,
            )
        )


# ==========================================================
# PAGE 2: CUSTOMER SEGMENTS
# ==========================================================

def segments(bundle):

    section(
        "Customer segments",
        "Compare groups, their relative value "
        "and purchase behaviour.",
    )

    if not bundle.verified_model:

        st.warning(
            "K-Means segmentation is not verified. "
            "These aggregate RFM results come from "
            "Avila's existing analysis, not the final ML model."
        )

        if bundle.rfm is None:

            st.info(
                "Awaiting a validated segment output."
            )

            return

        st.metric(
            "RFM segments",
            len(bundle.rfm),
        )

        profile_chart(bundle.rfm)

        selection = st.selectbox(
            "Explore RFM segment",
            bundle.rfm.Customer_Segment.tolist(),
        )

        row = bundle.rfm.loc[
            bundle.rfm.Customer_Segment.eq(selection)
        ].iloc[0]

        a, b, c, d = st.columns(4)

        a.metric(
            "Customers",
            int(row.Customer_Count),
        )

        b.metric(
            "Average spending",
            f"{row.Average_Spending:,.2f}",
        )

        c.metric(
            "Average frequency",
            f"{row.Average_Frequency:.2f}",
        )

        d.metric(
            "Average recency",
            f"{row.Average_Recency:.1f} days",
        )

        st.dataframe(
            bundle.rfm,
            hide_index=True,
            use_container_width=True,
        )

        st.info(
            "Channel breakdowns, ID-linked segments "
            "and model PCA will appear once the verified "
            "pipeline is available."
        )

        return

    p = profiles(bundle.segmented)

    names = segment_names(bundle)

    p["Segment"] = p.Cluster.map(names)

    selected = st.selectbox(
        "Select K-Means cluster",
        p.Cluster.tolist(),
        format_func=lambda c: f"{c} — {names[c]}",
    )

    row = p.loc[
        p.Cluster.eq(selected)
    ].iloc[0]

    a, b, c, d = st.columns(4)

    a.metric(
        "Customers",
        f"{int(row.Customer_Count):,}",
    )

    b.metric(
        "Average spending",
        f"{row.Total_Spending:,.2f}",
    )

    c.metric(
        "Average purchases",
        f"{row.Total_Purchases:.2f}",
    )

    d.metric(
        "Response",
        f"{row.Response * 100:.1f}%",
    )

    left, right = st.columns(2)

    with left:

        st.subheader("Cluster size")

        profile_chart(p)

    with right:

        st.subheader("Average purchases by channel")

        channels = p.melt(
            id_vars="Cluster",
            value_vars=[
                "NumWebPurchases",
                "NumCatalogPurchases",
                "NumStorePurchases",
            ],
            var_name="Channel",
            value_name="Average purchases",
        )

        channels.Channel = channels.Channel.map(LABELS)

        chart(
            px.bar(
                channels,
                x="Cluster",
                y="Average purchases",
                color="Channel",
                barmode="group",
                color_discrete_sequence=PALETTE,
                height=350,
            )
        )

    st.subheader("Spending by cluster")

    chart(
        px.box(
            bundle.segmented,
            x="Cluster",
            y="Total_Spending",
            color="Cluster",
            labels={
                "Total_Spending":
                "Spending (dataset units)"
            },
            color_discrete_sequence=PALETTE,
            height=350,
        )
    )

    st.subheader("PCA projection")

    try:

        projection = pca_projection(bundle)

        chart(
            px.scatter(
                projection,
                x="PC1",
                y="PC2",
                color="Cluster",
                opacity=0.65,
                color_discrete_sequence=PALETTE,
                height=430,
            )
        )

        st.caption(
            "PCA is a two-dimensional view of the fitted "
            "model's transformed feature space; "
            "it does not define the clusters."
        )

    except IntegrationError as exc:

        st.warning(str(exc))

    st.dataframe(
        p,
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Download segment profiles",
        p.to_csv(index=False),
        "segment_profiles.csv",
        "text/csv",
    )


# ==========================================================
# CUSTOMER SEARCH HELPER
# ==========================================================

def choose_customer(data, key):

    value = st.text_input(
        "Customer ID",
        value=str(data.ID.iloc[0]),
        key=key,
    )

    return get_customer(
        data,
        value,
    )


# ==========================================================
# PAGE 3: CUSTOMER EXPLORER
# ==========================================================

def customer_explorer(bundle):

    section(
        "Customer explorer",
        "Search historical customer records "
        "by their pseudonymous ID.",
    )

    data = (
        bundle.segmented
        if bundle.verified_model
        else bundle.cleaned
    )

    try:

        row = choose_customer(
            data,
            "explore_id",
        )

    except IntegrationError as exc:

        st.error(str(exc))

        return

    a, b, c, d = st.columns(4)

    a.metric(
        "Customer ID",
        str(row.ID),
    )

    b.metric(
        "Spending",
        f"{row.Total_Spending:,.2f}",
    )

    c.metric(
        "Purchases",
        f"{row.Total_Purchases:,.0f}",
    )

    d.metric(
        "Recency",
        f"{row.Recency:.0f} days",
    )

    if bundle.verified_model:

        name = segment_names(bundle)[row.Cluster]

        st.success(
            f"Verified K-Means cluster: "
            f"{row.Cluster} — {name}"
        )

        peer = data.loc[
            data.Cluster.eq(row.Cluster)
        ]

        peer_label = "Cluster average"

    else:

        st.info(
            "Individual ML assignment pending. "
            "RFM aggregate files do not contain customer IDs; "
            "no individual RFM segment is inferred."
        )

        peer = bundle.cleaned

        peer_label = "Dataset average"

    compare = [
        "Total_Spending",
        "Total_Purchases",
        "Recency",
        "NumWebPurchases",
        "NumCatalogPurchases",
        "NumStorePurchases",
    ]

    table = pd.DataFrame(
        {
            "Feature": [
                LABELS.get(c, c)
                for c in compare
            ],
            "Customer": [
                float(row[c])
                for c in compare
            ],
            peer_label: [
                float(peer[c].mean())
                for c in compare
            ],
        }
    )

    st.subheader("Customer comparison")

    st.dataframe(
        table.round(2),
        hide_index=True,
        use_container_width=True,
    )

    channels = [
        c for c in compare
        if c.startswith("Num")
    ]

    channel_df = pd.DataFrame(
        {
            "Channel": [
                LABELS[c]
                for c in channels
            ],
            "Customer": [
                row[c]
                for c in channels
            ],
            peer_label: [
                peer[c].mean()
                for c in channels
            ],
        }
    )

    chart(
        px.bar(
            channel_df,
            x="Channel",
            y=["Customer", peer_label],
            barmode="group",
            labels={
                "value": "Purchase count",
                "variable": "Comparison",
            },
            color_discrete_sequence=PALETTE,
            height=300,
        )
    )

    st.caption(
        "Only behaviour fields needed for analysis "
        "are displayed. No direct personal identifiers "
        "or demographic targeting rules are shown."
    )


# ==========================================================
# PAGE 4: EXPLAINABLE AI
# ==========================================================

def xai(bundle):

    section(
        "Explainable AI",
        "Understand segment differences and why "
        "a customer was assigned to a cluster.",
    )

    if not bundle.verified_model:

        st.warning(
            "Waiting for the verified K-Means pipeline, "
            "feature metadata and customer assignments "
            "from Parvathy."
        )

        st.info(
            "Manideep's explanation module requires "
            "the verified clustering model."
        )

        return

    # Global explanations

    st.subheader("Global segment differences")

    try:

        z, global_table = global_explanations(bundle)

        names = segment_names(bundle)

        chart(
            px.imshow(
                z.to_numpy(),
                x=[
                    LABELS.get(c, c)
                    for c in z.columns
                ],
                y=[
                    f"{c} — {names[str(c)]}"
                    for c in z.index
                ],
                labels={
                    "x": "Model feature",
                    "y": "Segment",
                    "color": "Standardized centroid",
                },
                color_continuous_scale="RdBu",
                color_continuous_midpoint=0,
                aspect="auto",
                height=330,
            )
        )

        st.caption(
            "Exact fitted K-Means centroids in the six "
            "standardized model features. "
            "Descriptive, not causal."
        )

        with st.expander("Global explanation details"):

            st.dataframe(
                global_table,
                hide_index=True,
                use_container_width=True,
            )

    except IntegrationError as exc:

        st.warning(str(exc))

    # Individual explanations

    st.subheader("Individual assignment explanation")

    try:

        row = choose_customer(
            bundle.segmented,
            "xai_id",
        )

        result = explain_customer(
            bundle,
            row.ID,
        )

        st.info(result["source"])

        a, b = st.columns(2)

        a.metric(
            "Assigned cluster",
            str(result["assigned_cluster"]),
        )

        b.metric(
            "Nearest alternative",
            str(result["alternative_cluster"]),
        )

        if "segment" in result:

            st.write(
                f"Assigned: **{result['segment']}** "
                f"· Alternative: "
                f"**{result['alternative_segment']}**"
            )

        contrib = result["contributions"].sort_values(
            "Contribution"
        )

        chart(
            px.bar(
                contrib,
                x="Contribution",
                y="Feature",
                orientation="h",
                color=contrib.Contribution.ge(0).map(
                    {
                        True: "Favours assignment",
                        False: "Favours alternative",
                    }
                ),
                color_discrete_map={
                    "Favours assignment": "#146E73",
                    "Favours alternative": "#C85C68",
                },
                height=350,
            )
        )

        st.write(
            result["explanation"]
        )

        if result.get("counter_evidence"):

            st.markdown(
                "**Counter-evidence — features "
                "favouring the alternative**"
            )

            for evidence in result["counter_evidence"]:

                st.write(evidence)

        for note in result.get("notes", []):

            st.caption(note)

        if "distance_margin" in result:

            st.caption(
                f"Squared-distance margin: "
                f"{float(result['distance_margin']):.4f}. "
                "It is not a probability."
            )

        st.dataframe(
            contrib,
            hide_index=True,
            use_container_width=True,
        )

    except (
        IntegrationError,
        ValueError,
        TypeError,
    ) as exc:

        st.error(
            f"Explanation unavailable: {exc}"
        )

    st.caption(
        "Explanations describe the model assignment, "
        "not a customer's intentions or a causal "
        "marketing effect."
    )


# ==========================================================
# PAGE 5: MARKETING DECISIONS
# ==========================================================

def decisions(bundle):

    section(
        "Marketing decisions",
        "Compare segments using transparent, adjustable "
        "priorities. The manager retains the final decision.",
    )

    if not bundle.verified_model:

        st.warning(
            "The final segment-ranking workflow requires "
            "Parvathy's verified K-Means results."
        )

        if bundle.strategies is not None and {
            "Customer_Segment",
            "Marketing_Strategy",
            "Customer_Count",
        }.issubset(bundle.strategies.columns):

            st.subheader(
                "Existing RFM marketing strategies"
            )

            st.dataframe(
                bundle.strategies[
                    [
                        "Customer_Segment",
                        "Marketing_Strategy",
                        "Customer_Count",
                    ]
                ],
                hide_index=True,
                use_container_width=True,
            )

            st.caption(
                "Avila's historical RFM recommendations "
                "are descriptive examples. They do not "
                "predict campaign effectiveness."
            )

        st.info(
            "Marketing objective selection, normalized scores, "
            "weights, explanations and decision export "
            "activate after the model handoff."
        )

        return

    # Objective selection

    objective = st.selectbox(
        "Marketing objective",
        list(OBJECTIVES),
        format_func=OBJECTIVE_LABELS.get,
    )

    st.caption(
        "Campaign acceptance uses all five historical "
        "campaign flags plus Response. For re-engagement, "
        "longer inactivity is preferred; for purchase "
        "frequency, lower existing frequency is preferred."
    )

    st.caption(
        "Adjust relative importance from 0 to 100. "
        "Weights are automatically normalized by their total."
    )

    # Interactive weight sliders

    weights = {}

    for col, (key, default) in zip(
        st.columns(4),
        OBJECTIVES[objective].items(),
    ):

        with col:

            weights[key] = st.slider(
                LABELS[key],
                0,
                100,
                default,
                key=f"{objective}_{key}",
            )

    # IMPORTANT FIX:
    # Pass the complete bundle to rank_segments.
    # Do NOT pass profiles(bundle.segmented).

    try:

        ranking, source = rank_segments(
            bundle,
            weights,
            objective,
        )

    except (
        IntegrationError,
        ValueError,
        TypeError,
    ) as exc:

        st.error(
            f"Decision ranking unavailable: {exc}"
        )

        return

    st.info(source)

    # Segment ranking

    st.subheader("Segment prioritization")

    order = ranking.sort_values(
        "Score",
        ascending=True,
    )

    chart(
        px.bar(
            order,
            x="Score",
            y="Cluster",
            orientation="h",
            range_x=[0, 100],
            labels={
                "Score": "Priority score (0–100)"
            },
            color_discrete_sequence=[PALETTE[0]],
            height=300,
        )
    )

    st.dataframe(
        ranking[
            [
                "Rank",
                "Cluster",
                "Segment",
                "Score",
                "Recommendation",
            ]
        ].round(2),
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        "Scores are weighted segment averages of "
        "customer percentile ranks (0–100), "
        "not response probabilities."
    )

    # Recommendation evidence

    st.subheader("Recommendation evidence")

    st.dataframe(
        ranking[
            [
                "Cluster",
                "Segment",
                "Evidence",
            ]
        ],
        hide_index=True,
        use_container_width=True,
    )

    st.caption(
        ranking.Limitation.iloc[0]
    )

    # IMPORTANT FIX:
    # Manideep's decision engine returns _points columns.

    st.subheader("Score breakdown")

    columns = [
        f"{c}_points"
        for c in weights
    ]

    contributions = ranking.melt(
        id_vars="Cluster",
        value_vars=columns,
        var_name="Criterion",
        value_name="Points",
    )

    contributions["Criterion"] = (
        contributions.Criterion
        .str.replace(
            "_points",
            "",
            regex=False,
        )
        .map(LABELS)
    )

    chart(
        px.bar(
            contributions,
            x="Cluster",
            y="Points",
            color="Criterion",
            barmode="stack",
            color_discrete_sequence=PALETTE,
            height=330,
        )
    )

    st.dataframe(
        ranking[
            [
                "Cluster",
                *columns,
                "Score",
            ]
        ].round(2),
        hide_index=True,
        use_container_width=True,
    )

    # Manager decision

    st.subheader("Manager decision")

    chosen = st.selectbox(
        "Select segment for review",
        ranking.Cluster.tolist(),
    )

    rationale = st.text_area(
        "Decision rationale (optional)",
        placeholder=(
            "Record the business reason "
            "and any constraints."
        ),
    )

    if st.button("Record decision"):

        st.session_state["decision"] = {
            "objective": objective,
            "weights": weights,
            "segment": chosen,
            "manager_rationale": rationale,
            "ranking": ranking.to_dict("records"),
            "source": source,
        }

        st.success(
            "Decision recorded for this session. "
            "Download it for your records."
        )

    # Export manager decision

    if "decision" in st.session_state:

        st.caption(
            "Export contains the last recorded decision, "
            "including its original objective and weights."
        )

        st.download_button(
            "Export recorded decision",
            json.dumps(
                st.session_state["decision"],
                indent=2,
                default=str,
            ),
            "marketing_decision.json",
            "application/json",
        )

    st.caption(
        "Priority scores are preference-weighted comparisons, "
        "not predicted sales uplift, conversion probability "
        "or ROI."
    )


# ==========================================================
# PAGE 6: MODEL EVALUATION
# ==========================================================

def evaluation(bundle):

    section(
        "Model evaluation",
        "Inspect real model evidence, data quality "
        "and integration readiness.",
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Validated IDs",
        f"{bundle.cleaned.ID.nunique():,}",
    )

    b.metric(
        "Dataset columns",
        bundle.cleaned.shape[1],
    )

    c.metric(
        "K-Means clusters",
        bundle.segmented.Cluster.nunique()
        if bundle.verified_model
        else "Pending",
    )

    d.metric(
        "Prediction check",
        "Passed"
        if bundle.verified_model
        else "Pending",
    )

    if bundle.verified_model:

        st.success(
            "All stored customer cluster labels agree "
            "with predictions from the saved model."
        )

        st.subheader("Cluster sizes")

        profile_chart(
            profiles(bundle.segmented)
        )

    else:

        st.warning(
            "Model and segmentation handoff incomplete "
            "or failed validation. "
            "No evaluation scores are invented."
        )

    if bundle.evaluation is not None:

        st.subheader("Model evaluation table")

        st.dataframe(
            bundle.evaluation,
            hide_index=True,
            use_container_width=True,
        )

        ev = bundle.evaluation.copy()

        lower = {
            str(c).lower(): c
            for c in ev
        }

        x = next(
            (
                lower[c]
                for c in [
                    "k",
                    "n_clusters",
                    "clusters",
                ]
                if c in lower
            ),
            None,
        )

        metrics = [
            (
                "inertia",
                "Elbow — inertia",
            ),
            (
                "silhouette",
                "Silhouette",
            ),
            (
                "silhouette_score",
                "Silhouette score",
            ),
            (
                "stability_ari",
                "Stability — adjusted Rand index",
            ),
            (
                "stability_mean_ari",
                "Stability — mean adjusted Rand index",
            ),
            (
                "stability_min_ari",
                "Stability — minimum adjusted Rand index",
            ),
        ]

        if x is not None:

            for column, title in metrics:

                if column in lower:

                    label = lower[column]

                    plot = (
                        ev[[x, label]]
                        .apply(
                            pd.to_numeric,
                            errors="coerce",
                        )
                        .dropna()
                        .sort_values(x)
                    )

                    if not plot.empty:

                        st.subheader(title)

                        chart(
                            px.line(
                                plot,
                                x=x,
                                y=label,
                                markers=True,
                                height=270,
                            )
                        )

        st.caption(
            "Metrics are sourced from the team evaluation "
            "file; check its training procedure and seed settings."
        )

    else:

        st.info(
            "Awaiting outputs/tables/model_evaluation.csv."
        )

    st.subheader("Integration checklist")

    for msg in bundle.messages:

        st.warning(msg)

    for module, fn in [
        (
            "src.explainability",
            "explain_customer",
        ),
        (
            "src.decision_engine",
            "rank_segments",
        ),
    ]:

        try:

            if team_callable(module, fn) is None:

                st.info(
                    f"Awaiting {module}.{fn}()"
                )

            else:

                st.success(
                    f"{module}.{fn}() is available; "
                    "confirm functionality with end-to-end tests."
                )

        except IntegrationError as exc:

            st.error(str(exc))

    st.subheader("Responsible use")

    st.markdown(
        """
        - The dataset is historical; it may not represent
          present-day customers.
        - Review missing-value and income-imputation
          decisions before interpretation.
        - Avoid demographic targeting without justification,
          lawful permission and fairness review.
        - Do not interpret descriptive cluster
          differences as causes.
        - Test campaign hypotheses before claiming
          real business uplift.
        """
    )


# ==========================================================
# MAIN APPLICATION AND SIDEBAR
# ==========================================================

def main():

    with st.sidebar:

        st.markdown("## XAI-MarketingDSS")

        st.caption("Marketing decision support")

        page = st.radio(
            "Navigation",
            PAGES,
            label_visibility="collapsed",
        )

        st.divider()

        if st.button(
            "Reload team outputs",
            use_container_width=True,
        ):

            st.cache_data.clear()

        st.caption(
            "Dashboard & integration · Bhavishya Gottipati"
        )

    try:

        bundle = load_bundle(ROOT)

    except IntegrationError as exc:

        st.title("Dataset unavailable")

        st.error(str(exc))

        st.stop()

    with st.sidebar:

        if bundle.verified_model:

            st.success("K-Means verified")

        else:

            st.warning(
                "Data/RFM mode · ML handoff pending"
            )

        st.caption(
            f"{len(bundle.cleaned):,} "
            "validated customer records"
        )

    handlers = {
        "Executive Overview": overview,
        "Customer Segments": segments,
        "Customer Explorer": customer_explorer,
        "Explainable AI": xai,
        "Marketing Decisions": decisions,
        "Model Evaluation": evaluation,
    }

    handlers[page](bundle)


if __name__ == "__main__":
    main()
