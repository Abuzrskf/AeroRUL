from pathlib import Path
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
DATA = ROOT / "data" / "processed"
MODELS = ROOT / "models"

st.set_page_config(
    page_title="AeroRUL | Engine Health Analytics",
    page_icon="✈️",
    layout="wide"
)

st.markdown("""
<style>
.block-container {
    padding-top: 2rem;
    max-width: 1500px;
}
[data-testid="stMetric"] {
    border: 1px solid #64748b44;
    padding: 18px;
    border-radius: 12px;
}
</style>
""", unsafe_allow_html=True)


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_json(path):
    with open(path) as f:
        return json.load(f)


@st.cache_resource
def load_model(path):
    return joblib.load(path)


predictions = load_csv(
    REPORTS / "test_predictions.csv"
)

comparison = load_csv(
    REPORTS / "model_comparison.csv"
)

optimization = load_csv(
    REPORTS / "optimization_results.csv"
)

importance = load_csv(
    REPORTS / "feature_importance.csv"
)

test = load_csv(
    DATA / "test_features.csv"
)

metrics = load_json(
    REPORTS / "test_metrics.json"
)

optimized_metadata = load_json(
    REPORTS / "optimized_metadata.json"
)

priority_colors = {
    "Critical": "#ef4444",
    "Warning": "#f59e0b",
    "Normal": "#22c55e"
}

st.sidebar.title("✈ AeroRUL")

st.sidebar.caption(
    "Predictive Maintenance & Health Analytics"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Fleet Overview",
        "Engine Diagnostics",
        "Model Benchmarking",
        "Optimization Lab",
        "Explainability"
    ]
)

st.sidebar.divider()

st.sidebar.markdown("""
**Dataset:** NASA C-MAPSS FD001

**Engine type:** Simulated turbofan

**Predictive features:** 106

**Framework:** Python / Scikit-learn
""")

st.sidebar.warning(
    "Research prototype. Not intended for "
    "operational aviation maintenance decisions."
)

st.title("AeroRUL")
st.caption(
    "Aircraft Engine Predictive Maintenance "
    "& Health Analytics"
)

# -------------------------------------------------
# PAGE 1: FLEET OVERVIEW
# -------------------------------------------------

if page == "Fleet Overview":

    st.header("Fleet Health Overview")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("Test Engines", len(predictions))

    c2.metric(
        "Critical Priority",
        int(
            (predictions["Maintenance_Priority"]
             == "Critical").sum()
        )
    )

    c3.metric(
        "Warning Priority",
        int(
            (predictions["Maintenance_Priority"]
             == "Warning").sum()
        )
    )

    c4.metric(
        "Mean Predicted RUL",
        f"{predictions['Predicted_RUL'].mean():.1f}"
    )

    left, right = st.columns(2)

    with left:

        priority = (
            predictions["Maintenance_Priority"]
            .value_counts()
            .reset_index()
        )

        priority.columns = ["Priority", "Engines"]

        fig = px.pie(
            priority,
            names="Priority",
            values="Engines",
            hole=0.60,
            color="Priority",
            color_discrete_map=priority_colors,
            title="Maintenance Priority Distribution"
        )

        st.plotly_chart(fig, width="stretch")

    with right:

        fig = px.histogram(
            predictions,
            x="Predicted_RUL",
            nbins=20,
            title="Predicted Remaining Useful Life",
            labels={
                "Predicted_RUL": "Remaining Cycles"
            }
        )

        st.plotly_chart(fig, width="stretch")

    st.subheader("Engine Health Register")

    selected = st.multiselect(
        "Filter by demonstration priority",
        ["Critical", "Warning", "Normal"],
        default=["Critical", "Warning", "Normal"]
    )

    filtered = predictions[
        predictions["Maintenance_Priority"]
        .isin(selected)
    ].sort_values("Predicted_RUL")

    st.dataframe(
        filtered.round(2),
        width="stretch",
        hide_index=True
    )

    st.download_button(
        "Download Fleet Report",
        filtered.to_csv(index=False),
        "aerorul_fleet_report.csv",
        "text/csv"
    )

# -------------------------------------------------
# PAGE 2: ENGINE DIAGNOSTICS
# -------------------------------------------------

elif page == "Engine Diagnostics":

    st.header("Individual Engine Diagnostics")

    engine_id = st.selectbox(
        "Select Engine",
        sorted(predictions["engine_id"].unique())
    )

    row = predictions[
        predictions["engine_id"] == engine_id
    ].iloc[0]

    history = test[
        test["engine_id"] == engine_id
    ].sort_values("cycle")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Observed Cycles",
        int(row["cycle"])
    )

    c2.metric(
        "Predicted RUL",
        f"{row['Predicted_RUL']:.1f}"
    )

    c3.metric(
        "Actual Benchmark RUL",
        int(row["RUL"])
    )

    c4.metric(
        "Prediction Error",
        f"{row['Prediction_Error']:+.1f}"
    )

    st.info(
        f"Demonstration priority: "
        f"{row['Maintenance_Priority']}"
    )

    sensors = [
        c for c in history.columns
        if c.startswith("sensor_")
        and c.count("_") == 1
    ]

    sensor = st.selectbox(
        "Select Sensor",
        sensors
    )

    fig = go.Figure()

    fig.add_trace(
        go.Scatter(
            x=history["cycle"],
            y=history[sensor],
            name="Sensor Reading",
            mode="lines"
        )
    )

    rolling = f"{sensor}_mean_10"

    if rolling in history.columns:

        fig.add_trace(
            go.Scatter(
                x=history["cycle"],
                y=history[rolling],
                name="10-Cycle Rolling Mean",
                mode="lines"
            )
        )

    fig.update_layout(
        title=f"Engine {engine_id}: Sensor Trend",
        xaxis_title="Operational Cycle",
        yaxis_title="Sensor Reading"
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Experimental Candidate Prediction")

    candidate = load_model(
        MODELS / "optimized_candidate.joblib"
    )

    candidate_features = optimized_metadata["features"]

    endpoint = history.tail(1)

    candidate_rul = max(
        0,
        float(
            candidate.predict(
                endpoint[candidate_features]
            )[0]
        )
    )

    st.metric(
        "Optimized Candidate RUL",
        f"{candidate_rul:.1f} cycles"
    )

    st.caption(
        "Experimental capped-target model. "
        "No independent test performance claim is made."
    )

# -------------------------------------------------
# PAGE 3: MODEL BENCHMARKING
# -------------------------------------------------

elif page == "Model Benchmarking":

    st.header("Machine Learning Benchmark")

    st.caption(
        "Comparison using 20 held-out "
        "validation engine endpoints."
    )

    st.dataframe(
        comparison.round(4),
        width="stretch",
        hide_index=True
    )

    metric = st.selectbox(
        "Comparison Metric",
        [
            "RMSE",
            "MAE",
            "R2",
            "NASA_Score",
            "Training_Time_s",
            "Inference_Per_Engine_ms"
        ]
    )

    fig = px.bar(
        comparison,
        x="Model",
        y=metric,
        color="Model",
        text_auto=".3f",
        title=f"Model Comparison: {metric}"
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Original Model: Independent Test")

    c1, c2, c3, c4 = st.columns(4)

    c1.metric("MAE", f"{metrics['MAE']:.2f}")
    c2.metric("RMSE", f"{metrics['RMSE']:.2f}")
    c3.metric("R²", f"{metrics['R2']:.3f}")

    c4.metric(
        "Inference / Engine",
        f"{metrics['Inference_Per_Engine_ms']:.3f} ms"
    )

    fig = px.scatter(
        predictions,
        x="RUL",
        y="Predicted_RUL",
        hover_data=["engine_id"],
        color="Maintenance_Priority",
        color_discrete_map=priority_colors,
        title="Actual vs Predicted RUL"
    )

    limit = max(
        predictions["RUL"].max(),
        predictions["Predicted_RUL"].max()
    )

    fig.add_trace(
        go.Scatter(
            x=[0, limit],
            y=[0, limit],
            mode="lines",
            name="Perfect Prediction",
            line=dict(dash="dash")
        )
    )

    st.plotly_chart(fig, width="stretch")

# -------------------------------------------------
# PAGE 4: OPTIMIZATION LAB
# -------------------------------------------------

elif page == "Optimization Lab":

    st.header("Model Optimization Lab")

    st.caption(
        "Five experiments evaluated using "
        "five-fold engine-wise cross-validation."
    )

    original = optimization[
        optimization["Experiment"] == "A_Original"
    ].iloc[0]

    best = optimization.iloc[0]

    nasa_improvement = (
        1 - best["NASA_Score"]
        / original["NASA_Score"]
    ) * 100

    rmse_improvement = (
        1 - best["RMSE"]
        / original["RMSE"]
    ) * 100

    mae_improvement = (
        1 - best["MAE"]
        / original["MAE"]
    ) * 100

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "NASA Penalty Reduction",
        f"{nasa_improvement:.2f}%"
    )

    c2.metric(
        "RMSE Reduction",
        f"{rmse_improvement:.2f}%"
    )

    c3.metric(
        "MAE Reduction",
        f"{mae_improvement:.2f}%"
    )

    st.success(
        f"Selected candidate: {best['Experiment']}"
    )

    st.dataframe(
        optimization.round(3),
        width="stretch",
        hide_index=True
    )

    metric = st.selectbox(
        "Optimization Metric",
        ["NASA_Score", "RMSE", "MAE", "Bias"]
    )

    fig = px.bar(
        optimization,
        x="Experiment",
        y=metric,
        color="Experiment",
        text_auto=".2f"
    )

    st.plotly_chart(fig, width="stretch")

    st.warning(
        "These improvements are development "
        "cross-validation results, not independent "
        "test improvements."
    )

# -------------------------------------------------
# PAGE 5: EXPLAINABILITY
# -------------------------------------------------

elif page == "Explainability":

    st.header("Model Explainability & Error Analysis")

    summary = load_json(
        REPORTS / "explainability_summary.json"
    )

    c1, c2, c3 = st.columns(3)

    c1.metric(
        "Mean Prediction Bias",
        f"{summary['mean_bias']:+.2f}"
    )

    c2.metric(
        "Overpredicted Engines",
        f"{summary['overprediction_percent']:.0f}%"
    )

    c3.metric(
        "Most Influential Feature",
        summary["top_predictive_feature"]
    )

    fig = px.bar(
        importance.head(15).sort_values("Importance"),
        x="Importance",
        y="Feature",
        orientation="h",
        title="Top 15 Permutation Feature Importances"
    )

    st.plotly_chart(fig, width="stretch")

    fig = px.scatter(
        predictions,
        x="RUL",
        y="Prediction_Error",
        hover_data=["engine_id"],
        title="Prediction Bias Across Engine Life"
    )

    fig.add_hline(
        y=0,
        line_dash="dash"
    )

    st.plotly_chart(fig, width="stretch")

    st.subheader("Largest Prediction Errors")

    st.dataframe(
        predictions.nlargest(
            10, "Absolute_Error"
        ).round(2),
        width="stretch",
        hide_index=True
    )

    st.subheader("Model Limitations")

    st.markdown("""
    - Uses simulated NASA turbofan engine data.
    - Original model exhibits positive prediction bias.
    - Extreme errors dominate the asymmetric penalty.
    - Feature importance does not establish causation.
    - Optimized candidate requires fresh external validation.
    - Maintenance priorities are illustrative thresholds.
    - Not certified for operational aviation use.
    """)

st.divider()

st.caption(
    "AeroRUL | Engineering Analytics Portfolio Project "
    "| NASA C-MAPSS FD001"
)