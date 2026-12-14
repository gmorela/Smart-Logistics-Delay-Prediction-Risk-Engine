"""
Smart Logistics Delay Intelligence
Problem - Data - Insights - Deployment (PDID) analytics application.

Run locally:   streamlit run app.py
Data file:     smart_logistics_dataset.csv (or cleaned_smart_logistics.csv) in the same folder.
"""

import os

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC

# ---------------------------------------------------------------------------
# Page configuration and global constants
# ---------------------------------------------------------------------------
st.set_page_config(page_title="Smart Logistics Delay Intelligence", layout="wide")

TARGET = "Logistics_Delay"
RANDOM_STATE = 42

CATEGORICAL_FEATURES = ["Asset_ID", "Traffic_Status"]
NUMERIC_FEATURES = [
    "Latitude",
    "Longitude",
    "Inventory_Level",
    "Temperature",
    "Humidity",
    "Waiting_Time",
    "User_Transaction_Amount",
    "User_Purchase_Frequency",
    "Asset_Utilization",
    "Demand_Forecast",
    "Hour",
    "Day_of_Week",
    "Is_Weekend",
]
MODEL_FEATURES = CATEGORICAL_FEATURES + NUMERIC_FEATURES

EXCLUDED_FEATURES = pd.DataFrame(
    {
        "Excluded field": ["Timestamp", "Shipment_Status", "Logistics_Delay_Reason"],
        "Reason": [
            "Raw event identifier; time signal is retained through Hour, Day_of_Week and Is_Weekend",
            "Post-outcome status; the value Delayed maps one-to-one to the target",
            "Post-delay label; the cause is only known after a delay has occurred",
        ],
    }
)

NAVY = "#1f3a5f"
TEAL = "#2a9d8f"
RED = "#c0392b"
GREY = "#8d99ae"
AMBER = "#e9a23b"
OUTCOME_COLORS = {"On-Time": TEAL, "Delayed": RED}
DAY_LABELS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]

FEATURE_GUIDANCE = {
    "Traffic_Status": {
        "area": "Delay reduction",
        "action": "Introduce traffic-aware dispatch: re-sequence or hold departures when heavy traffic is forecast, "
        "and pre-assign alternate routes for corridors that repeatedly reach heavy status.",
    },
    "Waiting_Time": {
        "area": "Waiting-time control",
        "action": "Set a dwell-time threshold at loading and handover points, escalate shipments that exceed it, "
        "and review slot scheduling at the sites with the longest waits.",
    },
    "Asset_ID": {
        "area": "Asset utilization",
        "action": "Review the assets with the highest delay rates for maintenance backlog and route assignment, "
        "and rebalance workload toward assets with stronger on-time records.",
    },
    "Asset_Utilization": {
        "area": "Asset utilization",
        "action": "Cap planned utilization below the level where delay risk rises and keep buffer capacity "
        "so that a single late job does not cascade across the schedule.",
    },
    "Inventory_Level": {
        "area": "Delay reduction",
        "action": "Align dispatch with stock availability so that shipments do not wait on replenishment, "
        "and trigger earlier replenishment when inventory falls near the low end of its range.",
    },
    "Demand_Forecast": {
        "area": "Delay reduction",
        "action": "Feed demand forecasts into capacity planning and pre-position assets ahead of forecast peaks.",
    },
    "Temperature": {
        "area": "Delay reduction",
        "action": "Add temperature-based alerts for sensitive cargo and adjust schedules during extreme-temperature periods.",
    },
    "Humidity": {
        "area": "Delay reduction",
        "action": "Monitor humidity-sensitive loads and allow additional handling time when humidity is high.",
    },
    "Latitude": {
        "area": "Delay reduction",
        "action": "Review regional performance and identify geographic corridors where delays concentrate.",
    },
    "Longitude": {
        "area": "Delay reduction",
        "action": "Review regional performance and identify geographic corridors where delays concentrate.",
    },
    "Hour": {
        "area": "Waiting-time control",
        "action": "Shift departures away from the hours with the highest observed delay rates and stagger "
        "pick-ups to flatten peak congestion at depots.",
    },
    "Day_of_Week": {
        "area": "Waiting-time control",
        "action": "Adjust staffing and slot allocation on weekdays that show elevated delay rates.",
    },
    "Is_Weekend": {
        "area": "Waiting-time control",
        "action": "Compare weekend and weekday staffing and handover capacity.",
    },
    "User_Transaction_Amount": {
        "area": "Delay reduction",
        "action": "Prioritize high-value orders with dedicated assets and proactive status monitoring.",
    },
    "User_Purchase_Frequency": {
        "area": "Delay reduction",
        "action": "Protect service levels for frequent buyers by giving their orders priority routing.",
    },
}

# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------
st.markdown(
    """
    <style>
    html, body, [class*="css"] { font-family: "Segoe UI", "Helvetica Neue", Arial, sans-serif; }
    .block-container { padding-top: 2rem; padding-bottom: 3rem; max-width: 1400px; }
    h1 { font-weight: 700; letter-spacing: -0.5px; color: #1f3a5f; }
    h2, h3 { color: #1f3a5f; font-weight: 600; }
    .subtitle { color: #5c6b7a; font-size: 1.02rem; margin-top: -0.6rem; margin-bottom: 1rem; }
    div[data-testid="stMetric"] {
        background: #f6f8fb; border: 1px solid #e1e6ee; border-left: 4px solid #1f3a5f;
        padding: 14px 18px; border-radius: 6px;
    }
    div[data-testid="stMetricLabel"] p { font-size: 0.82rem; text-transform: uppercase;
        letter-spacing: 0.6px; color: #5c6b7a; }
    div[data-testid="stMetricValue"] { color: #1f3a5f; font-weight: 700; }
    .framing-box { background: #f6f8fb; border: 1px solid #e1e6ee; border-radius: 6px;
        padding: 16px 20px; margin-bottom: 1rem; }
    .stage-tag { display: inline-block; background: #1f3a5f; color: #ffffff; font-size: 0.72rem;
        padding: 2px 10px; border-radius: 3px; letter-spacing: 0.8px; text-transform: uppercase;
        margin-bottom: 6px; }
    .champion-box { background: #eaf6f4; border: 1px solid #b7ded9; border-left: 4px solid #2a9d8f;
        padding: 12px 18px; border-radius: 6px; margin: 0.5rem 0 1rem 0; }
    .tier-box { padding: 16px 20px; border-radius: 6px; font-weight: 600; font-size: 1.05rem; }
    .tier-low { background: #eaf6f4; border: 1px solid #b7ded9; color: #1d6f64; }
    .tier-mod { background: #fdf3e1; border: 1px solid #f1d7a1; color: #8a5a0b; }
    .tier-high { background: #fbeceb; border: 1px solid #efbdb8; color: #962d22; }
    .stTabs [data-baseweb="tab"] { font-weight: 600; padding: 10px 18px; }
    </style>
    """,
    unsafe_allow_html=True,
)


def style_figure(fig, height=420, title=None):
    """Apply a consistent executive look to every Plotly figure."""
    fig.update_layout(
        template="plotly_white",
        height=height,
        title=dict(text=title, font=dict(size=16, color=NAVY)) if title else None,
        font=dict(family="Segoe UI, Helvetica Neue, Arial, sans-serif", size=12, color="#2b3a4a"),
        margin=dict(l=40, r=30, t=60 if title else 30, b=40),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    return fig


# ---------------------------------------------------------------------------
# Data loading and preparation
# ---------------------------------------------------------------------------
def find_data_file():
    here = os.path.dirname(os.path.abspath(__file__))
    for name in ["smart_logistics_dataset.csv", "cleaned_smart_logistics.csv"]:
        for base in [here, os.getcwd()]:
            path = os.path.join(base, name)
            if os.path.exists(path):
                return path
    return None


@st.cache_data(show_spinner="Loading and preparing data")
def load_data():
    """Load the dataset and apply the same cleaning and feature engineering as the notebook."""
    path = find_data_file()
    if path is None:
        return None
    df = pd.read_csv(path)
    df["Timestamp"] = pd.to_datetime(df["Timestamp"], errors="coerce")
    df["Logistics_Delay_Reason"] = df["Logistics_Delay_Reason"].fillna("No_Reason_Logged")
    df["Hour"] = df["Timestamp"].dt.hour
    df["Day_of_Week"] = df["Timestamp"].dt.dayofweek
    df["Is_Weekend"] = (df["Day_of_Week"] >= 5).astype(int)
    df["Month"] = df["Timestamp"].dt.month
    df["Outcome"] = np.where(df[TARGET] == 1, "Delayed", "On-Time")
    return df


@st.cache_data
def data_quality_table(df):
    rows = []
    for col in df.columns:
        if col == "Outcome":
            continue
        series = df[col]
        if pd.api.types.is_numeric_dtype(series):
            rng = f"{series.min():.4g} to {series.max():.4g}"
        elif pd.api.types.is_datetime64_any_dtype(series):
            rng = f"{series.min():%Y-%m-%d} to {series.max():%Y-%m-%d}"
        else:
            rng = f"{series.nunique()} categories"
        rows.append(
            {
                "Column": col,
                "Type": str(series.dtype),
                "Missing": int(series.isna().sum()),
                "Unique": int(series.nunique()),
                "Range / Levels": rng,
                "Role": (
                    "Target"
                    if col == TARGET
                    else "Model feature"
                    if col in MODEL_FEATURES
                    else "Excluded from model (leakage control)"
                    if col in ["Timestamp", "Shipment_Status", "Logistics_Delay_Reason"]
                    else "Descriptive only"
                ),
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Model training and evaluation
# ---------------------------------------------------------------------------
def build_preprocessor():
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_FEATURES),
        ]
    )


def build_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000),
        "Random Forest": RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
        "Gradient Boosting": GradientBoostingClassifier(random_state=RANDOM_STATE),
        "Support Vector Machine": SVC(probability=True, random_state=RANDOM_STATE),
    }


@st.cache_resource(show_spinner="Training and evaluating models")
def train_and_evaluate(df):
    """Train four models on an 80/20 stratified split and benchmark them. Anti-leakage: X uses MODEL_FEATURES only."""
    X = df[MODEL_FEATURES]
    y = df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
    )
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

    pipelines, rows, roc_data, confusion = {}, [], {}, {}
    test_probabilities = {}
    for name, model in build_models().items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", model)])
        cv_f1 = cross_val_score(pipe, X_train, y_train, cv=skf, scoring="f1")
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        proba = pipe.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, proba)
        pipelines[name] = pipe
        roc_data[name] = (fpr, tpr)
        confusion[name] = confusion_matrix(y_test, pred, labels=[0, 1])
        test_probabilities[name] = proba
        rows.append(
            {
                "Model": name,
                "CV F1 (mean)": cv_f1.mean(),
                "CV F1 (std)": cv_f1.std(),
                "Accuracy": accuracy_score(y_test, pred),
                "Precision": precision_score(y_test, pred, zero_division=0),
                "Recall": recall_score(y_test, pred, zero_division=0),
                "F1-Score": f1_score(y_test, pred, zero_division=0),
                "ROC-AUC": roc_auc_score(y_test, proba),
            }
        )

    results = pd.DataFrame(rows)
    ranked = results.sort_values(["ROC-AUC", "F1-Score"], ascending=False).reset_index(drop=True)
    champion = ranked.loc[0, "Model"]
    results["Champion"] = np.where(results["Model"] == champion, "Champion", "")

    champ_pipe = pipelines[champion]
    champ_pred = champ_pipe.predict(X_test)
    report = pd.DataFrame(
        classification_report(
            y_test, champ_pred, target_names=["On-Time", "Delayed"], output_dict=True, zero_division=0
        )
    ).T

    perm = permutation_importance(
        champ_pipe,
        X_test,
        y_test,
        scoring="roc_auc",
        n_repeats=15,
        random_state=RANDOM_STATE,
        n_jobs=1,
    )
    importance = (
        pd.DataFrame(
            {
                "Feature": MODEL_FEATURES,
                "Importance": perm.importances_mean,
                "Std": perm.importances_std,
            }
        )
        .sort_values("Importance", ascending=False)
        .reset_index(drop=True)
    )

    champ_proba = test_probabilities[champion]
    tier_cuts = (float(np.quantile(champ_proba, 1 / 3)), float(np.quantile(champ_proba, 2 / 3)))

    return {
        "results": results,
        "pipelines": pipelines,
        "roc": roc_data,
        "confusion": confusion,
        "champion": champion,
        "report": report,
        "importance": importance,
        "tier_cuts": tier_cuts,
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "train_delay_rate": float(y_train.mean()),
    }


# ---------------------------------------------------------------------------
# Helper analytics
# ---------------------------------------------------------------------------
def delay_rate_by(df, col):
    out = df.groupby(col).agg(Shipments=(TARGET, "size"), Delay_Rate=(TARGET, "mean")).reset_index()
    return out


def get_api_key():
    """Read GROQ_API_KEY from Streamlit secrets, falling back to the environment."""

    def clean(value):
        return str(value).strip().strip('"').strip("'").strip() if value else ""

    try:
        secret = clean(st.secrets["GROQ_API_KEY"])
        if secret:
            return secret
    except Exception:
        pass
    return clean(os.getenv("GROQ_API_KEY", ""))


def build_system_prompt(df, bundle):
    champion = bundle["champion"]
    res = bundle["results"].set_index("Model")
    champ = res.loc[champion]
    top = bundle["importance"].head(5)
    traffic = delay_rate_by(df, "Traffic_Status")
    traffic_txt = "; ".join(
        f"{r.Traffic_Status}: {r.Delay_Rate:.1%} delayed ({int(r.Shipments)} shipments)"
        for r in traffic.itertuples()
    )
    asset = delay_rate_by(df, "Asset_ID").sort_values("Delay_Rate", ascending=False)
    asset_txt = "; ".join(f"{r.Asset_ID} {r.Delay_Rate:.1%}" for r in asset.head(3).itertuples())
    drivers_txt = "; ".join(f"{r.Feature} ({r.Importance:+.3f} AUC drop when shuffled)" for r in top.itertuples())
    leaderboard = "; ".join(
        f"{row['Model']}: ROC-AUC {row['ROC-AUC']:.3f}, F1 {row['F1-Score']:.3f}"
        for _, row in bundle["results"].iterrows()
    )
    return f"""You are the AI Logistics Assistant inside the Smart Logistics Delay Intelligence dashboard.
You advise operations managers and analysts. Be concise, professional and specific. Do not use emojis.
Ground every answer in the facts below. If a question cannot be answered from these facts, say so plainly
and suggest what analysis would be needed. Never invent figures.

DATASET FACTS
- Shipments: {len(df):,} records across {df['Asset_ID'].nunique()} assets, {df['Timestamp'].min():%Y-%m-%d} to {df['Timestamp'].max():%Y-%m-%d}
- Overall delay rate: {df[TARGET].mean():.1%}
- Mean waiting time: {df['Waiting_Time'].mean():.1f} minutes
- Mean asset utilization: {df['Asset_Utilization'].mean():.1f}%
- Delay rate by traffic status: {traffic_txt}
- Highest-delay assets: {asset_txt}
- Delay reason field: {int((df['Logistics_Delay_Reason'] == 'No_Reason_Logged').sum())} records had no logged reason and were set to No_Reason_Logged

MODELING FACTS
- Target: Logistics_Delay (1 = Delayed, 0 = On-Time). Split: 80/20 stratified, random_state 42
  ({bundle['n_train']} train rows, {bundle['n_test']} test rows).
- Leakage controls: Timestamp, Shipment_Status and Logistics_Delay_Reason are excluded from the features.
- Features used: {', '.join(MODEL_FEATURES)}
- Champion model (highest test ROC-AUC, tie-break F1): {champion}
  Accuracy {champ['Accuracy']:.3f}, Precision {champ['Precision']:.3f}, Recall {champ['Recall']:.3f},
  F1 {champ['F1-Score']:.3f}, ROC-AUC {champ['ROC-AUC']:.3f}, 5-fold CV F1 {champ['CV F1 (mean)']:.3f}
- All models: {leaderboard}
- Top delay drivers by permutation importance: {drivers_txt}

GUIDANCE
- Traffic status dominates the model. Heavy traffic is associated with an extremely high delay rate in this
  dataset, so point out that this reads like a strong rule rather than a subtle pattern when relevant.
- Features other than traffic show weak individual signal; say so rather than overstating their effect.
- Keep answers under 200 words unless the user asks for detail."""


def risk_tier(prob, cuts):
    low_cut, high_cut = cuts
    if prob < low_cut:
        return "Low", "tier-low"
    if prob < high_cut:
        return "Moderate", "tier-mod"
    return "High", "tier-high"


# ---------------------------------------------------------------------------
# Load data and models
# ---------------------------------------------------------------------------
df_all = load_data()
if df_all is None:
    st.error(
        "Dataset not found. Place smart_logistics_dataset.csv (or cleaned_smart_logistics.csv) "
        "in the same folder as app.py and reload."
    )
    st.stop()

bundle = train_and_evaluate(df_all)
champion_name = bundle["champion"]
results_df = bundle["results"]
champ_row = results_df.set_index("Model").loc[champion_name]
importance_df = bundle["importance"]

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("Global Filters")
    st.caption("Filters apply to the descriptive views in the Executive Overview and Data & Exploratory Analysis tabs. "
               "Model training and evaluation always use the full dataset.")

    asset_options = sorted(df_all["Asset_ID"].unique(), key=lambda s: int("".join(ch for ch in s if ch.isdigit()) or 0))
    selected_assets = st.multiselect("Asset_ID", asset_options, default=asset_options)
    traffic_options = sorted(df_all["Traffic_Status"].unique())
    selected_traffic = st.multiselect("Traffic_Status", traffic_options, default=traffic_options)

    min_date = df_all["Timestamp"].min().date()
    max_date = df_all["Timestamp"].max().date()
    date_range = st.date_input("Date range", value=(min_date, max_date), min_value=min_date, max_value=max_date)


if isinstance(date_range, (tuple, list)) and len(date_range) == 2:
    start_date, end_date = date_range
elif isinstance(date_range, (tuple, list)) and len(date_range) == 1:
    start_date = end_date = date_range[0]
else:
    start_date = end_date = date_range

mask = (
    df_all["Asset_ID"].isin(selected_assets)
    & df_all["Traffic_Status"].isin(selected_traffic)
    & (df_all["Timestamp"].dt.date >= start_date)
    & (df_all["Timestamp"].dt.date <= end_date)
)
df = df_all[mask].copy()

# ---------------------------------------------------------------------------
# Header
# ---------------------------------------------------------------------------
st.title("Smart Logistics Delay Intelligence")
st.markdown(
    '<p class="subtitle">Problem - Data - Insights - Deployment: diagnosing, predicting and reducing shipment delay.</p>',
    unsafe_allow_html=True,
)

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "Executive Overview",
        "Data & Exploratory Analysis",
        "Model Comparison & Selection",
        "Model Stats & Recommendations",
        "AI Logistics Assistant",
    ]
)

# ===========================================================================
# TAB 1: Executive Overview
# ===========================================================================
with tab1:
    st.markdown('<span class="stage-tag">PDID Stage: Problem</span>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="framing-box">
        <b>Operational problem.</b> Shipment delays increase cost, damage service levels and leave assets idle.
        Operations teams need to know where delay concentrates and which controllable conditions drive it.<br><br>
        <b>Core goal.</b> Quantify delay exposure, identify its drivers, and provide a pre-shipment risk model that
        supports proactive intervention.<br><br>
        <b>Guiding questions.</b>
        (1) What share of shipments is delayed, and how does it vary by traffic, asset, time and geography?
        (2) Which operational variables are associated with delay?
        (3) Can delay be predicted from information available before the outcome, without leakage?
        </div>
        """,
        unsafe_allow_html=True,
    )

    if df.empty:
        st.warning("No shipments match the current filters. Broaden the sidebar selections.")
    else:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Total Shipments", f"{len(df):,}")
        k2.metric("Delay Rate (%)", f"{df[TARGET].mean() * 100:.1f}%")
        k3.metric("Mean Waiting Time (min)", f"{df['Waiting_Time'].mean():.1f}")
        k4.metric("Mean Asset Utilization (%)", f"{df['Asset_Utilization'].mean():.1f}")

        st.markdown("")
        left, right = st.columns([1.15, 1])

        with left:
            geo = px.scatter_geo(
                df,
                lat="Latitude",
                lon="Longitude",
                color="Outcome",
                color_discrete_map=OUTCOME_COLORS,
                category_orders={"Outcome": ["On-Time", "Delayed"]},
                hover_name="Asset_ID",
                hover_data={
                    "Latitude": ":.2f",
                    "Longitude": ":.2f",
                    "Traffic_Status": True,
                    "Waiting_Time": True,
                    "Asset_Utilization": ":.1f",
                    "Shipment_Status": True,
                    "Outcome": False,
                },
                projection="natural earth",
                opacity=0.75,
            )
            geo.update_traces(marker=dict(size=7, line=dict(width=0.4, color="white")))
            geo.update_geos(
                showland=True,
                landcolor="#eef1f5",
                showcountries=True,
                countrycolor="#d5dbe3",
                showocean=True,
                oceancolor="#f8fbff",
                lataxis_showgrid=False,
                lonaxis_showgrid=False,
            )
            style_figure(geo, height=440, title="Shipment locations by delay outcome")
            geo.update_layout(legend_title_text="")
            st.plotly_chart(geo, width="stretch")

        with right:
            ts = df.copy()
            ts["Period"] = ts["Timestamp"].dt.to_period("M").dt.to_timestamp()
            monthly = ts.groupby("Period").agg(Shipments=(TARGET, "size"), Delay_Rate=(TARGET, "mean")).reset_index()
            fig_ts = make_subplots(specs=[[{"secondary_y": True}]])
            fig_ts.add_trace(
                go.Bar(x=monthly["Period"], y=monthly["Shipments"], name="Shipments", marker_color=GREY, opacity=0.75),
                secondary_y=False,
            )
            fig_ts.add_trace(
                go.Scatter(
                    x=monthly["Period"],
                    y=monthly["Delay_Rate"] * 100,
                    name="Delay rate (%)",
                    mode="lines+markers",
                    line=dict(color=RED, width=3),
                ),
                secondary_y=True,
            )
            fig_ts.update_yaxes(title_text="Shipments", secondary_y=False)
            fig_ts.update_yaxes(title_text="Delay rate (%)", secondary_y=True, range=[0, 100])
            style_figure(fig_ts, height=440, title="Monthly shipment volume and delay rate")
            st.plotly_chart(fig_ts, width="stretch")

        st.caption(
            "Locations are spread across the globe, so the map is a descriptive view of where shipments were recorded, "
            "not evidence of a regional effect. Monthly points are based on a limited number of shipments per month."
        )

        heavy = df[df["Traffic_Status"] == "Heavy"]
        non_heavy = df[df["Traffic_Status"] != "Heavy"]
        if len(heavy) > 0 and len(non_heavy) > 0:
            st.info(
                f"Headline insight: shipments under Heavy traffic are delayed {heavy[TARGET].mean():.1%} of the time, "
                f"compared with {non_heavy[TARGET].mean():.1%} under other traffic conditions "
                f"(current filter selection)."
            )

# ===========================================================================
# TAB 2: Data & Exploratory Analysis
# ===========================================================================
with tab2:
    st.markdown('<span class="stage-tag">PDID Stage: Data</span>', unsafe_allow_html=True)
    st.subheader("Data Preparation Summary")

    n_missing = int((df_all["Logistics_Delay_Reason"] == "No_Reason_Logged").sum())
    c1, c2 = st.columns([1.2, 1])
    with c1:
        st.markdown(
            f"""
            **Cleaning and preparation steps**
            - Source: {len(df_all):,} shipment records and 16 raw columns, no duplicate rows.
            - `Timestamp` parsed to datetime; `Hour`, `Day_of_Week` (0 = Monday), `Is_Weekend` and `Month` engineered.
            - Missing values: {n_missing} blank entries in `Logistics_Delay_Reason` were imputed as `No_Reason_Logged`,
              so no records were dropped. All other columns are complete.
            - Outlier screen (1.5 x IQR) on operational fields found values within plausible, bounded operating ranges;
              no rows were removed or capped.
            - Target `Logistics_Delay`: 1 = Delayed, 0 = On-Time.
            """
        )
    with c2:
        st.markdown("**Anti-leakage rules for predictive modeling**")
        st.dataframe(EXCLUDED_FEATURES, hide_index=True, width="stretch")
        st.caption(
            "Retained model features: " + ", ".join(MODEL_FEATURES) + ". `Month` is kept for descriptive analysis only."
        )

    status_check = df_all[df_all["Shipment_Status"] == "Delayed"][TARGET]
    if len(status_check) > 0:
        st.warning(
            f"Leakage check: {status_check.mean():.0%} of shipments with Shipment_Status = Delayed have "
            f"Logistics_Delay = 1, confirming that status encodes the outcome and must stay out of the feature matrix."
        )

    st.markdown("**Data quality summary**")
    st.dataframe(data_quality_table(df_all), hide_index=True, width="stretch")
    with st.expander("Data preview (first 100 rows of current filter selection)"):
        st.dataframe(df.drop(columns=["Outcome"]).head(100), hide_index=True, width="stretch")

    st.divider()
    st.markdown('<span class="stage-tag">PDID Stage: Insights (descriptive)</span>', unsafe_allow_html=True)
    st.subheader("Exploratory Analysis")

    if df.empty:
        st.warning("No shipments match the current filters. Broaden the sidebar selections.")
    else:
        overall_rate = df[TARGET].mean()
        r1c1, r1c2 = st.columns(2)

        with r1c1:
            traffic = delay_rate_by(df, "Traffic_Status")
            fig = px.bar(
                traffic,
                x="Traffic_Status",
                y="Delay_Rate",
                text=traffic["Delay_Rate"].map(lambda v: f"{v:.1%}"),
                hover_data={"Shipments": True, "Delay_Rate": ":.1%"},
                color_discrete_sequence=[NAVY],
            )
            fig.add_hline(y=overall_rate, line_dash="dash", line_color=RED, annotation_text="Overall rate")
            fig.update_yaxes(tickformat=".0%", range=[0, 1.1], title="Delay rate")
            fig.update_xaxes(title="")
            fig.update_traces(textposition="outside")
            style_figure(fig, height=380, title="Delay rate by traffic status")
            st.plotly_chart(fig, width="stretch")

        with r1c2:
            asset = delay_rate_by(df, "Asset_ID")
            asset["order"] = asset["Asset_ID"].str.extract(r"(\d+)").astype(float)
            asset = asset.sort_values("order")
            fig = make_subplots(specs=[[{"secondary_y": True}]])
            fig.add_trace(
                go.Bar(x=asset["Asset_ID"], y=asset["Shipments"], name="Shipments", marker_color=GREY, opacity=0.75),
                secondary_y=False,
            )
            fig.add_trace(
                go.Scatter(
                    x=asset["Asset_ID"],
                    y=asset["Delay_Rate"] * 100,
                    name="Delay rate (%)",
                    mode="lines+markers",
                    line=dict(color=RED, width=3),
                ),
                secondary_y=True,
            )
            fig.add_hline(y=overall_rate * 100, line_dash="dash", line_color=NAVY, secondary_y=True)
            fig.update_yaxes(title_text="Shipments", secondary_y=False)
            fig.update_yaxes(title_text="Delay rate (%)", secondary_y=True, range=[0, 100])
            style_figure(fig, height=380, title="Delay rate and volume by asset")
            st.plotly_chart(fig, width="stretch")

        r2c1, r2c2 = st.columns(2)
        for col, container in [("Waiting_Time", r2c1), ("Asset_Utilization", r2c2)]:
            with container:
                fig = px.histogram(
                    df,
                    x=col,
                    color="Outcome",
                    nbins=30,
                    barmode="overlay",
                    opacity=0.6,
                    marginal="box",
                    color_discrete_map=OUTCOME_COLORS,
                    category_orders={"Outcome": ["On-Time", "Delayed"]},
                )
                fig.update_layout(legend_title_text="")
                style_figure(fig, height=420, title=f"{col} by delay outcome")
                st.plotly_chart(fig, width="stretch")

        corr_cols = [
            "Latitude",
            "Longitude",
            "Inventory_Level",
            "Temperature",
            "Humidity",
            "Waiting_Time",
            "User_Transaction_Amount",
            "User_Purchase_Frequency",
            "Asset_Utilization",
            "Demand_Forecast",
            "Hour",
            "Day_of_Week",
            "Is_Weekend",
            "Month",
            TARGET,
        ]
        corr = df[corr_cols].corr()
        fig = px.imshow(
            corr,
            text_auto=".2f",
            color_continuous_scale="RdBu_r",
            zmin=-1,
            zmax=1,
            aspect="auto",
        )
        fig.update_traces(textfont_size=10)
        style_figure(fig, height=600, title="Correlation heatmap of numeric features and target")
        st.plotly_chart(fig, width="stretch")

        target_corr = corr[TARGET].drop(TARGET).abs().sort_values(ascending=False)
        st.caption(
            f"Strongest linear association with delay among numeric fields: {target_corr.index[0]} "
            f"(|r| = {target_corr.iloc[0]:.2f}). Traffic_Status is categorical and is not shown in this heatmap; "
            "see the delay rate by traffic status chart above."
        )

# ===========================================================================
# TAB 3: Model Comparison & Selection
# ===========================================================================
with tab3:
    st.markdown('<span class="stage-tag">PDID Stage: Insights (predictive)</span>', unsafe_allow_html=True)
    st.subheader("Multi-Model Benchmarking")

    st.markdown(
        f"""
        **Methodology.** An 80/20 stratified train-test split (`random_state=42`) gives {bundle['n_train']} training and
        {bundle['n_test']} test shipments. Each model sits inside a `scikit-learn` pipeline with a `ColumnTransformer`:
        `StandardScaler` on {len(NUMERIC_FEATURES)} numeric features and `OneHotEncoder(handle_unknown="ignore")` on
        {len(CATEGORICAL_FEATURES)} categorical features (`{'`, `'.join(CATEGORICAL_FEATURES)}`). Cross-validated F1 uses 5-fold
        stratified folds on the training set only; all other metrics come from the untouched test set.
        The Champion Model is the one with the highest test ROC-AUC, with F1-Score as the tie-breaker.

        **Leakage control.** `Timestamp`, `Shipment_Status` and `Logistics_Delay_Reason` are excluded from the feature matrix.
        """
    )

    st.markdown(
        f"""
        <div class="champion-box"><b>Champion Model: {champion_name}</b><br>
        Test ROC-AUC {champ_row['ROC-AUC']:.3f} | F1-Score {champ_row['F1-Score']:.3f} |
        Accuracy {champ_row['Accuracy']:.3f} | 5-fold CV F1 {champ_row['CV F1 (mean)']:.3f}</div>
        """,
        unsafe_allow_html=True,
    )

    display = results_df.sort_values("ROC-AUC", ascending=False).reset_index(drop=True)
    display = display[
        ["Model", "Champion", "CV F1 (mean)", "CV F1 (std)", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    ]

    def highlight_champion(row):
        if row["Champion"] == "Champion":
            return ["background-color: #eaf6f4; font-weight: 700; color: #1d6f64"] * len(row)
        return [""] * len(row)

    styled = (
        display.style.apply(highlight_champion, axis=1)
        .format({c: "{:.3f}" for c in display.columns if c not in ["Model", "Champion"]})
    )
    st.dataframe(styled, hide_index=True, width="stretch")

    metric_cols = ["CV F1 (mean)", "Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]
    long = results_df.melt(id_vars="Model", value_vars=metric_cols, var_name="Metric", value_name="Score")
    bar = px.bar(
        long,
        x="Metric",
        y="Score",
        color="Model",
        barmode="group",
        text=long["Score"].map(lambda v: f"{v:.2f}"),
        color_discrete_sequence=[NAVY, TEAL, AMBER, GREY],
    )
    bar.update_yaxes(range=[0, 1.05])
    bar.update_traces(textposition="outside", textfont_size=10)
    style_figure(bar, height=440, title="Metric comparison across models")
    st.plotly_chart(bar, width="stretch")

    c1, c2 = st.columns(2)
    with c1:
        roc_fig = go.Figure()
        palette = {"Logistic Regression": NAVY, "Random Forest": TEAL, "Gradient Boosting": AMBER, "Support Vector Machine": GREY}
        for name, (fpr, tpr) in bundle["roc"].items():
            auc_val = results_df.set_index("Model").loc[name, "ROC-AUC"]
            roc_fig.add_trace(
                go.Scatter(
                    x=fpr,
                    y=tpr,
                    mode="lines",
                    name=f"{name} (AUC {auc_val:.3f})",
                    line=dict(color=palette[name], width=4 if name == champion_name else 2),
                )
            )
        roc_fig.add_trace(
            go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="Chance", line=dict(color="#b0b7c3", dash="dash"))
        )
        roc_fig.update_xaxes(title="False positive rate", range=[0, 1])
        roc_fig.update_yaxes(title="True positive rate", range=[0, 1.02])
        style_figure(roc_fig, height=460, title="ROC curves on the test set")
        roc_fig.update_layout(legend=dict(orientation="v", yanchor="bottom", y=0.02, xanchor="right", x=0.98))
        st.plotly_chart(roc_fig, width="stretch")

    with c2:
        cm = bundle["confusion"][champion_name]
        cm_fig = px.imshow(
            cm,
            x=["Predicted On-Time", "Predicted Delayed"],
            y=["Actual On-Time", "Actual Delayed"],
            text_auto=True,
            color_continuous_scale=[[0, "#f6f8fb"], [1, NAVY]],
            aspect="auto",
        )
        cm_fig.update_traces(textfont_size=20)
        cm_fig.update_coloraxes(showscale=False)
        style_figure(cm_fig, height=460, title=f"Confusion matrix: {champion_name}")
        st.plotly_chart(cm_fig, width="stretch")

    top_feature = importance_df.iloc[0]
    if top_feature["Feature"] == "Traffic_Status":
        st.info(
            "Interpretation note: Traffic_Status accounts for most of the predictive power across the models. "
            "Because heavy traffic is almost always associated with delay in this dataset, headline scores are driven by "
            "one strong rule; the remaining operational features add comparatively little."
        )

# ===========================================================================
# TAB 4: Model Stats & Recommendations
# ===========================================================================
with tab4:
    st.markdown('<span class="stage-tag">PDID Stage: Insights and Deployment</span>', unsafe_allow_html=True)
    st.subheader(f"Champion Model Diagnostics: {champion_name}")

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{champ_row['Accuracy']:.3f}")
    m2.metric("Precision", f"{champ_row['Precision']:.3f}")
    m3.metric("Recall", f"{champ_row['Recall']:.3f}")
    m4.metric("F1-Score", f"{champ_row['F1-Score']:.3f}")
    m5.metric("ROC-AUC", f"{champ_row['ROC-AUC']:.3f}")

    d1, d2 = st.columns([1, 1.2])
    with d1:
        report = bundle["report"].copy()
        report = report.rename(columns={"f1-score": "F1-Score", "precision": "Precision", "recall": "Recall", "support": "Support"})
        report["Support"] = report["Support"].round(0).astype(int)
        st.markdown("**Classification report (test set)**")
        st.dataframe(
            report.style.format({"Precision": "{:.3f}", "Recall": "{:.3f}", "F1-Score": "{:.3f}"}),
            width="stretch",
        )
        st.caption(
            "Importances are permutation-based: the drop in test ROC-AUC when a feature is shuffled. "
            "Values near zero mean the feature adds little beyond the others."
        )
    with d2:
        top_n = importance_df.head(10).iloc[::-1]
        imp_fig = go.Figure(
            go.Bar(
                x=top_n["Importance"],
                y=top_n["Feature"],
                orientation="h",
                error_x=dict(type="data", array=top_n["Std"]),
                marker_color=NAVY,
            )
        )
        imp_fig.update_xaxes(title="Mean decrease in ROC-AUC")
        style_figure(imp_fig, height=400, title="Top delay drivers (permutation importance)")
        st.plotly_chart(imp_fig, width="stretch")

    st.divider()
    st.subheader("Operational Recommendations")

    positive = importance_df[importance_df["Importance"] > 0.002].head(4)
    if positive.empty:
        positive = importance_df.head(3)

    traffic_stats = delay_rate_by(df_all, "Traffic_Status").set_index("Traffic_Status")["Delay_Rate"]
    wait_q = df_all["Waiting_Time"].quantile(0.75)
    util_q = df_all["Asset_Utilization"].quantile(0.75)
    asset_rates = delay_rate_by(df_all, "Asset_ID").sort_values("Delay_Rate", ascending=False)

    evidence = {
        "Traffic_Status": "Delay rate by traffic: "
        + ", ".join(f"{k} {v:.0%}" for k, v in traffic_stats.items())
        + ".",
        "Waiting_Time": f"Mean waiting time is {df_all['Waiting_Time'].mean():.1f} min; the 75th percentile is {wait_q:.0f} min. "
        f"Delayed shipments average {df_all[df_all[TARGET] == 1]['Waiting_Time'].mean():.1f} min versus "
        f"{df_all[df_all[TARGET] == 0]['Waiting_Time'].mean():.1f} min for on-time shipments.",
        "Asset_ID": f"Highest delay rates: "
        + ", ".join(f"{r.Asset_ID} {r.Delay_Rate:.0%}" for r in asset_rates.head(3).itertuples())
        + ".",
        "Asset_Utilization": f"Mean utilization is {df_all['Asset_Utilization'].mean():.1f}%; the 75th percentile is {util_q:.0f}%. "
        f"Delayed shipments average {df_all[df_all[TARGET] == 1]['Asset_Utilization'].mean():.1f}% versus "
        f"{df_all[df_all[TARGET] == 0]['Asset_Utilization'].mean():.1f}% for on-time shipments.",
    }

    rec_rows = []
    for rank, r in enumerate(positive.itertuples(), start=1):
        guide = FEATURE_GUIDANCE.get(r.Feature, {"area": "Delay reduction", "action": "Investigate this driver further."})
        rec_rows.append(
            {
                "Priority": rank,
                "Delay driver": r.Feature,
                "Model signal": f"{r.Importance:+.3f}",
                "Business impact area": guide["area"],
                "Recommended action": guide["action"],
                "Supporting evidence": evidence.get(r.Feature, "See the Exploratory Analysis tab for the distribution of this feature."),
            }
        )
    st.dataframe(pd.DataFrame(rec_rows), hide_index=True, width="stretch")

    st.markdown(
        """
        **Business impact framing**
        - **Delay reduction:** act first on the dominant driver; each avoided delay protects service level and cost.
        - **Waiting-time control:** apply dwell-time thresholds and escalation so waiting does not compound into lateness.
        - **Asset utilization:** keep planned utilization below the point where buffer capacity disappears and balance work across assets.
        """
    )
    if importance_df["Importance"].iloc[1:].max() < 0.02:
        st.caption(
            "Caution: apart from the leading driver, permutation importances are small. Treat secondary recommendations as "
            "hypotheses to validate with operational data rather than proven causes."
        )

    # -------------------------------------------------------------------
    # Risk simulator
    # -------------------------------------------------------------------
    st.divider()
    st.subheader("Shipment Risk Simulator")
    st.caption(
        f"Predictions come from the champion model ({champion_name}). Inputs not shown below (Latitude, Longitude, "
        "User_Transaction_Amount, User_Purchase_Frequency, Day_of_Week) are held at their dataset median or most common value."
    )

    asset_choices = sorted(df_all["Asset_ID"].unique(), key=lambda s: int("".join(ch for ch in s if ch.isdigit()) or 0))
    traffic_choices = sorted(df_all["Traffic_Status"].unique())

    s1, s2, s3 = st.columns(3)
    with s1:
        sim_asset = st.selectbox("Asset_ID", asset_choices, key="sim_asset")
        sim_traffic = st.selectbox("Traffic_Status", traffic_choices, index=traffic_choices.index("Clear") if "Clear" in traffic_choices else 0, key="sim_traffic")
        sim_hour = st.slider("Hour", 0, 23, int(df_all["Hour"].median()), key="sim_hour")
    with s2:
        sim_wait = st.slider(
            "Waiting_Time (min)",
            int(df_all["Waiting_Time"].min()),
            int(df_all["Waiting_Time"].max()),
            int(df_all["Waiting_Time"].median()),
            key="sim_wait",
        )
        sim_util = st.slider(
            "Asset_Utilization (%)",
            float(df_all["Asset_Utilization"].min()),
            float(df_all["Asset_Utilization"].max()),
            float(round(df_all["Asset_Utilization"].median(), 1)),
            step=0.1,
            key="sim_util",
        )
        sim_inv = st.slider(
            "Inventory_Level",
            int(df_all["Inventory_Level"].min()),
            int(df_all["Inventory_Level"].max()),
            int(df_all["Inventory_Level"].median()),
            key="sim_inv",
        )
    with s3:
        sim_temp = st.slider(
            "Temperature",
            float(df_all["Temperature"].min()),
            float(df_all["Temperature"].max()),
            float(round(df_all["Temperature"].median(), 1)),
            step=0.1,
            key="sim_temp",
        )
        sim_hum = st.slider(
            "Humidity",
            float(df_all["Humidity"].min()),
            float(df_all["Humidity"].max()),
            float(round(df_all["Humidity"].median(), 1)),
            step=0.1,
            key="sim_hum",
        )
        sim_demand = st.slider(
            "Demand_Forecast",
            int(df_all["Demand_Forecast"].min()),
            int(df_all["Demand_Forecast"].max()),
            int(df_all["Demand_Forecast"].median()),
            key="sim_demand",
        )

    default_dow = int(df_all["Day_of_Week"].mode().iloc[0])
    sim_row = pd.DataFrame(
        [
            {
                "Asset_ID": sim_asset,
                "Traffic_Status": sim_traffic,
                "Latitude": float(df_all["Latitude"].median()),
                "Longitude": float(df_all["Longitude"].median()),
                "Inventory_Level": sim_inv,
                "Temperature": sim_temp,
                "Humidity": sim_hum,
                "Waiting_Time": sim_wait,
                "User_Transaction_Amount": float(df_all["User_Transaction_Amount"].median()),
                "User_Purchase_Frequency": float(df_all["User_Purchase_Frequency"].median()),
                "Asset_Utilization": sim_util,
                "Demand_Forecast": sim_demand,
                "Hour": sim_hour,
                "Day_of_Week": default_dow,
                "Is_Weekend": int(default_dow >= 5),
            }
        ]
    )[MODEL_FEATURES]

    prob = float(bundle["pipelines"][champion_name].predict_proba(sim_row)[0, 1])
    tier, tier_class = risk_tier(prob, bundle["tier_cuts"])

    p1, p2, p3 = st.columns([1, 1, 1.4])
    p1.metric("Predicted delay probability", f"{prob:.1%}")
    p2.metric("Dataset delay rate", f"{df_all[TARGET].mean():.1%}")
    with p3:
        st.markdown(f'<div class="tier-box {tier_class}">Risk tier: {tier}</div>', unsafe_allow_html=True)
        st.caption(
            f"Tiers are set from the champion model's test-set probabilities: Low below {bundle['tier_cuts'][0]:.0%}, "
            f"Moderate up to {bundle['tier_cuts'][1]:.0%}, High above."
        )

    gauge = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob * 100,
            number={"suffix": "%", "font": {"size": 36}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": NAVY},
                "steps": [
                    {"range": [0, bundle["tier_cuts"][0] * 100], "color": "#d6efeb"},
                    {"range": [bundle["tier_cuts"][0] * 100, bundle["tier_cuts"][1] * 100], "color": "#fbe9c8"},
                    {"range": [bundle["tier_cuts"][1] * 100, 100], "color": "#f5cdc9"},
                ],
            },
        )
    )
    style_figure(gauge, height=260)
    gauge.update_layout(margin=dict(l=30, r=30, t=20, b=10))
    st.plotly_chart(gauge, width="stretch")

    actions = []
    if sim_traffic == "Heavy":
        actions.append(
            "Heavy traffic is active: re-route, delay departure or notify the customer in advance. "
            "This is the strongest delay condition observed in the data."
        )
    if sim_wait >= wait_q:
        actions.append(
            f"Waiting time of {sim_wait} min is in the top quartile (at or above {wait_q:.0f} min): escalate to the site "
            "supervisor and reduce dwell time."
        )
    if sim_util >= util_q:
        actions.append(
            f"Asset utilization of {sim_util:.1f}% is in the top quartile (at or above {util_q:.0f}%): "
            "hold buffer capacity or reassign the job to a less loaded asset."
        )
    asset_rate_lookup = asset_rates.set_index("Asset_ID")["Delay_Rate"]
    if asset_rate_lookup.get(sim_asset, 0) > df_all[TARGET].mean() + 0.05:
        actions.append(
            f"{sim_asset} has an above-average historical delay rate ({asset_rate_lookup[sim_asset]:.0%}): "
            "consider a different asset or a maintenance check."
        )
    if tier == "High":
        actions.append("High risk tier: assign a dispatcher to monitor this shipment proactively and prepare a contingency plan.")
    elif tier == "Moderate":
        actions.append("Moderate risk tier: keep standard monitoring and review again if traffic or waiting time worsens.")
    else:
        actions.append("Low risk tier: proceed under standard operating procedure.")

    st.markdown("**Recommended actions**")
    for item in actions:
        st.markdown(f"- {item}")

# ===========================================================================
# TAB 5: AI Logistics Assistant
# ===========================================================================
with tab5:
    st.markdown('<span class="stage-tag">PDID Stage: Deployment</span>', unsafe_allow_html=True)
    st.subheader("AI Logistics Assistant")
    st.caption(
        "Answers are grounded in the live dataset metrics, top delay drivers and Champion Model performance shown in this dashboard."
    )

    api_key = get_api_key()

    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []
    if "pending_prompt" not in st.session_state:
        st.session_state.pending_prompt = None

    def queue_prompt(text):
        st.session_state.pending_prompt = text

    starters = [
        "What are the main drivers of shipment delay?",
        "Which model performs best and how reliable is it?",
        "What operational actions would reduce delays most?",
    ]
    cols = st.columns(3)
    for i, (col, text) in enumerate(zip(cols, starters)):
        col.button(text, key=f"starter_{i}", on_click=queue_prompt, args=(text,), width="stretch")

    if not api_key:
        st.info(
            "Set GROQ_API_KEY in Streamlit secrets (.streamlit/secrets.toml, or the app settings on Streamlit Cloud) "
            "or as an environment variable to enable the assistant."
        )

    for msg in st.session_state.chat_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    typed = st.chat_input("Ask about delays, model performance or operational actions")
    user_prompt = typed or st.session_state.pending_prompt
    st.session_state.pending_prompt = None

    if user_prompt:
        st.session_state.chat_messages.append({"role": "user", "content": user_prompt})
        with st.chat_message("user"):
            st.markdown(user_prompt)

        with st.chat_message("assistant"):
            if not api_key:
                reply = "The assistant is not configured. Set GROQ_API_KEY in Streamlit secrets or as an environment variable."
                st.warning(reply)
            else:
                try:
                    from groq import Groq

                    client = Groq(api_key=api_key)
                    history = st.session_state.chat_messages[-10:]
                    with st.spinner("Analyzing"):
                        completion = client.chat.completions.create(
                            model="llama-3.3-70b-versatile",
                            messages=[{"role": "system", "content": build_system_prompt(df_all, bundle)}] + history,
                            temperature=0.3,
                            max_tokens=700,
                        )
                    reply = completion.choices[0].message.content
                    st.markdown(reply)
                except ImportError:
                    reply = "The groq package is not installed. Install it with: pip install groq"
                    st.error(reply)
                except Exception as exc:
                    text = str(exc)
                    lowered = text.lower()
                    kind = type(exc).__name__
                    if "401" in text or "invalid api key" in lowered or "authentication" in kind.lower():
                        reply = "The Groq API key was rejected. Check that it is valid, has no extra characters, and has not expired."
                    elif "429" in text or "ratelimit" in kind.lower():
                        reply = "The Groq service is rate limiting requests. Wait a moment and try again."
                    elif "model" in lowered and ("not found" in lowered or "decommission" in lowered or "404" in text):
                        reply = "The configured Groq model is unavailable for this key. See the technical detail below."
                    elif "proxies" in lowered or "unexpected keyword" in lowered:
                        reply = "The installed groq and httpx versions are incompatible. Upgrade with: pip install -U groq httpx"
                    elif "connection" in kind.lower() or "timeout" in kind.lower():
                        reply = "The assistant could not reach the Groq service. Check the network connection and try again."
                    else:
                        reply = "The assistant could not complete the request. See the technical detail below."
                    st.error(reply)
                    with st.expander("Technical detail"):
                        st.code(f"{kind}: {text[:600]}")
        st.session_state.chat_messages.append({"role": "assistant", "content": reply})

    if st.session_state.chat_messages:
        if st.button("Clear conversation", key="clear_chat"):
            st.session_state.chat_messages = []
            st.rerun()
