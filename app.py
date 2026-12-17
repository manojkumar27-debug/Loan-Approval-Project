"""Streamlit interface for scoring loan applicant CSV files."""
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from data_loader import FEATURES, generate_synthetic_data, load_data
from eligibility import DEFAULT_MODEL_PATH, predict_eligibility_dataframe
from preprocessing import clean_data_for_export

sns.set_theme(
    style="darkgrid",
    rc={
        "axes.facecolor": "#111c2f",
        "figure.facecolor": "#111c2f",
        "text.color": "#f1f5f9",
        "axes.labelcolor": "#f1f5f9",
        "xtick.color": "#b7c5d8",
        "ytick.color": "#b7c5d8",
        "axes.edgecolor": "#2b3d56",
        "grid.color": "#2b3d56",
    },
)


st.set_page_config(
    page_title="Loan Eligibility",
    page_icon="🏦",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        color-scheme: dark;
        --page: #0b1220;
        --panel: #111c2f;
        --panel-raised: #17243a;
        --text: #f1f5f9;
        --muted: #b7c5d8;
        --border: #2b3d56;
        --accent: #38bdf8;
    }
    html, body, [data-testid="stAppViewContainer"], .stApp {
        background: var(--page);
        color: var(--text);
    }
    [data-testid="stHeader"] {
        background: rgba(11, 18, 32, .94);
    }
    [data-testid="stSidebar"] {
        background: var(--panel);
        border-right: 1px solid var(--border);
    }
    [data-testid="stMain"] {
        background:
            radial-gradient(ellipse at 75% 0%, rgba(35, 101, 164, .20), transparent 45%),
            var(--page);
    }
    [data-testid="stMarkdownContainer"],
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stFileUploader"] label,
    label, .stCheckbox, .stRadio {
        color: var(--text);
    }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p {
        color: var(--muted);
    }
    h1, h2, h3, [data-testid="stHeader"] {
        color: var(--text);
    }
    .hero {
        padding: 1.8rem 2rem;
        border-radius: 18px;
        color: #fff;
        background: linear-gradient(120deg, #102746, #155e9b 65%, #087e8b);
        border: 1px solid rgba(148, 193, 230, .28);
        box-shadow: 0 16px 38px rgba(0, 0, 0, .24);
        margin-bottom: 1.4rem;
    }
    .hero h1 { margin: 0 0 .35rem; font-size: 2rem; }
    .hero p { margin: 0; color: #dceaff; }
    div[data-testid="stMetric"] {
        background: var(--panel);
        border: 1px solid var(--border);
        padding: 1rem;
        border-radius: 12px;
    }
    [data-testid="stMetricLabel"], [data-testid="stMetricValue"] {
        color: var(--text);
    }
    [data-testid="stFileUploaderDropzone"] {
        background: var(--panel-raised);
        border: 1px dashed #52749b;
        border-radius: 12px;
    }
    [data-testid="stFileUploaderDropzone"] *,
    [data-testid="stFileUploaderDropzone"] small {
        color: var(--text) !important;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        border: 1px solid var(--border);
        border-radius: 10px;
        overflow: hidden;
    }
    .stButton > button, .stDownloadButton > button {
        border-radius: 9px;
        font-weight: 600;
    }
    .stButton > button[kind="primary"] {
        background: #087e8b;
        border-color: #38bdf8;
        color: #fff;
    }
    .stButton > button[kind="primary"]:hover {
        background: #0e7490;
        border-color: #7dd3fc;
        color: #fff;
    }
    hr { border-color: var(--border); }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="hero">
      <h1>Loan Eligibility Review</h1>
      <p>Review decisions, model factors, risk-based rates, and applicant trends.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

model_path = Path(DEFAULT_MODEL_PATH)
if not model_path.is_file():
    st.error(
        "The trained model is missing. Train it first with "
        "`python eligibility.py train --csv \"path\\to\\training.csv\"`."
    )
    st.stop()


@st.cache_resource
def load_model(path, modified_time):
    return joblib.load(path)


artifact = load_model(str(model_path), model_path.stat().st_mtime)

with st.sidebar:
    st.header("Scoring settings")
    threshold = st.slider(
        "Eligibility probability cutoff",
        min_value=0.0,
        max_value=1.0,
        value=float(artifact["threshold"]),
        step=0.01,
        help="Applicants at or above this model probability are marked Eligible.",
    )
    st.caption(
        f"Model trained on {artifact['training_rows']:,} labeled records. "
        f"Historical approval rate: {artifact['approval_rate']:.1%}."
    )

template = generate_synthetic_data(100).drop(
    columns=["Loan_Status", "Default_Risk"]
).head(1)
template = template.drop(
    columns=[
        column for column in (
            "Target_Risk_Adjusted_Interest_Rate",
            "Target_Loan_Approved",
            "Target_Loan_Default",
        )
        if column in template
    ],
    errors="ignore",
)
st.download_button(
    "Download example applicant CSV",
    data=template.to_csv(index=False).encode("utf-8"),
    file_name="example_applicant.csv",
    mime="text/csv",
    help="This is a synthetic example row, not a real applicant.",
)

cleaned_data_path = Path("outputs") / "cleaned_data.csv"


@st.cache_data
def load_portfolio_data(path, modified_time):
    source = Path(path)
    if source.is_file():
        return clean_data_for_export(pd.read_csv(source))
    return clean_data_for_export(load_data())


portfolio_data = load_portfolio_data(
    str(cleaned_data_path),
    cleaned_data_path.stat().st_mtime if cleaned_data_path.is_file() else 0,
)
portfolio_features = [
    "F05_Monthly_Income",
    "F09_CIBIL_Score",
    "F21_Total_Outstanding_Debt",
    "F22_DTI_Ratio",
    "F23_Credit_Utilization_Ratio",
    "F37_On_Time_Payment_Pct",
]
portfolio_features = [
    column for column in portfolio_features if column in portfolio_data
]

st.subheader("Loan portfolio analytics")
st.caption(
    "Explore the cleaned portfolio dataset. Charts describe historical records "
    "and do not establish causal relationships or lending policy."
)
dashboard_tab, statistics_tab, relationships_tab = st.tabs(
    ["Portfolio dashboard", "Statistics", "Correlation & PCA"]
)

with dashboard_tab:
    metric_columns = st.columns(4)
    metric_columns[0].metric("Applicants", f"{len(portfolio_data):,}")
    metric_columns[1].metric(
        "Historical approval rate", f"{portfolio_data['Loan_Status'].mean():.1%}"
    )
    metric_columns[2].metric(
        "Historical default rate", f"{portfolio_data['Default_Risk'].mean():.1%}"
    )
    metric_columns[3].metric(
        "Median monthly income",
        f"{portfolio_data['F05_Monthly_Income'].median():,.0f}",
    )

    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    approval_counts = portfolio_data["Loan_Status"].value_counts().reindex([0, 1], fill_value=0)
    axes[0].bar(
        ["Rejected", "Approved"], approval_counts.to_numpy(),
        color=["#f87171", "#38bdf8"],
    )
    axes[0].set(title="Loan approval decisions", ylabel="Applicants")
    default_rates = portfolio_data.groupby("Loan_Status")["Default_Risk"].mean().reindex([0, 1])
    axes[1].bar(
        ["Rejected", "Approved"], default_rates.to_numpy(),
        color=["#f87171", "#38bdf8"],
    )
    axes[1].set(title="Observed default rate by approval outcome", ylabel="Default rate")
    axes[1].set_ylim(0, 1)
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)

    st.download_button(
        "Download cleaned portfolio CSV",
        data=portfolio_data.to_csv(index=False).encode("utf-8"),
        file_name="cleaned_data.csv",
        mime="text/csv",
    )

with statistics_tab:
    selected_feature = st.selectbox(
        "Distribution parameter",
        options=portfolio_features,
        format_func=lambda column: column.split("_", 1)[-1].replace("_", " "),
    )
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    sns.histplot(
        data=portfolio_data,
        x=selected_feature,
        hue="Loan_Status",
        bins=30,
        element="step",
        stat="count",
        common_norm=False,
        ax=axes[0],
    )
    axes[0].set(title=f"{selected_feature} distribution", ylabel="Applicants")
    sns.boxplot(
        data=portfolio_data,
        x="Loan_Status",
        y=selected_feature,
        hue="Loan_Status",
        legend=False,
        order=[0, 1],
        ax=axes[1],
        palette={0: "#f87171", 1: "#38bdf8"},
    )
    axes[1].set(
        title=f"{selected_feature} by approval outcome",
        xlabel="Loan status (0 = rejected, 1 = approved)",
    )
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)

with relationships_tab:
    numeric_features = [
        column for column in FEATURES
        if column in portfolio_data
        and pd.api.types.is_numeric_dtype(portfolio_data[column])
    ]
    correlation = portfolio_data[numeric_features].corr()
    figure, axis = plt.subplots(figsize=(10, 8))
    sns.heatmap(
        correlation,
        cmap="coolwarm",
        center=0,
        vmin=-1,
        vmax=1,
        ax=axis,
        cbar_kws={"label": "Pearson correlation"},
    )
    axis.set_title("Credit-feature correlation matrix")
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)

    scaled_features = StandardScaler().fit_transform(
        portfolio_data[numeric_features].astype(float)
    )
    pca = PCA(n_components=2, random_state=42)
    components = pca.fit_transform(scaled_features)
    pca_data = pd.DataFrame(
        {
            "PC1": components[:, 0],
            "PC2": components[:, 1],
            "Loan status": portfolio_data["Loan_Status"].map(
                {0: "Rejected", 1: "Approved"}
            ).to_numpy(),
        },
        index=portfolio_data.index,
    )
    pca_sample = pca_data.sample(n=min(2000, len(pca_data)), random_state=42)
    figure, axes = plt.subplots(1, 2, figsize=(12, 4))
    variance = pca.explained_variance_ratio_
    axes[0].bar(["PC1", "PC2"], variance, color=["#38bdf8", "#2dd4bf"])
    axes[0].set(
        title=f"PCA explained variance ({variance.sum():.1%} total)",
        ylabel="Explained variance ratio",
    )
    sns.scatterplot(
        data=pca_sample,
        x="PC1",
        y="PC2",
        hue="Loan status",
        alpha=0.65,
        s=22,
        palette={"Rejected": "#f87171", "Approved": "#38bdf8"},
        ax=axes[1],
    )
    axes[1].set(title="PCA projection by historical approval outcome")
    figure.tight_layout()
    st.pyplot(figure, clear_figure=True)

uploaded_file = st.file_uploader(
    "Upload applicant data",
    type=["csv"],
    help="CSV must include the model input columns F01 through F60. Approval labels are not needed.",
)

if uploaded_file is not None:
    try:
        applicants = pd.read_csv(uploaded_file)
        if applicants.empty:
            st.error("The uploaded CSV has no applicant rows.")
            st.stop()

        st.subheader("Applicant data")
        st.caption(f"{len(applicants):,} applicant row(s) detected.")
        st.dataframe(applicants.head(5), use_container_width=True, hide_index=True)

        result_key = (uploaded_file.name, uploaded_file.size, threshold)
        if st.button("Analyze eligibility", type="primary"):
            predictions = predict_eligibility_dataframe(
                applicants, artifact, threshold=threshold
            )
            st.session_state["eligibility_results"] = (result_key, predictions)

        stored_results = st.session_state.get("eligibility_results")
        if stored_results is not None and stored_results[0] == result_key:
            results = stored_results[1]
            eligible = int((results["predicted_eligibility"] == "Eligible").sum())
            not_eligible = len(results) - eligible
            mean_probability = results["approval_probability"].mean()

            st.subheader("Analysis results")
            metric1, metric2, metric3 = st.columns(3)
            metric1.metric("Eligible", f"{eligible:,}")
            metric2.metric("Not eligible", f"{not_eligible:,}")
            metric3.metric("Mean approval probability", f"{mean_probability:.1%}")

            chart_column1, chart_column2 = st.columns(2)
            decision_counts = (
                results["predicted_eligibility"].value_counts()
                .rename_axis("Decision").to_frame("Applicants")
            )
            chart_column1.subheader("Eligibility decisions")
            chart_column1.bar_chart(decision_counts)

            probability_bands = pd.cut(
                results["approval_probability"],
                bins=10,
                include_lowest=True,
                duplicates="drop",
            )
            probability_counts = (
                probability_bands.value_counts().sort_index()
                .rename_axis("Approval probability").to_frame("Applicants")
            )
            probability_counts.index = probability_counts.index.astype(str)
            chart_column2.subheader("Approval probability distribution")
            chart_column2.bar_chart(probability_counts)

            if results["recommended_interest_rate_pct"].notna().any():
                st.subheader("Recommended interest rates")
                st.bar_chart(
                    results.dropna(subset=["recommended_interest_rate_pct"])
                    .set_index(
                        "Applicant_ID" if "Applicant_ID" in results else "row_number"
                    )[["recommended_interest_rate_pct"]]
                )
            if results["pricing_status"].str.startswith(
                "Unavailable:", na=False
            ).any():
                st.info(
                    "Interest-rate estimates require training data with a "
                    "Default_Risk or Target_Loan_Default label."
                )

            st.caption(
                "Rejection factors are the largest negative contributions to the "
                "approval model score. They describe model associations, not "
                "causal findings or a complete lending decision."
            )
            st.dataframe(results, use_container_width=True, hide_index=True)
            st.download_button(
                "Download predictions",
                data=results.to_csv(index=False).encode("utf-8"),
                file_name="eligibility_predictions.csv",
                mime="text/csv",
            )
    except (ValueError, KeyError) as exc:
        st.error(f"Could not analyze the uploaded CSV: {exc}")

st.divider()
st.caption(
    "Prototype only: predictions reflect patterns in historical labels and are "
    "not a validated credit policy. Do not use this model as the sole basis for "
    "real lending decisions."
)
