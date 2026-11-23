"""Streamlit interface for scoring loan applicant CSV files."""
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

from data_loader import generate_synthetic_data
from eligibility import DEFAULT_MODEL_PATH, predict_eligibility_dataframe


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
      <p>Score one or more applicant records with the trained approval model.</p>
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
