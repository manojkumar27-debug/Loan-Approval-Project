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
    .stApp { background: #f5f7fb; }
    [data-testid="stHeader"] { background: rgba(245, 247, 251, .92); }
    .hero {
        padding: 1.8rem 2rem;
        border-radius: 18px;
        color: #fff;
        background: linear-gradient(120deg, #123b70, #216bb3);
        margin-bottom: 1.4rem;
    }
    .hero h1 { margin: 0 0 .35rem; font-size: 2rem; }
    .hero p { margin: 0; color: #dceaff; }
    div[data-testid="stMetric"] {
        background: #fff;
        border: 1px solid #e6eaf0;
        padding: 1rem;
        border-radius: 12px;
    }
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
