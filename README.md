# Loan approval eligibility model

This project can train a reusable classifier from labeled loan-approval records
and apply it to a separate CSV of applicants. The eligibility workflow uses
`Target_Loan_Approved` (or `Loan_Status`) as its label and trains on every
labeled row. The preprocessing pipeline and classifier are saved together so
the exact same transformations are applied when scoring new applicants.

## Train

From the project directory, run:

```powershell
python eligibility.py train --csv "C:\Users\user\Downloads\Loan_Approval_Credit_Risk_10000_Records.csv"
```

By default, the trained model is saved to
`outputs\loan_eligibility_model.joblib`. You can choose a different location
with `--model`.

## Score new applicants

Create a CSV with the same model input columns as the training data. The
approval/default target columns are not required. Then run:

```powershell
python eligibility.py predict --csv "C:\path\to\new_applicants.csv"
```

The default output is `outputs\eligibility_predictions.csv`. It contains each
applicant's approval probability and a threshold-based `Eligible` or
`Not eligible` prediction, plus the strongest model factors lowering the score
for rejected applicants. When training data includes `Default_Risk` (or
`Target_Loan_Default`) labels, the output also includes a default probability
and an optimized annual interest-rate estimate for eligible applicants.
Rates are unavailable when training has no default labels or when an applicant
is rejected or has no feasible rate under the configured pricing limits. The
default cutoff is 0.5; override it with `--threshold`, for example
`--threshold 0.6`.

## Web interface

After training the model, launch the applicant-scoring dashboard with:

```powershell
python -m streamlit run app.py
```

Upload an applicant CSV in the browser, choose the probability cutoff, and
select **Analyze eligibility**. The dashboard includes portfolio overview,
approval and default comparisons, feature distributions, a correlation heatmap,
and PCA plots, as well as applicant scoring charts, rejection factors, and
available rate estimates.

## Cleaned dataset and analysis

Run the end-to-end workflow with `python main.py`. After the source data is
loaded, duplicate rows are removed, impossible negative numeric values are
treated as missing, and remaining numeric and categorical values are imputed
for analysis. The resulting 10,000-row dataset is saved to
`outputs\cleaned_data.csv` and can be downloaded from the dashboard. The CIBIL
missing-value flag is retained so median imputation does not hide missing
credit scores. Model preprocessing still fits its imputation separately on
training data to avoid evaluation leakage.

Applicant inputs must include the 60 `F01_...` through `F60_...` model
features. Source-specific aliases used by the training CSV are normalized.
When absent, loan amount is estimated as six months of monthly income,
tenure defaults to 36 months, and purpose defaults to `Unspecified`, matching
the current dataset loader behavior.

This is a prototype trained to reproduce historical labels, not a validated
credit policy. Its probabilities and predictions should not be used as the
sole basis for real lending decisions; assess data quality, model performance,
and fairness with appropriate human and regulatory review first.
