"""Large-sample two-cohort Z-tests and multiplicity correction."""
import numpy as np
import pandas as pd
from scipy.stats import norm

PREFERRED = [
    "F09_CIBIL_Score", "F05_Monthly_Income", "Loan_Amount", "F22_DTI_Ratio",
    "F23_Credit_Utilization_Ratio", "F50_Bounced_Checks_NACH_Failures",
    "F60_Monthly_Cash_Flow_Volatility",
]


def approved_rejected_z_tests(data: pd.DataFrame, output_path="outputs/z_test_results.csv"):
    """Compare loan-approval cohorts, report two-sided p-values and Bonferroni results."""
    approved = data.loc[data["Loan_Status"] == 1]
    rejected = data.loc[data["Loan_Status"] == 0]
    candidates = PREFERRED + [c for c in data.columns if c.startswith("F") and c not in PREFERRED]
    features = []
    for column in candidates:
        if column in data and pd.api.types.is_numeric_dtype(data[column]) and column not in features:
            features.append(column)
    rows = []
    for feature in features:
        a = pd.to_numeric(approved[feature], errors="coerce").dropna().to_numpy(dtype=float)
        b = pd.to_numeric(rejected[feature], errors="coerce").dropna().to_numpy(dtype=float)
        if len(a) < 2 or len(b) < 2:
            continue
        se = np.sqrt(np.var(a, ddof=1) / len(a) + np.var(b, ddof=1) / len(b))
        z = (np.mean(a) - np.mean(b)) / se if se > 0 else np.nan
        p = float(2 * norm.sf(abs(z))) if np.isfinite(z) else 1.0
        rows.append({
            "feature": feature, "approved_n": len(a), "rejected_n": len(b),
            "approved_mean": np.mean(a), "rejected_mean": np.mean(b),
            "z_statistic": z, "p_value_two_sided": p,
            "significant_alpha_0_05": p < .05,
        })
    results = pd.DataFrame(rows)
    if results.empty:
        raise ValueError("No numeric features have sufficient observations in both loan-status cohorts.")
    m = len(results)
    results["bonferroni_alpha"] = .05 / m
    results["p_value_bonferroni"] = np.minimum(results["p_value_two_sided"] * m, 1.0)
    results["significant_bonferroni"] = results["p_value_bonferroni"] < .05
    results.to_csv(output_path, index=False)
    return results
