"""Dataset loading, schema normalization, and reproducible synthetic data."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import pandas as pd

RANDOM_STATE = 42
FEATURES = [f"F{i:02d}_{name}" for i, name in enumerate([
    "Age", "Years_at_Current_Job", "Residential_Status", "Number_of_Dependents",
    "Monthly_Income", "Education_Level", "Marital_Status", "City_Tier_Risk_Score",
    "CIBIL_Score", "CIBIL_Missing_Flag", "Total_Active_Credit_Accounts",
    "Closed_Credit_Accounts", "Age_of_Oldest_Credit_Line", "Credit_Inquiries_3M",
    "Credit_Inquiries_6M", "Credit_Inquiries_12M", "Active_Secured_Loans",
    "Active_Unsecured_Loans", "Total_Sanctioned_Credit_Limit",
    "Current_Revolving_Balance", "Total_Outstanding_Debt", "DTI_Ratio",
    "Credit_Utilization_Ratio", "Max_Credit_Utilization_12M",
    "Monthly_Fixed_Obligations", "Secured_to_Total_Debt_Ratio",
    "Unsecured_to_Total_Debt_Ratio", "Cards_Above_80Pct_Util",
    "Available_Credit_Limit_Pct", "Total_Revolving_Credit_Balance",
    "30Plus_DPD_6M", "30Plus_DPD_12M", "60Plus_DPD_24M",
    "90Plus_DPD_Historical", "Worst_Delinquency_Status", "Total_Missed_Payments",
    "On_Time_Payment_Pct", "Days_Since_Last_DPD", "Settled_WrittenOff_Accounts",
    "Previous_Loan_Default_Flag", "Recent_Payment_Consistency_Score",
    "Max_Consecutive_OnTime_Months", "Avg_Delay_Days_Missed",
    "Min_Due_Only_Payment_Freq", "CC_Cash_Advance_Freq",
    "Avg_Monthly_Balance_3M", "Avg_Monthly_Balance_6M",
    "Avg_Monthly_Balance_12M", "Minimum_Monthly_Balance",
    "Bounced_Checks_NACH_Failures", "Total_Monthly_Cash_Inflows",
    "Total_Monthly_Cash_Outflows", "Savings_to_Income_Ratio",
    "High_Value_Tx_Freq", "Digital_Wallet_P2P_Count", "Utility_Bill_Regularity",
    "Avg_Daily_Closing_Balance", "Debit_to_Credit_Ratio",
    "Account_Overdrawn_Incidents", "Monthly_Cash_Flow_Volatility"
], start=1)]

ALIASES = {
    "F08_City_Tier": "F08_City_Tier_Risk_Score",
    "F13_Age_of_Oldest_Credit_Line_Months": "F13_Age_of_Oldest_Credit_Line",
    "F22_Debt_to_Income_Ratio": "F22_DTI_Ratio",
    "F28_Cards_Above_80Pct_Utilization": "F28_Cards_Above_80Pct_Util",
    "F39_Settled_Written_Off_Accounts": "F39_Settled_WrittenOff_Accounts",
    "F42_Max_Consecutive_On_Time_Months": "F42_Max_Consecutive_OnTime_Months",
    "F56_Utility_Bill_Payment_Regularity": "F56_Utility_Bill_Regularity",
    "F35_Worst_Delinquency_Status_Ever": "F35_Worst_Delinquency_Status",
    "F36_Total_Missed_Delayed_Payments": "F36_Total_Missed_Payments",
    "F38_Days_Since_Last_Past_Due": "F38_Days_Since_Last_DPD",
    "F43_Average_Delay_Days_When_Missed": "F43_Avg_Delay_Days_Missed",
    "F44_Minimum_Due_Only_Payment_Freq": "F44_Min_Due_Only_Payment_Freq",
    "F54_High_Value_Tx_Frequency": "F54_High_Value_Tx_Freq",
    "F55_Digital_Wallet_UPI_Count": "F55_Digital_Wallet_P2P_Count",
    "F57_Average_Daily_Closing_Balance": "F57_Avg_Daily_Closing_Balance",
    "F60_Monthly_Cash_Flow_Volatility": "F60_Monthly_Cash_Flow_Volatility",
    "Target_Loan_Approved": "Loan_Status",
    "Target_Loan_Default": "Default_Risk",
}


def normalize_schema(
    df: pd.DataFrame,
    require_targets: Sequence[str] = ("Loan_Status", "Default_Risk"),
) -> pd.DataFrame:
    """Map common source-specific field names to the canonical project schema."""
    df = df.copy()
    rename = {old: new for old, new in ALIASES.items()
              if old in df.columns and new not in df.columns}
    df.rename(columns=rename, inplace=True)
    if "F10_CIBIL_Missing_Flag" not in df and "F09_CIBIL_Score" in df:
        df["F10_CIBIL_Missing_Flag"] = df["F09_CIBIL_Score"].isna().astype(int)
    if "Loan_Status" not in df and "Target_Loan_Approved" in df:
        df["Loan_Status"] = df["Target_Loan_Approved"]
    if "Default_Risk" not in df and "Target_Loan_Default" in df:
        df["Default_Risk"] = df["Target_Loan_Default"]
    if "Loan_Amount" not in df:
        if "F05_Monthly_Income" not in df:
            raise ValueError("Loan_Amount is absent and Monthly_Income is unavailable for deriving it.")
        # Source does not provide principal; use a transparent six-month-income proxy.
        df["Loan_Amount"] = (pd.to_numeric(df["F05_Monthly_Income"], errors="coerce") * 6).clip(lower=1000)
    if "Loan_Tenure_Months" not in df:
        df["Loan_Tenure_Months"] = 36
    if "Loan_Purpose" not in df:
        df["Loan_Purpose"] = "Unspecified"
    missing_features = sorted(set(FEATURES) - set(df.columns))
    if missing_features:
        raise ValueError(f"Dataset is missing required credit features: {missing_features}")
    for target in require_targets:
        if target not in df:
            raise ValueError(f"Dataset must contain {target} or its supported alias.")
    for target in require_targets:
        df[target] = pd.to_numeric(df[target], errors="coerce")
    if require_targets:
        df = df.dropna(subset=list(require_targets))
    for target in require_targets:
        values = set(df[target].unique())
        if not values.issubset({0, 1}):
            raise ValueError(f"{target} must be encoded as binary 0/1; found {values}.")
        df[target] = df[target].astype(int)
    return df.reset_index(drop=True)


def load_data(csv_path: Optional[str] = None, n_samples: int = 10000) -> pd.DataFrame:
    """Load a user CSV, discover the attached sample, or generate synthetic data."""
    candidates = []
    if csv_path:
        candidates.append(Path(csv_path).expanduser())
    candidates.extend([
        Path("data/Loan_Approval_Credit_Risk_10000_Records.csv"),
        Path(r"C:\Users\user\Downloads\Loan_Approval_Credit_Risk_10000_Records.csv"),
    ])
    for path in candidates:
        if path.is_file():
            return normalize_schema(pd.read_csv(path))
    if csv_path:
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    return generate_synthetic_data(n_samples)


def generate_synthetic_data(n_samples: int = 10000) -> pd.DataFrame:
    """Generate a correlated 60-feature benchmark with realistic binary outcomes."""
    if n_samples < 100:
        raise ValueError("n_samples must be at least 100 for stratified evaluation.")
    rng = np.random.default_rng(RANDOM_STATE)
    n = n_samples
    quality = rng.normal(size=n)
    income = np.clip(rng.lognormal(np.log(55000), .48, n), 15000, 350000)
    age = rng.integers(21, 66, n)
    cibil = np.clip(680 + 65 * quality + rng.normal(0, 45, n), 300, 900)
    missing = (rng.random(n) < .17).astype(int)
    cibil[missing == 1] = np.nan
    df = pd.DataFrame(index=np.arange(n))
    def put(i, name, values):
        df[f"F{i:02d}_{name}"] = values
    put(1, "Age", age)
    put(2, "Years_at_Current_Job", np.clip(rng.gamma(2.2, 2.2, n), 0, age - 18))
    put(3, "Residential_Status", rng.choice(["Owned", "Rented", "Mortgaged", "Living with Parents"], n,
                                              p=[.30, .32, .25, .13]))
    put(4, "Number_of_Dependents", rng.poisson(1.3, n).clip(0, 7))
    put(5, "Monthly_Income", income)
    put(6, "Education_Level", rng.choice(["High School", "Undergraduate", "Graduate", "Postgraduate"], n))
    put(7, "Marital_Status", rng.choice(["Single", "Married", "Divorced", "Widowed"], n))
    put(8, "City_Tier_Risk_Score", rng.choice([1, 2, 3], n, p=[.45, .35, .20]))
    put(9, "CIBIL_Score", cibil)
    put(10, "CIBIL_Missing_Flag", missing)
    active = rng.poisson(3.2, n).clip(0, 12)
    put(11, "Total_Active_Credit_Accounts", active)
    put(12, "Closed_Credit_Accounts", rng.poisson(3, n))
    put(13, "Age_of_Oldest_Credit_Line", rng.integers(0, 300, n))
    for i, name, scale in [(14, "Credit_Inquiries_3M", 1.0), (15, "Credit_Inquiries_6M", 1.8),
                           (16, "Credit_Inquiries_12M", 3.2)]:
        put(i, name, rng.poisson(scale, n))
    put(17, "Active_Secured_Loans", rng.binomial(active, .45))
    put(18, "Active_Unsecured_Loans", rng.binomial(active, .55))
    limit = np.clip(income * rng.uniform(2, 10, n), 10000, 3000000)
    util = np.clip(rng.beta(2.2, 3.5, n) + .08 * (quality < -1), 0, .99)
    debt = np.clip(income * rng.gamma(8, .42, n), 0, 5000000)
    put(19, "Total_Sanctioned_Credit_Limit", limit)
    put(20, "Current_Revolving_Balance", limit * util)
    put(21, "Total_Outstanding_Debt", debt)
    put(22, "DTI_Ratio", np.clip(debt / (income * 12), 0, 3))
    put(23, "Credit_Utilization_Ratio", util)
    put(24, "Max_Credit_Utilization_12M", np.clip(util + rng.uniform(0, .3, n), 0, 1))
    put(25, "Monthly_Fixed_Obligations", income * np.clip(rng.normal(.28, .14, n), .03, 1.2))
    secured_share = rng.beta(2, 2, n)
    put(26, "Secured_to_Total_Debt_Ratio", secured_share)
    put(27, "Unsecured_to_Total_Debt_Ratio", 1 - secured_share)
    put(28, "Cards_Above_80Pct_Util", rng.poisson(.5, n))
    put(29, "Available_Credit_Limit_Pct", 1 - util)
    put(30, "Total_Revolving_Credit_Balance", limit * util * rng.uniform(.7, 1.1, n))
    dpd = np.clip(rng.poisson(.5 + .4 * (quality < 0), n), 0, 8)
    for i, name, mult in [(31, "30Plus_DPD_6M", .25), (32, "30Plus_DPD_12M", .45),
                          (33, "60Plus_DPD_24M", .20), (34, "90Plus_DPD_Historical", .08)]:
        put(i, name, rng.binomial(dpd, mult))
    put(35, "Worst_Delinquency_Status", rng.choice([0, 30, 60, 90], n, p=[.75, .16, .07, .02]))
    put(36, "Total_Missed_Payments", dpd)
    put(37, "On_Time_Payment_Pct", np.clip(.92 + .06 * quality - .12 * dpd / 5 + rng.normal(0, .06, n), 0, 1))
    put(38, "Days_Since_Last_DPD", np.where(dpd == 0, 999, rng.integers(0, 730, n)))
    for i, name, values in [
        (39, "Settled_WrittenOff_Accounts", rng.binomial(1, .035 + .025 * (quality < -1), n)),
        (40, "Previous_Loan_Default_Flag", rng.binomial(1, .05 + .08 * (quality < -1), n)),
        (41, "Recent_Payment_Consistency_Score", np.clip(75 + 15 * quality + rng.normal(0, 12, n), 0, 100)),
        (42, "Max_Consecutive_OnTime_Months", rng.integers(0, 73, n)),
        (43, "Avg_Delay_Days_Missed", rng.gamma(1.3, 5, n)),
        (44, "Min_Due_Only_Payment_Freq", rng.beta(1, 12, n)),
        (45, "CC_Cash_Advance_Freq", rng.poisson(.35, n)),
    ]:
        put(i, name, values)
    balance = income * rng.normal(1.1, .55, n).clip(.05, 5)
    for i, name, factor in [(46, "Avg_Monthly_Balance_3M", .96), (47, "Avg_Monthly_Balance_6M", 1),
                            (48, "Avg_Monthly_Balance_12M", 1.04)]:
        put(i, name, balance * factor + rng.normal(0, 5000, n))
    put(49, "Minimum_Monthly_Balance", balance * rng.uniform(.05, .6, n))
    put(50, "Bounced_Checks_NACH_Failures", rng.poisson(.12 + .25 * (quality < -1), n))
    put(51, "Total_Monthly_Cash_Inflows", income * rng.uniform(1, 2.2, n))
    put(52, "Total_Monthly_Cash_Outflows", income * rng.uniform(.65, 1.5, n))
    put(53, "Savings_to_Income_Ratio", np.clip(rng.normal(.12, .09, n), 0, .6))
    put(54, "High_Value_Tx_Freq", rng.poisson(4, n))
    put(55, "Digital_Wallet_P2P_Count", rng.poisson(22, n))
    put(56, "Utility_Bill_Regularity", np.clip(88 + quality * 6 + rng.normal(0, 12, n), 0, 100))
    put(57, "Avg_Daily_Closing_Balance", balance * rng.uniform(.8, 1.2, n))
    put(58, "Debit_to_Credit_Ratio", np.clip(rng.normal(.85, .3, n), .1, 2))
    put(59, "Account_Overdrawn_Incidents", rng.poisson(.15 + .3 * (quality < -1), n))
    put(60, "Monthly_Cash_Flow_Volatility", np.clip(rng.lognormal(8.7, .55, n), 100, 100000))
    score = (-1.25 * quality + .65 * (util - .4) + .45 * (debt / (income * 12) - .5)
             + .6 * (dpd > 1) + .65 * missing + rng.normal(0, .65, n))
    p_default = 1 / (1 + np.exp(-score))
    df["Loan_Status"] = rng.binomial(1, 1 / (1 + np.exp(-(-.1 + .85 * quality - .4 * util))), n)
    df["Default_Risk"] = rng.binomial(1, p_default)
    df["Loan_Amount"] = np.clip(income * rng.uniform(2, 12, n), 1000, 2500000)
    df["Loan_Tenure_Months"] = rng.choice([12, 24, 36, 48, 60], n)
    df["Loan_Purpose"] = rng.choice(["Home", "Personal", "Vehicle", "Education", "Business"], n)
    df["Applicant_ID"] = [f"SYN_{i:06d}" for i in range(n)]
    return normalize_schema(df)
