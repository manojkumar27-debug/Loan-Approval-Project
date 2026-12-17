"""Leak-free data cleaning, imputation, encoding, and scaling."""
from __future__ import annotations

import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer, SimpleImputer
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.base import BaseEstimator, TransformerMixin

from data_loader import FEATURES

RANDOM_STATE = 42
CATEGORICAL_NOMINAL = ["F03_Residential_Status", "F07_Marital_Status", "Loan_Purpose"]
ORDINAL = ["F06_Education_Level", "F08_City_Tier_Risk_Score"]
EDUCATION_ORDER = ["Primary", "High School", "Secondary", "Undergraduate", "Graduate", "Postgraduate"]
NUMERIC = [c for c in FEATURES if c not in CATEGORICAL_NOMINAL + ORDINAL] + [
    "Loan_Amount", "Loan_Tenure_Months"
]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Train-fitted column-wise percentile clipping."""
    def __init__(self, lower=0.01, upper=0.99):
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        array = np.asarray(X, dtype=float)
        self.lower_bounds_ = np.nanquantile(array, self.lower, axis=0)
        self.upper_bounds_ = np.nanquantile(array, self.upper, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lower_bounds_, self.upper_bounds_)

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


class CibilClipper(BaseEstimator, TransformerMixin):
    def __init__(self, columns, score_column="F09_CIBIL_Score"):
        self.columns = columns
        self.score_column = score_column

    def fit(self, X, y=None):
        self.index_ = self.columns.index(self.score_column)
        return self

    def transform(self, X):
        result = np.asarray(X, dtype=float).copy()
        result[:, self.index_] = np.clip(result[:, self.index_], 300, 900)
        return result

    def get_feature_names_out(self, input_features=None):
        return np.asarray(input_features, dtype=object)


def clean_data(df: pd.DataFrame, drop_duplicates=True) -> pd.DataFrame:
    """Remove duplicates and represent impossible negative numeric values as missing."""
    cleaned = (df.drop_duplicates() if drop_duplicates else df).copy()
    existing_cibil_missing = (
        pd.to_numeric(cleaned["F10_CIBIL_Missing_Flag"], errors="coerce")
        .fillna(0)
        .eq(1)
        if "F10_CIBIL_Missing_Flag" in cleaned
        else pd.Series(False, index=cleaned.index)
    )
    for column in NUMERIC:
        if column in cleaned:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")
            cleaned.loc[cleaned[column] < 0, column] = np.nan
    if "F09_CIBIL_Score" in cleaned:
        cleaned["F10_CIBIL_Missing_Flag"] = (
            cleaned["F09_CIBIL_Score"].isna() | existing_cibil_missing
        ).astype(int)
    return cleaned.reset_index(drop=True)


def clean_data_for_export(df: pd.DataFrame, drop_duplicates=True) -> pd.DataFrame:
    """Clean rows and impute missing values for a standalone analysis-ready CSV."""
    cleaned = clean_data(df, drop_duplicates=drop_duplicates)

    for column in cleaned.select_dtypes(include=[np.number]).columns:
        if cleaned[column].isna().any():
            median = cleaned[column].median()
            if pd.isna(median):
                raise ValueError(f"Cannot impute {column}: it contains no numeric values.")
            cleaned[column] = cleaned[column].fillna(median)

    categorical_columns = [
        column for column in cleaned.columns
        if pd.api.types.is_object_dtype(cleaned[column].dtype)
        or pd.api.types.is_string_dtype(cleaned[column].dtype)
        or isinstance(cleaned[column].dtype, pd.CategoricalDtype)
    ]
    for column in categorical_columns:
        missing = cleaned[column].isna()
        if not missing.any():
            continue
        if column == "Applicant_ID":
            cleaned.loc[missing, column] = [
                f"UNKNOWN_{row_number:06d}"
                for row_number in range(1, int(missing.sum()) + 1)
            ]
            continue
        modes = cleaned.loc[~missing, column].mode()
        if modes.empty:
            cleaned[column] = cleaned[column].astype("object").fillna("Unknown")
        else:
            cleaned[column] = cleaned[column].astype("object").fillna(modes.iloc[0])

    if cleaned.isna().any().any():
        missing_columns = cleaned.columns[cleaned.isna().any()].tolist()
        raise ValueError(f"Could not impute missing values in columns: {missing_columns}")
    return cleaned


def _ordinal_categories(training: pd.DataFrame):
    education_seen = [x for x in EDUCATION_ORDER if x in set(training["F06_Education_Level"].dropna())]
    education_extra = sorted(set(training["F06_Education_Level"].dropna()) - set(education_seen))
    city_seen = sorted(training["F08_City_Tier_Risk_Score"].dropna().unique().tolist())
    return [education_seen + education_extra, city_seen]


def make_preprocessor(training: pd.DataFrame) -> Pipeline:
    numeric = [c for c in NUMERIC if c in training]
    nominal = [c for c in CATEGORICAL_NOMINAL if c in training]
    ordinal = [c for c in ORDINAL if c in training]
    try:
        onehot = OneHotEncoder(handle_unknown="ignore", drop="first", sparse_output=False)
    except TypeError:  # scikit-learn < 1.2
        onehot = OneHotEncoder(handle_unknown="ignore", drop="first", sparse=False)
    transformers = [
        ("numeric", Pipeline([
            ("winsorize", Winsorizer()),
            ("impute", IterativeImputer(max_iter=10, initial_strategy="median",
                                        random_state=RANDOM_STATE, skip_complete=True)),
            ("clip_cibil", CibilClipper(numeric)),
        ]), numeric),
        ("nominal", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", onehot),
        ]), nominal),
        ("ordinal", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("encode", OrdinalEncoder(categories=_ordinal_categories(training),
                                      handle_unknown="use_encoded_value", unknown_value=-1)),
        ]), ordinal),
    ]
    return Pipeline([
        ("columns", ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=False)),
        ("scale", StandardScaler()),
    ])


def split_and_preprocess(df: pd.DataFrame, output_dir="outputs"):
    """Split before fitting preprocessing; returns transformed data and diagnostics."""
    data = clean_data(df)
    X = data[FEATURES + [c for c in ("Loan_Amount", "Loan_Tenure_Months", "Loan_Purpose") if c in data]].copy()
    y = data["Default_Risk"].astype(int)
    indices = np.arange(len(data))
    train_idx, test_idx = train_test_split(indices, test_size=.20, random_state=RANDOM_STATE,
                                           stratify=y)
    X_train, X_test = X.iloc[train_idx].copy(), X.iloc[test_idx].copy()
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    numeric = [c for c in NUMERIC if c in X_train]
    train_numeric = X_train[numeric].copy()
    test_numeric = X_test[numeric].copy()
    winsorizer = Winsorizer().fit(train_numeric)
    train_numeric = winsorizer.transform(train_numeric)
    test_numeric = winsorizer.transform(test_numeric)
    mice = IterativeImputer(max_iter=10, initial_strategy="median", random_state=RANDOM_STATE,
                            skip_complete=True)
    train_imputed = mice.fit_transform(train_numeric)
    test_imputed = mice.transform(test_numeric)
    cibil_index = numeric.index("F09_CIBIL_Score")
    train_imputed[:, cibil_index] = np.clip(train_imputed[:, cibil_index], 300, 900)
    test_imputed[:, cibil_index] = np.clip(test_imputed[:, cibil_index], 300, 900)
    observed = X_train["F09_CIBIL_Score"].dropna().to_numpy()
    observed = observed[np.isfinite(observed)]
    missing_test = X_test["F09_CIBIL_Score"].isna().to_numpy()
    imputed_missing = test_imputed[missing_test, cibil_index]
    if len(observed) and len(imputed_missing):
        statistic = ks_2samp(observed, imputed_missing)
        bias = pd.DataFrame([
            {"group": "Observed training CIBIL", "count": len(observed),
             "mean": np.mean(observed), "std": np.std(observed, ddof=1)},
            {"group": "Imputed missing test CIBIL", "count": len(imputed_missing),
             "mean": np.mean(imputed_missing), "std": np.std(imputed_missing, ddof=1)},
        ])
        bias["ks_statistic"] = statistic.statistic
        bias["ks_p_value"] = statistic.pvalue
        bias.to_csv(out / "cibil_mice_bias_check.csv", index=False)
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(observed, bins=30, alpha=.55, density=True, label="Observed training scores")
        ax.hist(imputed_missing, bins=30, alpha=.55, density=True, label="Imputed missing test scores")
        ax.set(title="CIBIL observed vs. MICE-imputed distribution",
               xlabel="CIBIL score", ylabel="Density")
        ax.legend()
        fig.tight_layout()
        fig.savefig(out / "cibil_mice_bias_check.png", dpi=180)
        plt.close(fig)
        print(f"CIBIL bias check: KS={statistic.statistic:.4f}, p={statistic.pvalue:.4g}")
    else:
        warnings.warn("CIBIL bias comparison skipped: observed or missing CIBIL group is empty.")

    preprocessor = make_preprocessor(X_train)
    X_train_transformed = preprocessor.fit_transform(X_train, y_train)
    X_test_transformed = preprocessor.transform(X_test)
    feature_names = preprocessor.named_steps["columns"].get_feature_names_out()
    return {
        "data": data, "X_train_raw": X_train, "X_test_raw": X_test, "y_train": y_train,
        "y_test": y_test, "X_train": X_train_transformed, "X_test": X_test_transformed,
        "feature_names": feature_names, "preprocessor": preprocessor,
        "train_idx": train_idx, "test_idx": test_idx,
    }
