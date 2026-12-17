"""Train and apply a reusable loan-approval eligibility model."""
from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from data_loader import FEATURES, normalize_schema
from preprocessing import clean_data, make_preprocessor
from pricing_optimizer import PricingParameters, optimize_individual

DEFAULT_MODEL_PATH = Path("outputs") / "loan_eligibility_model.joblib"
MODEL_VERSION = 1


def _read_csv(path):
    source = Path(path).expanduser()
    if not source.is_file():
        raise FileNotFoundError(f"CSV file not found: {source}")
    return pd.read_csv(source)


def _feature_columns(data):
    columns = FEATURES + [
        column for column in ("Loan_Amount", "Loan_Tenure_Months", "Loan_Purpose")
        if column in data
    ]
    missing = [column for column in columns if column not in data]
    if missing:
        raise ValueError(f"Dataset is missing required model features: {missing}")
    return columns


def train_eligibility_model(csv_path, model_path=DEFAULT_MODEL_PATH):
    """Fit the approval classifier and preprocessing on every labeled CSV row."""
    data = normalize_schema(
        _read_csv(csv_path),
        require_targets=("Loan_Status",),
    )
    data = clean_data(data, drop_duplicates=False)
    feature_columns = _feature_columns(data)
    X = data[feature_columns]
    y = data["Loan_Status"].to_numpy(dtype=int)
    if np.unique(y).size != 2:
        raise ValueError("Training data must contain both approved and rejected applicants.")

    model = Pipeline([
        ("preprocess", make_preprocessor(X)),
        ("classifier", LogisticRegression(
            max_iter=2000,
            solver="lbfgs",
            random_state=42,
        )),
    ])
    model.fit(X, y)

    artifact = {
        "version": MODEL_VERSION,
        "target": "Loan_Status",
        "threshold": 0.5,
        "feature_columns": feature_columns,
        "training_rows": len(data),
        "approval_rate": float(y.mean()),
        "model": model,
    }
    if "Default_Risk" in data:
        default_target = pd.to_numeric(data["Default_Risk"], errors="coerce")
        labeled_defaults = default_target.notna()
        default_values = set(default_target[labeled_defaults].unique())
        if not default_values.issubset({0, 1}):
            raise ValueError(
                f"Default_Risk must be encoded as binary 0/1; found {default_values}."
            )
        if labeled_defaults.any() and default_target[labeled_defaults].nunique() == 2:
            default_model = Pipeline([
                ("preprocess", make_preprocessor(X.loc[labeled_defaults])),
                ("classifier", LogisticRegression(
                    max_iter=2000,
                    solver="lbfgs",
                    random_state=42,
                )),
            ])
            default_model.fit(
                X.loc[labeled_defaults],
                default_target[labeled_defaults].astype(int).to_numpy(),
            )
            artifact["default_model"] = default_model

    destination = Path(model_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, destination)
    return artifact


def predict_eligibility(csv_path, model_path=DEFAULT_MODEL_PATH,
                        output_path="outputs/eligibility_predictions.csv",
                        threshold=None):
    """Score an unlabeled applicant CSV and save probabilities and threshold decisions."""
    artifact_path = Path(model_path).expanduser()
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Trained model not found: {artifact_path}")
    artifact = joblib.load(artifact_path)
    results = predict_eligibility_dataframe(
        _read_csv(csv_path), artifact, threshold=threshold
    )

    destination = Path(output_path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)
    results.to_csv(destination, index=False)
    return results


def predict_eligibility_dataframe(data, artifact, threshold=None):
    """Score an applicant dataframe using a loaded eligibility model artifact."""
    if artifact.get("version") != MODEL_VERSION:
        raise ValueError(f"Unsupported eligibility model version: {artifact.get('version')}")

    decision_threshold = artifact["threshold"] if threshold is None else float(threshold)
    if not 0 <= decision_threshold <= 1:
        raise ValueError("threshold must be between 0 and 1.")

    data = normalize_schema(data, require_targets=())
    data = clean_data(data, drop_duplicates=False)
    feature_columns = artifact["feature_columns"]
    missing = [column for column in feature_columns if column not in data]
    if missing:
        raise ValueError(f"Applicant CSV is missing model features: {missing}")

    model_inputs = data[feature_columns]
    probabilities = artifact["model"].predict_proba(model_inputs)[:, 1]
    eligible = probabilities >= decision_threshold
    results = pd.DataFrame()
    if "Applicant_ID" in data:
        results["Applicant_ID"] = data["Applicant_ID"].to_numpy()
    else:
        results["row_number"] = np.arange(1, len(data) + 1)
    results["approval_probability"] = probabilities
    results["predicted_eligibility"] = np.where(
        eligible, "Eligible", "Not eligible"
    )
    rejection_reasons = _rejection_reasons(
        model_inputs, artifact["model"], feature_columns, eligible
    )
    results["rejection_reason"] = [
        reason if is_eligible else
        f"Approval probability {probability:.1%} is below the "
        f"{decision_threshold:.1%} cutoff. {reason}"
        for reason, is_eligible, probability in zip(
            rejection_reasons, eligible, probabilities
        )
    ]
    if "default_model" in artifact:
        default_probabilities = artifact["default_model"].predict_proba(model_inputs)[:, 1]
        results["default_probability"] = default_probabilities
        principals = data["Loan_Amount"].to_numpy(dtype=float)
        pricing_parameters = PricingParameters()
        prices = []
        for principal, default_probability in zip(principals, default_probabilities):
            if np.isfinite(principal) and principal > 0:
                prices.append(
                    optimize_individual(principal, default_probability, pricing_parameters)
                )
            else:
                prices.append({"approved": False, "rate": np.nan})
        results["recommended_interest_rate_pct"] = [
            price["rate"] * 100 if is_eligible and price["approved"] else np.nan
            for is_eligible, price in zip(eligible, prices)
        ]
        pricing_status = []
        for is_eligible, price, principal in zip(eligible, prices, principals):
            if is_eligible and price["approved"]:
                pricing_status.append("Rate available")
            elif not is_eligible:
                pricing_status.append("Not offered")
            elif not np.isfinite(principal) or principal <= 0:
                pricing_status.append("Unavailable: missing or invalid loan amount")
            else:
                pricing_status.append("No feasible rate under pricing limits")
        results["pricing_status"] = pricing_status
    else:
        results["default_probability"] = np.nan
        results["recommended_interest_rate_pct"] = np.nan
        results["pricing_status"] = "Unavailable: train with Default_Risk labels"
    results["threshold"] = decision_threshold
    return results


def _rejection_reasons(model_inputs, model, feature_columns, eligible):
    """Summarize the strongest negative linear-model contributions per applicant."""
    classifier = model.named_steps["classifier"]
    if not hasattr(classifier, "coef_"):
        return np.where(eligible, "No rejection reason (eligible).",
                        "Model does not expose feature-level explanations.")

    preprocessor = model.named_steps["preprocess"]
    transformed = np.asarray(preprocessor.transform(model_inputs), dtype=float)
    contributions = transformed * classifier.coef_[0]
    feature_names = preprocessor.named_steps["columns"].get_feature_names_out()
    reasons = []
    for row_index, is_eligible in enumerate(eligible):
        if is_eligible:
            reasons.append("No rejection reason (eligible).")
            continue
        negative_features = np.flatnonzero(contributions[row_index] < 0)
        strongest = negative_features[
            np.argsort(contributions[row_index, negative_features])[:3]
        ]
        details = []
        for feature_index in strongest:
            encoded_name = str(feature_names[feature_index])
            source_column = next(
                (
                    column for column in feature_columns
                    if encoded_name == column or encoded_name.startswith(column + "_")
                ),
                None,
            )
            if source_column is None:
                continue
            label = source_column.split("_", 1)[-1].replace("_", " ")
            value = model_inputs.iloc[row_index][source_column]
            if pd.isna(value):
                details.append(f"{label} (missing)")
            elif isinstance(value, (int, float, np.integer, np.floating)):
                details.append(f"{label} ({value:.3g})")
            else:
                details.append(f"{label} ({value})")
        reasons.append(
            "Model factors lowering score: " + "; ".join(details)
            if details else "No single input factor stood out in the model."
        )
    return reasons


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    train_parser = commands.add_parser("train", help="Train using all labeled CSV rows.")
    train_parser.add_argument("--csv", required=True, help="Labeled training CSV.")
    train_parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH),
                              help="Path to save the trained model.")

    predict_parser = commands.add_parser("predict", help="Score an applicant CSV.")
    predict_parser.add_argument("--csv", required=True, help="Applicant CSV to score.")
    predict_parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH),
                                help="Path to the trained model.")
    predict_parser.add_argument("--output", default="outputs/eligibility_predictions.csv",
                                help="Path for the predictions CSV.")
    predict_parser.add_argument("--threshold", type=float, default=None,
                                help="Approval-probability cutoff (default: 0.5).")
    return parser.parse_args()


def main():
    args = parse_args()
    if args.command == "train":
        artifact = train_eligibility_model(args.csv, args.model)
        print(f"Trained on all {artifact['training_rows']:,} labeled rows.")
        print(f"Historical approval rate: {artifact['approval_rate']:.1%}")
        print(f"Saved model: {Path(args.model).expanduser().resolve()}")
    else:
        results = predict_eligibility(
            args.csv, args.model, args.output, threshold=args.threshold
        )
        print(f"Scored {len(results):,} applicants.")
        print(f"Predicted eligible: {(results['predicted_eligibility'] == 'Eligible').sum():,}")
        print(f"Predictions saved: {Path(args.output).expanduser().resolve()}")


if __name__ == "__main__":
    main()
