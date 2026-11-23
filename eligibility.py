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

    probabilities = artifact["model"].predict_proba(data[feature_columns])[:, 1]
    results = pd.DataFrame()
    if "Applicant_ID" in data:
        results["Applicant_ID"] = data["Applicant_ID"].to_numpy()
    else:
        results["row_number"] = np.arange(1, len(data) + 1)
    results["approval_probability"] = probabilities
    results["predicted_eligibility"] = np.where(
        probabilities >= decision_threshold, "Eligible", "Not eligible"
    )
    results["threshold"] = decision_threshold
    return results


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
