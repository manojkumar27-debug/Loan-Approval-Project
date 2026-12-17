"""Run the full loan approval, default-risk, and pricing workflow."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from data_loader import load_data
from dimensionality_reduction import fit_pca
from evaluation_reporting import evaluate_models
from models import train_models
from preprocessing import clean_data_for_export, split_and_preprocess
from pricing_optimizer import run_pricing
from statistical_tests import approved_rejected_z_tests


def run(csv_path=None, output_dir="outputs", synthetic_samples=10000):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    data = load_data(csv_path, n_samples=synthetic_samples)
    print(f"Loaded {len(data):,} records with {len(data.columns):,} columns.")
    cleaned_data = clean_data_for_export(data)
    cleaned_path = output / "cleaned_data.csv"
    cleaned_data.to_csv(cleaned_path, index=False)
    print(f"Cleaned data saved: {cleaned_path.resolve()}")

    print("\nOBJECTIVE 1 — Data validation and leak-free preprocessing")
    print(f"Loan approval rate: {data['Loan_Status'].mean():.1%}")
    print(f"Observed default rate: {data['Default_Risk'].mean():.1%}")
    print(f"CIBIL missing rate: {data['F09_CIBIL_Score'].isna().mean():.1%}")
    z_results = approved_rejected_z_tests(data, output / "z_test_results.csv")
    print(f"Approved/rejected Z-tests: {len(z_results)} features; "
          f"{int(z_results['significant_bonferroni'].sum())} Bonferroni-significant.")
    processed = split_and_preprocess(data, output)
    print(f"Leak-free split: train={len(processed['y_train']):,}, "
          f"test={len(processed['y_test']):,}; "
          f"{processed['X_train'].shape[1]:,} encoded features.")

    print("\nOBJECTIVE 2 — PCA, cross-validated models, and explainability")
    pca, X_train_pca, X_test_pca = fit_pca(
        processed["X_train"], processed["X_test"], output
    )
    print(f"PCA retained {pca.n_components_} components of "
          f"{processed['X_train'].shape[1]} ({pca.explained_variance_ratio_.sum():.2%} variance).")
    models, cv_summary = train_models(
        X_train_pca, processed["y_train"].to_numpy(), X_test_pca,
        [f"PC{i + 1}" for i in range(X_train_pca.shape[1])],
        output_dir=output,
        X_train_interpretable=processed["X_train"],
        X_test_interpretable=processed["X_test"],
        interpretable_feature_names=processed["feature_names"],
    )
    print(cv_summary.to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\nOBJECTIVE 3 — Held-out evaluation and risk-adjusted pricing")
    test_data = processed["data"].iloc[processed["test_idx"]].reset_index(drop=True)
    metrics, _, best_model, best_probabilities = evaluate_models(
        models, X_test_pca, processed["y_test"].to_numpy(), test_data, output
    )
    print(metrics.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"Using {best_model} held-out probabilities for pricing.")
    pricing, portfolio, schedule = run_pricing(
        best_probabilities, test_data.reset_index(drop=True), output
    )
    print(f"Individual pricing decisions: "
          f"{int((pricing['decision'] == 'Approved').sum()):,} approved, "
          f"{int((pricing['decision'] == 'Rejected').sum()):,} rejected.")
    print(f"Portfolio optimization: {portfolio['message']}; "
          f"batch={len(portfolio.get('rates', []))}.")
    print("\nRisk pricing schedule:")
    print(schedule.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(f"\nAll tables and figures saved under: {output.resolve()}")
    return {"data": data, "models": models, "metrics": metrics,
            "pricing": pricing, "portfolio": portfolio, "schedule": schedule}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", dest="csv_path", default=None,
                        help="CSV file; otherwise discover the sample or synthesize data.")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--synthetic-samples", type=int, default=10000)
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(args.csv_path, args.output_dir, args.synthetic_samples)
