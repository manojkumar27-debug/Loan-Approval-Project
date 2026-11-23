"""Cross-validated default models, probability calibration, and SHAP summaries."""
from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_validate
from xgboost import XGBClassifier


def build_models(y_train):
    positives = int(np.sum(y_train))
    negatives = len(y_train) - positives
    ratio = negatives / max(positives, 1)
    return {
        "LogisticRegression": LogisticRegression(
            class_weight="balanced", max_iter=2000, solver="lbfgs", random_state=42
        ),
        "XGBoost": XGBClassifier(
            learning_rate=.05, max_depth=6, reg_lambda=1.0, n_estimators=300,
            scale_pos_weight=ratio, eval_metric="logloss", random_state=42,
            n_jobs=-1, verbosity=0,
        ),
        "LightGBM": LGBMClassifier(
            learning_rate=.05, max_depth=6, reg_lambda=1.0, n_estimators=300,
            class_weight="balanced", random_state=42, n_jobs=-1, verbosity=-1,
        ),
    }


def _calibrator(model, cv):
    try:
        return CalibratedClassifierCV(estimator=model, method="sigmoid", cv=cv)
    except TypeError:  # scikit-learn < 1.2
        return CalibratedClassifierCV(base_estimator=model, method="sigmoid", cv=cv)


def train_models(X_train, y_train, X_test, feature_names, output_dir="outputs",
                 X_train_interpretable=None, X_test_interpretable=None,
                 interpretable_feature_names=None):
    """Run stratified five-fold CV, fit sigmoid-calibrated estimators, and explain features."""
    split = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = build_models(y_train)
    summaries = []
    calibrated = {}
    for name, model in models.items():
        scores = cross_validate(
            model, X_train, y_train, cv=split,
            scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"},
            n_jobs=1, return_train_score=False,
        )
        calibrated_model = _calibrator(model, split)
        calibrated_model.fit(X_train, y_train)
        calibrated[name] = calibrated_model
        summaries.append({
            "model": name,
            "cv_roc_auc_mean": scores["test_roc_auc"].mean(),
            "cv_roc_auc_std": scores["test_roc_auc"].std(ddof=1),
            "cv_pr_auc_mean": scores["test_pr_auc"].mean(),
            "cv_pr_auc_std": scores["test_pr_auc"].std(ddof=1),
        })

    # SHAP is computed on the encoded-but-not-PCA representation.
    X_shap_train = X_train if X_train_interpretable is None else X_train_interpretable
    X_shap_test = X_test if X_test_interpretable is None else X_test_interpretable
    shap_names = feature_names if interpretable_feature_names is None else interpretable_feature_names
    explain_model = build_models(y_train)["LightGBM"]
    explain_model.fit(X_shap_train, y_train)
    sample = np.asarray(X_shap_test)[:min(1000, len(X_shap_test))]
    try:
        explainer = shap.TreeExplainer(explain_model)
        values = explainer.shap_values(sample)
        if isinstance(values, list):
            values = values[-1]
        if np.asarray(values).ndim == 3:
            values = np.asarray(values)[:, :, -1]
        plt.figure(figsize=(10, 8))
        shap.summary_plot(values, sample, feature_names=shap_names,
                          max_display=20, show=False)
        plt.tight_layout()
        plt.savefig(Path(output_dir) / "shap_feature_importance.png",
                    dpi=180, bbox_inches="tight")
        plt.close()
    except Exception as exc:
        raise RuntimeError(f"Unable to generate required SHAP feature summary: {exc}") from exc

    summary = pd.DataFrame(summaries)
    summary.to_csv(Path(output_dir) / "cross_validation_metrics.csv", index=False)
    return calibrated, summary
