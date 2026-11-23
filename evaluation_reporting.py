"""Held-out classification metrics, threshold selection, and diagnostic plots."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score, average_precision_score, brier_score_loss, confusion_matrix,
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score,
    roc_curve,
)


def choose_cost_optimal_threshold(y_true, probabilities, average_loan_amount,
                                  loss_given_default=.60, forgone_margin=.10):
    """Choose the threshold minimizing expected default loss plus rejected-good margin."""
    y = np.asarray(y_true, dtype=int)
    probs = np.asarray(probabilities, dtype=float)
    candidates = np.unique(np.r_[0.0, probs, 1.0])
    false_negative_cost = average_loan_amount * loss_given_default
    false_positive_cost = average_loan_amount * forgone_margin
    losses = []
    for threshold in candidates:
        pred_default = probs >= threshold
        fn = np.sum((y == 1) & ~pred_default)
        fp = np.sum((y == 0) & pred_default)
        losses.append(fn * false_negative_cost + fp * false_positive_cost)
    return float(candidates[int(np.argmin(losses))])


def evaluate_models(models, X_test, y_test, data_test, output_dir="outputs"):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    y = np.asarray(y_test, dtype=int)
    average_principal = float(np.mean(data_test["Loan_Amount"]))
    rows = []
    curves = {}
    for name, model in models.items():
        probabilities = np.clip(model.predict_proba(X_test)[:, 1], 0, 1)
        threshold = choose_cost_optimal_threshold(y, probabilities, average_principal)
        prediction = (probabilities >= threshold).astype(int)
        fpr, tpr, _ = roc_curve(y, probabilities)
        precision, recall, _ = precision_recall_curve(y, probabilities)
        auc = roc_auc_score(y, probabilities)
        ks = float(np.max(tpr - fpr))
        matrix = confusion_matrix(y, prediction, labels=[0, 1])
        rows.append({
            "model": name, "threshold": threshold,
            "accuracy": accuracy_score(y, prediction),
            "precision": precision_score(y, prediction, zero_division=0),
            "recall": recall_score(y, prediction, zero_division=0),
            "f1": f1_score(y, prediction, zero_division=0),
            "roc_auc": auc, "pr_auc": average_precision_score(y, probabilities),
            "ks_statistic": ks, "gini": 2 * auc - 1,
            "brier_score": brier_score_loss(y, probabilities),
            "tn": matrix[0, 0], "fp": matrix[0, 1],
            "fn": matrix[1, 0], "tp": matrix[1, 1],
        })
        pd.DataFrame(matrix, index=["actual_nondefault", "actual_default"],
                     columns=["predicted_nondefault", "predicted_default"]).to_csv(
                         out / f"confusion_matrix_{name.lower()}.csv")
        curves[name] = (fpr, tpr, precision, recall, probabilities)
    metrics = pd.DataFrame(rows)
    metrics.to_csv(out / "evaluation_metrics.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for name, (fpr, tpr, precision, recall, _) in curves.items():
        axes[0].plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y, curves[name][4]):.3f})")
        axes[1].plot(recall, precision, label=name)
    axes[0].plot([0, 1], [0, 1], color="black", linestyle="--", linewidth=1)
    axes[0].set(title="ROC Curves", xlabel="False positive rate", ylabel="True positive rate")
    axes[1].set(title="Precision-Recall Curves", xlabel="Recall", ylabel="Precision")
    for ax in axes:
        ax.grid(alpha=.2)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "roc_pr_curves.png", dpi=180)
    plt.close(fig)
    best_name = metrics.sort_values("roc_auc", ascending=False).iloc[0]["model"]
    best_probabilities = curves[best_name][4]
    pd.DataFrame({
        "actual_default": y,
        "predicted_default_probability": best_probabilities,
        "loan_amount": data_test["Loan_Amount"].to_numpy(),
    }).to_csv(out / "test_default_probabilities.csv", index=False)
    return metrics, curves, best_name, best_probabilities
