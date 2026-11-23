"""PCA fitting and explained-variance visualizations."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from sklearn.decomposition import PCA


def fit_pca(X_train, X_test, output_dir="outputs"):
    """Fit the >=95% variance PCA using training data only."""
    pca = PCA(n_components=.95, svd_solver="full", random_state=42)
    train_pca = pca.fit_transform(X_train)
    test_pca = pca.transform(X_test)
    ratio = pca.explained_variance_ratio_
    cumulative = np.cumsum(ratio)
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    components = np.arange(1, len(ratio) + 1)
    axes[0].plot(components, ratio, marker="o", linewidth=1)
    axes[0].set(title="PCA Scree Plot", xlabel="Principal component", ylabel="Explained variance ratio")
    axes[1].plot(components, cumulative, marker=".", linewidth=1)
    axes[1].axhline(.95, color="red", linestyle="--", label="95% variance")
    axes[1].axvline(len(ratio), color="gray", linestyle=":")
    axes[1].set(title="Cumulative Explained Variance", xlabel="Principal component",
                ylabel="Cumulative variance", ylim=(0, 1.02))
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "pca_variance_plot.png", dpi=180)
    plt.close(fig)
    return pca, train_pca, test_pca
