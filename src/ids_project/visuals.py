from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import confusion_matrix


sns.set_theme(style="whitegrid", palette="crest")


def ensure_output_dirs(base_dir: Path) -> tuple[Path, Path]:
    metrics_dir = base_dir / "metrics"
    plots_dir = base_dir / "plots"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    return metrics_dir, plots_dir


def save_class_distribution_plot(class_distribution: dict[str, int], output_path: Path) -> None:
    labels = list(class_distribution.keys())
    values = list(class_distribution.values())

    fig, ax = plt.subplots(figsize=(7, 4))
    sns.barplot(x=labels, y=values, ax=ax)
    ax.set_title("Class Distribution")
    ax.set_xlabel("Class label")
    ax.set_ylabel("Samples")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_feature_importance_plot(feature_importance: pd.Series, output_path: Path, top_n: int = 10) -> None:
    top_features = feature_importance.sort_values(ascending=False).head(top_n).sort_values()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(top_features.index, top_features.values, color="#2a9d8f")
    ax.set_title(f"Top {len(top_features)} Feature Importances")
    ax.set_xlabel("Importance score")
    ax.set_ylabel("Feature")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_confusion_matrices(
    y_true: pd.Series,
    centralized_predictions,
    federated_predictions,
    output_path: Path,
) -> None:
    centralized_cm = confusion_matrix(y_true, centralized_predictions)
    federated_cm = confusion_matrix(y_true, federated_predictions)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, cm, title in zip(
        axes,
        [centralized_cm, federated_cm],
        ["Centralized IDS", "Federated IDS"],
        strict=True,
    ):
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            ax=axis,
        )
        axis.set_title(title)
        axis.set_xlabel("Predicted label")
        axis.set_ylabel("True label")

    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def save_model_comparison_plot(metrics_frame: pd.DataFrame, output_path: Path) -> None:
    chart_frame = metrics_frame.melt(
        id_vars="model",
        value_vars=["accuracy", "precision", "recall", "f1"],
        var_name="metric",
        value_name="score",
    )

    fig, ax = plt.subplots(figsize=(8, 5))
    sns.barplot(data=chart_frame, x="metric", y="score", hue="model", ax=ax)
    ax.set_title("Centralized vs Federated Model Comparison")
    ax.set_xlabel("Metric")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 1)
    ax.legend(title="Model")
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
