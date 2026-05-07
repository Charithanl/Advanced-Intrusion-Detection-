from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score

from .data import PreparedDataset, prepare_default_dataset
from .federated import (
    FederatedResult,
    train_federated_ids_detailed_with_split,
)
from .spark_pipeline import describe_spark_path
from .visuals import (
    ensure_output_dirs,
    save_class_distribution_plot,
    save_confusion_matrices,
    save_feature_importance_plot,
    save_model_comparison_plot,
)


ARTIFACTS_DIR = Path(__file__).resolve().parents[2] / "artifacts"


@dataclass
class CentralizedResult:
    accuracy: float
    precision: float
    recall: float
    f1: float


@dataclass
class ExperimentSummary:
    dataset_name: str
    dataset_source: str
    sample_count: int
    feature_count: int
    train_size: int
    test_size: int
    centralized: dict[str, float]
    federated: dict[str, float]
    class_distribution: dict[str, int]
    feature_importance: dict[str, float]
    notes: list[str]
    spark_note: str
    output_paths: dict[str, str]


def _evaluate_predictions(y_true: pd.Series, predictions) -> CentralizedResult:
    return CentralizedResult(
        accuracy=accuracy_score(y_true, predictions),
        precision=precision_score(y_true, predictions, zero_division=0),
        recall=recall_score(y_true, predictions, zero_division=0),
        f1=f1_score(y_true, predictions, zero_division=0),
    )


def _format_result_block(title: str, result: dict[str, float]) -> str:
    lines = [title]
    for key, value in result.items():
        if isinstance(value, float):
            lines.append(f"  {key}: {value:.4f}")
        else:
            lines.append(f"  {key}: {value}")
    return "\n".join(lines)


def train_centralized_ids_with_split(
    train_features: pd.DataFrame,
    train_labels: pd.Series,
    test_features: pd.DataFrame,
    test_labels: pd.Series,
    random_state: int = 42,
) -> tuple[CentralizedResult, RandomForestClassifier, pd.Series]:
    model = RandomForestClassifier(
        n_estimators=150,
        max_depth=10,
        class_weight="balanced",
        random_state=random_state,
        n_jobs=1,
    )
    model.fit(train_features, train_labels)
    predictions = pd.Series(model.predict(test_features), index=test_labels.index)
    result = _evaluate_predictions(test_labels, predictions)
    return result, model, predictions


def run_experiment(
    dataset: PreparedDataset | None = None,
    output_dir: Path | None = None,
    random_state: int = 42,
) -> ExperimentSummary:
    prepared_dataset = dataset or prepare_default_dataset(random_state=random_state)
    target_dir = output_dir or ARTIFACTS_DIR
    metrics_dir, plots_dir = ensure_output_dirs(target_dir)

    centralized_result, centralized_model, centralized_predictions = train_centralized_ids_with_split(
        prepared_dataset.train_features,
        prepared_dataset.train_labels,
        prepared_dataset.test_features,
        prepared_dataset.test_labels,
        random_state=random_state,
    )
    federated_result, federated_predictions = train_federated_ids_detailed_with_split(
        prepared_dataset.train_features,
        prepared_dataset.train_labels,
        prepared_dataset.test_features,
        prepared_dataset.test_labels,
        random_state=random_state,
    )

    class_distribution = {
        str(label): int(count)
        for label, count in prepared_dataset.full_labels.value_counts().sort_index().items()
    }
    feature_importance_series = (
        pd.Series(
            centralized_model.feature_importances_,
            index=prepared_dataset.train_features.columns,
        )
        .sort_values(ascending=False)
    )

    metrics_frame = pd.DataFrame(
        [
            {"model": "Centralized", **asdict(centralized_result)},
            {"model": "Federated", **asdict(federated_result)},
        ]
    )

    metrics_csv_path = metrics_dir / "model_comparison.csv"
    metrics_json_path = metrics_dir / "summary.json"
    class_distribution_plot_path = plots_dir / "class_distribution.png"
    feature_importance_plot_path = plots_dir / "feature_importance.png"
    confusion_matrix_plot_path = plots_dir / "confusion_matrices.png"
    comparison_plot_path = plots_dir / "model_comparison.png"

    metrics_frame.to_csv(metrics_csv_path, index=False)
    save_class_distribution_plot(class_distribution, class_distribution_plot_path)
    save_feature_importance_plot(feature_importance_series, feature_importance_plot_path)
    save_confusion_matrices(
        prepared_dataset.test_labels,
        centralized_predictions,
        federated_predictions,
        confusion_matrix_plot_path,
    )
    save_model_comparison_plot(metrics_frame, comparison_plot_path)

    output_paths = {
        "metrics_csv": str(metrics_csv_path),
        "summary_json": str(metrics_json_path),
        "class_distribution_plot": str(class_distribution_plot_path),
        "feature_importance_plot": str(feature_importance_plot_path),
        "confusion_matrix_plot": str(confusion_matrix_plot_path),
        "comparison_plot": str(comparison_plot_path),
    }

    summary = ExperimentSummary(
        dataset_name=prepared_dataset.name,
        dataset_source=prepared_dataset.source,
        sample_count=len(prepared_dataset.full_labels),
        feature_count=prepared_dataset.train_features.shape[1],
        train_size=len(prepared_dataset.train_features),
        test_size=len(prepared_dataset.test_features),
        centralized=asdict(centralized_result),
        federated=asdict(federated_result),
        class_distribution=class_distribution,
        feature_importance={feature: float(score) for feature, score in feature_importance_series.items()},
        notes=prepared_dataset.notes,
        spark_note=describe_spark_path(),
        output_paths=output_paths,
    )

    metrics_json_path.write_text(json.dumps(asdict(summary), indent=2), encoding="utf-8")
    return summary


def run_demo() -> None:
    summary = run_experiment()

    print("Advanced Intrusion Detection System Demo")
    print("=" * 42)
    print(f"Dataset: {summary.dataset_name}")
    print(f"Source: {summary.dataset_source}")
    print(f"Samples: {summary.sample_count}")
    print(f"Features: {summary.feature_count}")
    print(f"Train split: {summary.train_size}")
    print(f"Test split: {summary.test_size}")
    print()
    print(_format_result_block("Centralized baseline", summary.centralized))
    print()
    print(_format_result_block("Federated simulation", summary.federated))
    print()
    print("Artifacts")
    for label, path in summary.output_paths.items():
        print(f"  {label}: {path}")
    print()
    print("Notes")
    for note in summary.notes:
        print(f"  - {note}")
    print("Spark note")
    print(f"  {summary.spark_note}")
