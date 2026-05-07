from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


NETWORK_FEATURES = [
    "flow_duration",
    "packet_rate",
    "src_bytes",
    "dst_bytes",
    "syn_flag_count",
    "ack_flag_count",
    "failed_logins",
    "connection_rate",
    "service_entropy",
    "payload_size_mean",
    "payload_size_std",
    "session_gap",
]


@dataclass
class DatasetBundle:
    features: pd.DataFrame
    labels: pd.Series


@dataclass
class PreparedDataset:
    name: str
    source: str
    train_features: pd.DataFrame
    train_labels: pd.Series
    test_features: pd.DataFrame
    test_labels: pd.Series
    full_labels: pd.Series
    notes: list[str]


PROJECT_ROOT = Path(__file__).resolve().parents[2]
UNSW_DATA_DIR = PROJECT_ROOT / "data" / "raw" / "archive (1)"
UNSW_TRAIN_FILE = UNSW_DATA_DIR / "UNSW_NB15_training-set.parquet"
UNSW_TEST_FILE = UNSW_DATA_DIR / "UNSW_NB15_testing-set.parquet"


def generate_synthetic_ids_data(
    samples: int = 5000,
    random_state: int = 42,
) -> DatasetBundle:
    """Create a realistic-looking binary IDS dataset."""

    x, y = make_classification(
        n_samples=samples,
        n_features=len(NETWORK_FEATURES),
        n_informative=8,
        n_redundant=2,
        n_repeated=0,
        n_classes=2,
        weights=[0.7, 0.3],
        class_sep=1.3,
        flip_y=0.01,
        random_state=random_state,
    )

    features = pd.DataFrame(x, columns=NETWORK_FEATURES)

    # Re-scale a few columns to resemble network telemetry ranges.
    features["flow_duration"] = (features["flow_duration"].abs() * 1000).round(2)
    features["packet_rate"] = (features["packet_rate"].abs() * 100).round(2)
    features["src_bytes"] = (features["src_bytes"].abs() * 1500).round(0)
    features["dst_bytes"] = (features["dst_bytes"].abs() * 1300).round(0)
    features["syn_flag_count"] = (features["syn_flag_count"].abs() * 10).round(0)
    features["ack_flag_count"] = (features["ack_flag_count"].abs() * 10).round(0)
    features["failed_logins"] = (features["failed_logins"].abs() * 3).round(0)

    labels = pd.Series(y, name="intrusion")
    return DatasetBundle(features=features, labels=labels)


def unsw_nb15_available() -> bool:
    return UNSW_TRAIN_FILE.exists() and UNSW_TEST_FILE.exists()


def load_unsw_nb15_dataset() -> tuple[DatasetBundle, DatasetBundle]:
    """
    Load the UNSW-NB15 parquet files that were downloaded into the data folder.
    The dataset provides both `label` and `attack_cat`; we use `label` for binary IDS.
    """

    train_df = pd.read_parquet(UNSW_TRAIN_FILE)
    test_df = pd.read_parquet(UNSW_TEST_FILE)

    target_column = "label"
    drop_columns = [column for column in ["label", "attack_cat"] if column in train_df.columns]

    x_train = train_df.drop(columns=drop_columns)
    y_train = train_df[target_column].astype(int)
    x_test = test_df.drop(columns=drop_columns)
    y_test = test_df[target_column].astype(int)

    # Keep only numeric features for the current MVP to avoid categorical encoding complexity.
    x_train = x_train.select_dtypes(include=["number"]).copy()
    x_test = x_test[x_train.columns].copy()

    return (
        DatasetBundle(features=x_train, labels=y_train),
        DatasetBundle(features=x_test, labels=y_test),
    )


def prepare_default_dataset(random_state: int = 42) -> PreparedDataset:
    """
    Prefer the downloaded UNSW-NB15 dataset when parquet support is available.
    Fall back to a synthetic dataset so the project remains runnable.
    """

    notes = [
        "Current prototype uses pandas for MVP development; Spark is included as the scalable preprocessing path for large distributed traffic logs."
    ]

    if unsw_nb15_available():
        try:
            train_bundle, test_bundle = load_unsw_nb15_dataset()
            return PreparedDataset(
                name="UNSW-NB15",
                source="Local Kaggle parquet files",
                train_features=train_bundle.features,
                train_labels=train_bundle.labels,
                test_features=test_bundle.features,
                test_labels=test_bundle.labels,
                full_labels=pd.concat(
                    [train_bundle.labels, test_bundle.labels],
                    ignore_index=True,
                ),
                notes=notes,
            )
        except ImportError:
            notes.append(
                "UNSW-NB15 files were found, but parquet support is missing. Install pyarrow to use the real dataset."
            )

    synthetic = generate_synthetic_ids_data(random_state=random_state)
    x_train, x_test, y_train, y_test = train_test_split(
        synthetic.features,
        synthetic.labels,
        test_size=0.2,
        stratify=synthetic.labels,
        random_state=random_state,
    )
    notes.append(
        "Synthetic fallback data is being used for this run. This keeps the pipeline runnable before optional dataset dependencies are installed."
    )
    return PreparedDataset(
        name="Synthetic IDS dataset",
        source="Generated with sklearn.make_classification",
        train_features=x_train,
        train_labels=y_train,
        test_features=x_test,
        test_labels=y_test,
        full_labels=synthetic.labels.reset_index(drop=True),
        notes=notes,
    )


def prepare_uploaded_dataframe(
    dataframe: pd.DataFrame,
    label_column: str,
    dataset_name: str = "Uploaded CSV dataset",
    random_state: int = 42,
) -> PreparedDataset:
    """Build a train/test split from an uploaded CSV file for dashboard demos."""

    drop_columns = [column for column in [label_column, "attack_cat"] if column in dataframe.columns]
    features = dataframe.drop(columns=drop_columns).select_dtypes(include=["number"]).copy()
    labels = dataframe[label_column].astype(int)

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=random_state,
    )

    return PreparedDataset(
        name=dataset_name,
        source="Uploaded CSV file",
        train_features=x_train,
        train_labels=y_train,
        test_features=x_test,
        test_labels=y_test,
        full_labels=labels.reset_index(drop=True),
        notes=[
            "Uploaded datasets are limited to numeric features in this MVP to keep preprocessing simple and presentation-ready."
        ],
    )
