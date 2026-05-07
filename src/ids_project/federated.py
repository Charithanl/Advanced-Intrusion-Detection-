from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import SGDClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


@dataclass
class FederatedResult:
    accuracy: float
    precision: float
    recall: float
    f1: float
    rounds: int
    clients: int


def _evaluate_predictions(y_true: pd.Series, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def _train_federated_with_split(
    train_features: pd.DataFrame,
    train_labels: pd.Series,
    test_features: pd.DataFrame,
    test_labels: pd.Series,
    clients: int = 4,
    rounds: int = 5,
    random_state: int = 42,
) -> tuple[FederatedResult, np.ndarray]:
    scaler = StandardScaler()
    x_train_scaled = scaler.fit_transform(train_features)
    x_test_scaled = scaler.transform(test_features)

    client_feature_splits = np.array_split(x_train_scaled, clients)
    client_label_splits = np.array_split(train_labels.to_numpy(), clients)

    global_coef = None
    global_intercept = None

    for _ in range(rounds):
        local_coefs = []
        local_intercepts = []

        for client_x, client_y in zip(client_feature_splits, client_label_splits, strict=True):
            model = SGDClassifier(
                loss="log_loss",
                max_iter=1,
                learning_rate="constant",
                eta0=0.01,
                tol=None,
                random_state=random_state,
            )

            if global_coef is None:
                model.partial_fit(client_x, client_y, classes=np.array([0, 1]))
            else:
                model.classes_ = np.array([0, 1])
                model.coef_ = global_coef.copy()
                model.intercept_ = global_intercept.copy()
                model.t_ = 1.0
                model.partial_fit(client_x, client_y)

            local_coefs.append(model.coef_)
            local_intercepts.append(model.intercept_)

        global_coef = np.mean(local_coefs, axis=0)
        global_intercept = np.mean(local_intercepts, axis=0)

    logits = np.dot(x_test_scaled, global_coef.T).ravel() + global_intercept[0]
    predictions = (logits >= 0).astype(int)
    metrics = _evaluate_predictions(test_labels, predictions)

    return (
        FederatedResult(
            accuracy=metrics["accuracy"],
            precision=metrics["precision"],
            recall=metrics["recall"],
            f1=metrics["f1"],
            rounds=rounds,
            clients=clients,
        ),
        predictions,
    )


def train_federated_ids(
    features: pd.DataFrame,
    labels: pd.Series,
    clients: int = 4,
    rounds: int = 5,
    random_state: int = 42,
) -> FederatedResult:
    """
    Simulate federated training by splitting the training set into client shards,
    training a local linear model per client, and averaging parameters per round.
    """

    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        stratify=labels,
        random_state=random_state,
    )
    result, _ = _train_federated_with_split(
        x_train,
        y_train,
        x_test,
        y_test,
        clients=clients,
        rounds=rounds,
        random_state=random_state,
    )
    return result


def train_federated_ids_with_split(
    train_features: pd.DataFrame,
    train_labels: pd.Series,
    test_features: pd.DataFrame,
    test_labels: pd.Series,
    clients: int = 4,
    rounds: int = 5,
    random_state: int = 42,
) -> FederatedResult:
    """
    Federated simulation using an explicit train/test split, useful for real benchmark datasets.
    """

    result, _ = _train_federated_with_split(
        train_features,
        train_labels,
        test_features,
        test_labels,
        clients=clients,
        rounds=rounds,
        random_state=random_state,
    )
    return result


def train_federated_ids_detailed_with_split(
    train_features: pd.DataFrame,
    train_labels: pd.Series,
    test_features: pd.DataFrame,
    test_labels: pd.Series,
    clients: int = 4,
    rounds: int = 5,
    random_state: int = 42,
) -> tuple[FederatedResult, np.ndarray]:
    return _train_federated_with_split(
        train_features,
        train_labels,
        test_features,
        test_labels,
        clients=clients,
        rounds=rounds,
        random_state=random_state,
    )
