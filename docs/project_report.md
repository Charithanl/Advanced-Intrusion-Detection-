# Project Report Draft

## Title

Advanced Intrusion Detection System Leveraging Spark and Federated Analytics

## Abstract

This project presents a lightweight intrusion detection system that compares centralized machine learning with a federated analytics approach for detecting malicious network activity. The prototype prioritizes practical implementation using pandas and scikit-learn while keeping Apache Spark as a scalable preprocessing module for future large-scale deployment. The system evaluates both approaches using classification metrics and visual analytics, including confusion matrices, class distribution, feature importance, and metric comparison charts.

## 1. Introduction

Intrusion Detection Systems are essential for identifying malicious behavior in modern networks. Traditional centralized analytics often require raw traffic data to be moved to a single location, which may introduce privacy, latency, and bandwidth concerns. This project explores a federated analytics approach where local nodes train independently and only share learned parameters.

## 2. Problem Statement

The main challenge is to design an IDS that remains accurate while reducing direct raw-data sharing across distributed environments. The project addresses this by comparing:

- a centralized Random Forest baseline
- a simulated federated learning workflow using multiple local clients

## 3. Objectives

- build a binary intrusion detection pipeline
- compare centralized and federated performance
- generate visuals that support interpretation of results
- position Spark as a future-ready scaling layer for distributed preprocessing

## 4. Dataset

Primary dataset:

- UNSW-NB15 from Kaggle, stored locally in parquet format

Fallback dataset:

- synthetic binary IDS-style tabular data generated with scikit-learn

The UNSW-NB15 label column is used for binary classification. For the MVP, numeric features are prioritized to avoid unnecessary preprocessing complexity.

## 5. Methodology

### 5.1 Data Preparation

- load the train and test splits from UNSW-NB15 when available
- otherwise generate a synthetic dataset
- keep numeric features for the current prototype

### 5.2 Centralized IDS

- model: Random Forest classifier
- purpose: provide a strong and interpretable baseline

### 5.3 Federated Analytics Simulation

- split the training data across multiple logical clients
- train local logistic models using SGD
- aggregate local parameters across rounds
- evaluate the aggregated global model on the shared test set

### 5.4 Spark Positioning

Current prototype uses pandas for MVP development; Spark is included as the scalable preprocessing path for large distributed traffic logs.

## 6. Evaluation Metrics

- accuracy
- precision
- recall
- F1-score

Visual outputs:

- class distribution chart
- feature importance chart
- confusion matrices
- centralized vs federated comparison chart

## 7. Results

Fill this section using the latest `artifacts/metrics/summary.json` values after running the project.

Suggested comparison table:

| Model | Accuracy | Precision | Recall | F1-score |
|---|---:|---:|---:|---:|
| Centralized | | | | |
| Federated | | | | |

## 8. Discussion

- The centralized baseline is expected to outperform the simplified federated simulation in this MVP.
- The federated result still demonstrates the privacy-preserving workflow and distributed-learning concept.
- Spark is intentionally kept optional to reduce setup overhead during prototype development.

## 9. Conclusion

This project demonstrates that an intrusion detection system can be built with both centralized and federated analytics perspectives while maintaining a practical implementation scope. The prototype is immediately runnable, visually explainable, and extendable toward larger distributed environments using Spark-based preprocessing.

## 10. Future Work

- include categorical encoding for a fuller UNSW-NB15 pipeline
- use real federated learning frameworks such as Flower
- add more IDS models and hyperparameter tuning
- integrate Spark DataFrames for large-scale preprocessing
- deploy a web-based or API-based inference service
