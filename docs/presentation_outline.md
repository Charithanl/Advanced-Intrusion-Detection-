# Presentation Outline

## Slide 1: Title

Advanced Intrusion Detection System Leveraging Spark and Federated Analytics

## Slide 2: Motivation

- modern networks produce large, distributed traffic logs
- centralized IDS can create privacy and bandwidth concerns
- federated analytics reduces raw-data movement

## Slide 3: Problem Statement

- how can we detect intrusions effectively in distributed environments
- how can we keep the prototype practical without making Spark mandatory from day one

## Slide 4: Proposed System

- centralized IDS baseline using Random Forest
- federated analytics simulation with multiple local clients
- optional Spark path for scalable preprocessing

## Slide 5: Dataset

- primary: UNSW-NB15
- fallback: synthetic IDS-style dataset
- binary target: intrusion label

## Slide 6: Workflow

1. load and prepare data
2. train centralized model
3. train federated model
4. evaluate both approaches
5. visualize results

## Slide 7: Evaluation Metrics

- accuracy
- precision
- recall
- F1-score

## Slide 8: Visual Results

Show:

- confusion matrices
- class distribution
- feature importance
- model comparison chart

## Slide 9: Spark Positioning

Current prototype uses pandas for MVP development; Spark is included as the scalable preprocessing path for large distributed traffic logs.

## Slide 10: Key Findings

- centralized model gives a strong baseline
- federated analytics demonstrates the distributed learning concept
- the system is lightweight, explainable, and extendable

## Slide 11: Demo

- run `python run_demo.py`
- show generated plots in `artifacts/plots/`
- open `streamlit run dashboard.py`

## Slide 12: Future Work

- fuller UNSW-NB15 preprocessing
- real federated framework integration
- live network or log ingestion
- Spark-enabled distributed preprocessing
