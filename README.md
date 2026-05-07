# Advanced Intrusion Detection System Leveraging Spark and Federated Analytics

This project is a lightweight, presentation-ready intrusion detection system (IDS) that keeps the topic ambitious while staying practical to build on a normal laptop.

## What this project demonstrates

- A centralized IDS baseline trained on tabular network-style data
- A simulated federated analytics pipeline where multiple clients train locally and only share learned parameters
- Optional Spark positioning for future scalable preprocessing
- Evaluation visuals that make the results easy to explain in a demo or viva
- A small Streamlit dashboard for interactive presentation

## Why this version is a good fit

Spark can add setup overhead early in the project. This implementation keeps Spark optional, so the core IDS can be built and demonstrated immediately using `pandas` and `scikit-learn`.

Recommended wording for your report:

`Current prototype uses pandas for MVP development; Spark is included as the scalable preprocessing path for large distributed traffic logs.`

## Project structure

```text
.
|-- artifacts
|-- dashboard.py
|-- data
|-- docs
|-- README.md
|-- requirements.txt
|-- run_demo.py
`-- src
    `-- ids_project
        |-- data.py
        |-- federated.py
        |-- spark_pipeline.py
        |-- train.py
        `-- visuals.py
```

## Quick start

1. Install dependencies:

```powershell
pip install -r requirements.txt
```

2. Run the terminal demo:

```powershell
python run_demo.py
```

3. Start the dashboard:

```powershell
streamlit run dashboard.py
```

## Using the real UNSW-NB15 dataset

If you downloaded the Kaggle parquet files into `data/raw/archive (1)/`, the demo will automatically use them.

Expected files:

```text
data/raw/archive (1)/
|-- UNSW_NB15_training-set.parquet
`-- UNSW_NB15_testing-set.parquet
```

If the files or parquet dependency are missing, the project falls back to a synthetic dataset so the pipeline stays runnable.

## Output

The demo will:

- use UNSW-NB15 when available, otherwise synthetic fallback data
- train a centralized baseline model
- train a simulated federated model across multiple clients
- save metrics to `artifacts/metrics/`
- save plots to `artifacts/plots/`
- print the artifact locations in the terminal

Generated visuals:

- confusion matrices
- class distribution chart
- feature importance chart
- centralized vs federated comparison chart

## Dashboard

The Streamlit dashboard supports two flows:

- use the project dataset already stored in `data/raw/`
- upload a CSV file and choose the binary label column

This makes the project easier to demonstrate even if you want to test a smaller custom dataset during presentation.

## Report and presentation

Starter files are included in `docs/`:

- `docs/project_report.md`
- `docs/presentation_outline.md`

These are meant to help you move quickly from working code to a polished academic submission.

## How to present this project

Suggested storyline:

1. Enterprises generate network data at multiple locations.
2. Moving all raw data to one place can create privacy and bandwidth concerns.
3. Federated analytics allows each site to train locally and share only learned parameters.
4. Spark can be introduced later for large-scale preprocessing when deployment grows.

## Future upgrades

- add categorical encoding for fuller UNSW-NB15 feature usage
- run the preprocessing stage with PySpark
- compare more models such as XGBoost and Isolation Forest
- deploy the detection API with Flask or FastAPI
- connect the dashboard to live packet or log ingestion

## Reference inspiration

The topic was inspired by this repository:

- https://github.com/doolamdattatreya2025/AI-Cloud-IDS.git

This implementation is an original lightweight build rather than a direct reproduction.
