from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import pandas as pd
import streamlit as st

from src.ids_project.data import prepare_default_dataset, prepare_uploaded_dataframe
from src.ids_project.train import run_experiment


PROJECT_ROOT = Path(__file__).resolve().parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


st.set_page_config(
    page_title="Advanced IDS Dashboard",
    page_icon="IDS",
    layout="wide",
)


if "summary" not in st.session_state:
    st.session_state.summary = None

if "run_error" not in st.session_state:
    st.session_state.run_error = None


def render_summary_cards(summary) -> None:
    metrics_columns = st.columns(4)
    metrics_columns[0].metric("Dataset", summary["dataset_name"])
    metrics_columns[1].metric("Samples", f"{summary['sample_count']:,}")
    metrics_columns[2].metric("Centralized F1", f"{summary['centralized']['f1']:.3f}")
    metrics_columns[3].metric("Federated F1", f"{summary['federated']['f1']:.3f}")


def render_metrics_tables(summary) -> None:
    comparison_frame = pd.DataFrame(
        [
            {"model": "Centralized", **summary["centralized"]},
            {"model": "Federated", **summary["federated"]},
        ]
    )
    st.subheader("Model Comparison")
    st.dataframe(comparison_frame, use_container_width=True)


def render_plots(summary) -> None:
    st.subheader("Evaluation Visuals")
    col1, col2 = st.columns(2)
    col1.image(summary["output_paths"]["confusion_matrix_plot"], caption="Confusion matrices")
    col2.image(summary["output_paths"]["comparison_plot"], caption="Metric comparison")

    col3, col4 = st.columns(2)
    col3.image(summary["output_paths"]["class_distribution_plot"], caption="Class distribution")
    col4.image(summary["output_paths"]["feature_importance_plot"], caption="Feature importance")


def render_notes(summary) -> None:
    st.subheader("Project Notes")
    for note in summary["notes"]:
        st.write(f"- {note}")
    st.info(summary["spark_note"])


def execute_project_dataset_run() -> None:
    try:
        with st.spinner("Running experiment and generating visuals..."):
            prepared_dataset = prepare_default_dataset()
            summary = run_experiment(prepared_dataset, output_dir=ARTIFACTS_DIR)
        st.session_state.summary = asdict(summary)
        st.session_state.run_error = None
    except Exception as exc:  # pragma: no cover - UI error surfacing
        st.session_state.summary = None
        st.session_state.run_error = str(exc)


def execute_uploaded_dataset_run(preview_df: pd.DataFrame, label_column: str, dataset_name: str) -> None:
    try:
        with st.spinner("Running uploaded dataset experiment..."):
            prepared_dataset = prepare_uploaded_dataframe(
                preview_df,
                label_column=label_column,
                dataset_name=dataset_name,
            )
            summary = run_experiment(prepared_dataset, output_dir=ARTIFACTS_DIR)
        st.session_state.summary = asdict(summary)
        st.session_state.run_error = None
    except Exception as exc:  # pragma: no cover - UI error surfacing
        st.session_state.summary = None
        st.session_state.run_error = str(exc)


st.title("Advanced Intrusion Detection System")
st.caption(
    "Centralized IDS baseline, federated analytics simulation, and lightweight Spark positioning for scalable preprocessing."
)

st.sidebar.header("Run Options")
data_mode = st.sidebar.radio(
    "Choose a data source",
    options=["Use project dataset", "Upload CSV"],
)

if data_mode == "Use project dataset":
    st.sidebar.write(
        "This uses UNSW-NB15 if parquet support is installed; otherwise it falls back to synthetic data."
    )
    if st.sidebar.button("Run experiment", type="primary", use_container_width=True):
        execute_project_dataset_run()
else:
    uploaded_file = st.sidebar.file_uploader("Upload a CSV dataset", type=["csv"])
    if uploaded_file is not None:
        preview_df = pd.read_csv(uploaded_file)
        label_column = st.sidebar.selectbox(
            "Select the binary target column",
            options=list(preview_df.columns),
        )
        st.subheader("Uploaded Dataset Preview")
        st.dataframe(preview_df.head(10), use_container_width=True)
        if st.sidebar.button("Run uploaded dataset experiment", type="primary", use_container_width=True):
            execute_uploaded_dataset_run(
                preview_df,
                label_column=label_column,
                dataset_name=uploaded_file.name,
            )

if st.session_state.run_error:
    st.error(f"Experiment failed: {st.session_state.run_error}")

if st.session_state.summary is not None:
    summary = st.session_state.summary
    render_summary_cards(summary)
    render_metrics_tables(summary)
    render_plots(summary)
    render_notes(summary)
else:
    st.write("Run an experiment from the sidebar to generate metrics and visuals.")
