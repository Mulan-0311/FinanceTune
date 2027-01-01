"""Training monitor: imported logs, metrics and artifacts."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components import ui
from src.services import experiments as experiment_service
from src.services import training as training_service


def render() -> None:
    ui.page_header(
        "Training",
        "Import the log, metrics and adapter from an external GPU run. "
        "FinanceTune shows only results it can verify.",
        "No live Colab connection",
    )
    experiment = ui.experiment_picker("training_picker", "Create an experiment first.")
    if not experiment:
        return

    job = training_service.latest_job(experiment["id"])
    _status_panel(experiment, job)

    if job:
        _results(experiment, job)

    st.divider()
    _import_form(experiment)


def _status_panel(experiment: dict, job: dict | None) -> None:
    if not job:
        ui.empty_state(
            "No training results imported yet",
            "Run the exported notebook in Colab, then import its outputs here. "
            "No loss curve is shown until real log data exists.",
        )
        return

    tone = {"Failed": "error", "Unknown": "neutral", "Stale import": "warning"}.get(
        job["display_status"], "info"
    )
    col1, col2, col3 = st.columns([2, 2, 3])
    col1.markdown(
        f"<div class='ft-metric-label'>Training state</div>"
        f"<div style='margin-top:6px;'>{ui.badge_html(job['display_status'], tone)}</div>",
        unsafe_allow_html=True,
    )
    col2.markdown(
        f"<div class='ft-metric-label'>Last import</div>"
        f"<div style='font-size:15px;margin-top:6px;'>{ui.fmt_time(job['imported_at'])}</div>",
        unsafe_allow_html=True,
    )
    col3.markdown(
        f"<div class='ft-metric-label'>Source</div>"
        f"<div style='font-size:14px;margin-top:6px;'>{job['environment']} · imported by the user</div>",
        unsafe_allow_html=True,
    )
    st.caption(
        "Imported results are a snapshot. The external run is not monitored live, so "
        "'Imported' does not mean 'running now'."
    )
    if job["notes"]:
        st.markdown(f"**Notes from the run:** {job['notes']}")


def _results(experiment: dict, job: dict) -> None:
    metrics = job.get("metrics", [])
    ui.section_title(
        "Loss and learning rate", "Values come only from the imported log file."
    )

    if not metrics:
        ui.empty_state(
            "No metric rows", "The imported log did not contain loss values."
        )
    else:
        frame = pd.DataFrame(metrics).set_index("step")
        loss_columns = [
            column
            for column in ("train_loss", "validation_loss")
            if frame[column].notna().any()
        ]
        if loss_columns:
            st.line_chart(frame[loss_columns], height=260)
        else:
            st.info("The log has no train or validation loss values.")
        table = frame.reset_index()
        st.caption("Table view of the imported metrics")
        st.dataframe(table, hide_index=True, use_container_width=True)
        st.download_button(
            "Download imported log (.csv)",
            data=training_service.job_metrics_csv(job),
            file_name=f"{experiment['id']}_training_log.csv",
            mime="text/csv",
        )

    st.divider()
    ui.section_title("Artifacts")
    if not experiment["artifacts"]:
        ui.empty_state("No artifacts", "Import the adapter zip from the Colab run.")
        return
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "type": artifact["artifact_type"],
                    "checksum": artifact["checksum"][:16],
                    "created": ui.fmt_time(artifact["created_at"]),
                    "path": artifact["artifact_path"],
                }
                for artifact in experiment["artifacts"]
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    if not experiment.get("adapter"):
        st.warning("No LoRA adapter has been imported for this experiment yet.")


def _import_form(experiment: dict) -> None:
    ui.section_title(
        "Import training results", "Log CSV, adapter zip and an optional metrics JSON."
    )
    with st.form(f"import_{experiment['id']}", clear_on_submit=False):
        col1, col2 = st.columns(2)
        log_file = col1.file_uploader(
            "Training log (.csv)", type=["csv"], key=f"log_{experiment['id']}"
        )
        adapter_file = col2.file_uploader(
            "Adapter archive (.zip)",
            type=["zip"],
            key=f"adapter_{experiment['id']}",
            help="Must contain adapter_config.json and adapter_model.safetensors or .bin.",
        )
        metrics_file = st.file_uploader(
            "Metrics report (.json, optional)",
            type=["json"],
            key=f"metrics_{experiment['id']}",
        )
        col1, col2 = st.columns(2)
        environment = col1.selectbox(
            "Environment", ["Google Colab", "Local GPU", "Other"], index=0
        )
        status = col2.selectbox(
            "Run status", ["completed", "failed", "unknown"], index=0
        )
        notes = st.text_area(
            "Notes",
            max_chars=2000,
            placeholder="Example: 2 epochs, T4 GPU, loss plateaued at step 120.",
        )
        submitted = st.form_submit_button("Import results", type="primary")

    if submitted:
        if not any([log_file, adapter_file, metrics_file]):
            st.error("Add at least one file.")
            return
        try:
            job = training_service.import_results(
                experiment["id"],
                log_file=(log_file.name, log_file.getvalue()) if log_file else None,
                adapter_file=(
                    (adapter_file.name, adapter_file.getvalue())
                    if adapter_file
                    else None
                ),
                metrics_file=(
                    (metrics_file.name, metrics_file.getvalue())
                    if metrics_file
                    else None
                ),
                environment=environment,
                status=status,
                notes=notes,
            )
        except training_service.TrainingImportError as exc:
            st.error(str(exc))
        else:
            st.success(
                f"Imported {len(job['metrics'])} metric rows. State: {job['display_status']}."
            )
            st.rerun()
