"""Dashboard: project summary and entry points."""

from __future__ import annotations

import streamlit as st

from app.components import ui
from src.db import recent_activity
from src.models.inference import runtime_status
from src.services import datasets as dataset_service
from src.services import evaluation as evaluation_service
from src.services import experiments as experiment_service
from src.services import training as training_service
from src.utils.config import MODEL_REGISTRY


def render() -> None:
    ui.page_header(
        "Dashboard",
        "Prepare a financial sentiment dataset, configure a LoRA experiment, "
        "import training results and compare the fine-tuned model with its base model.",
        "Workspace: local SQLite metadata",
    )

    datasets = dataset_service.list_datasets()
    experiments = experiment_service.list_experiments()
    latest = experiments[0] if experiments else None
    latest_job = training_service.latest_job(latest["id"]) if latest else None
    latest_eval = None
    comparison = None
    if latest:
        latest_eval = evaluation_service.latest_by_kind(latest["id"])["lora"]
        try:
            comparison = evaluation_service.compare(latest["id"])
        except evaluation_service.EvaluationError:
            comparison = None

    ui.metric_cards(
        [
            {
                "label": "Datasets",
                "value": len(datasets),
                "help": "Uploaded and sample datasets",
            },
            {
                "label": "Experiments",
                "value": len(experiments),
                "help": "Configured LoRA runs",
            },
            {
                "label": "Latest training",
                "value": (latest_job["display_status"] if latest_job else "No import"),
                "help": (
                    ui.fmt_time(latest_job["imported_at"])
                    if latest_job
                    else "No training results imported"
                ),
            },
            {
                "label": "Latest macro F1 (fine-tuned)",
                "value": (
                    f"{latest_eval['metrics']['macro_f1']:.3f}" if latest_eval else "—"
                ),
                "help": "Only measured values are shown",
            },
        ]
    )

    left, right = st.columns([3, 2], gap="large")

    with left:
        ui.section_title(
            "Quick actions",
            "Start with the sample dataset if you have no CSV file yet.",
        )
        col1, col2, col3 = st.columns(3)
        if col1.button(
            "Upload or load a dataset", type="primary", use_container_width=True
        ):
            st.session_state["nav"] = "Datasets"
            st.rerun()
        if col2.button("Create an experiment", use_container_width=True):
            st.session_state["nav"] = "Experiments"
            st.rerun()
        if col3.button("Open playground", use_container_width=True):
            st.session_state["nav"] = "Model Playground"
            st.rerun()

        ui.section_title(
            "With the latest experiment" if latest else "What the workflow looks like"
        )
        if latest:
            st.markdown(
                f"{ui.status_badge(latest['status'].replace('_', ' ').title(), latest['status'])}"
                f"&nbsp; <strong>{latest['id']}</strong> · {latest['model']['name']} · "
                f"{latest['dataset_name']}",
                unsafe_allow_html=True,
            )
            st.caption(
                "Training runs happen in an external GPU environment. FinanceTune shows only "
                "imported results and the import time."
            )
            if comparison and comparison.get("ready"):
                ui.note(
                    f"Measured comparison on the same test split: fine-tuned model is "
                    f"{comparison['direction'].replace('_', ' ')} (macro F1 delta "
                    f"{comparison['delta']['macro_f1']:+.4f}).",
                    "info",
                )
            elif comparison:
                ui.note(
                    "A comparison needs both a base-model evaluation and a fine-tuned evaluation "
                    "on the same test split.",
                    "warning",
                )
        else:
            st.markdown(
                "1. Upload a CSV or load the Financial PhraseBank sample.\n"
                "2. Validate the schema, remove duplicates and create the 80/10/10 split.\n"
                "3. Choose a base model and LoRA settings, then export the training package.\n"
                "4. Train in Colab and import the log, adapter and predictions.\n"
                "5. Compare base vs fine-tuned metrics on the frozen test split."
            )

        ui.section_title("Recent activity")
        activity = recent_activity(8)
        if activity:
            for item in activity:
                st.markdown(
                    f"<div style='padding:6px 0;border-bottom:1px solid #F1F5F9;font-size:13px;'>"
                    f"<strong>{ui.fmt_time(item['created_at'])}</strong> — {item['message']}</div>",
                    unsafe_allow_html=True,
                )
        else:
            ui.empty_state(
                "No activity yet", "Upload a dataset or load the sample to start."
            )

    with right:
        ui.section_title("Environment")
        status = runtime_status()
        if status["available"]:
            ui.note(
                "Local model runtime is installed. Inference and evaluation can run here.",
                "info",
            )
        else:
            ui.note(status["reason"], "warning")

        st.markdown(
            f"<div class='ft-card'><div class='ft-metric-label'>Supported base models</div>"
            + "".join(
                f"<div style='font-size:13px;padding:6px 0;border-bottom:1px solid #F1F5F9;'>"
                f"<strong>{model['name']}</strong><br>"
                f"<span style='color:#64748B;'>{model['license']} · {model['parameters']} parameters</span></div>"
                for model in MODEL_REGISTRY
            )
            + "</div>",
            unsafe_allow_html=True,
        )
        ui.note(
            "Classification output only. FinanceTune gives no investment advice and does not "
            "promise that fine-tuning improves accuracy.",
            "info",
        )
