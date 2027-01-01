"""Experiment creation and reproducible training configuration."""

from __future__ import annotations

import json

import pandas as pd
import streamlit as st
import yaml

from app.components import ui
from src.services import datasets as dataset_service
from src.services import experiments as experiment_service
from src.utils.config import LORA_BOUNDS, LORA_DEFAULTS, MODEL_REGISTRY


def render() -> None:
    ui.page_header(
        "Experiments",
        "Choose a dataset version and a base model, set the LoRA parameters and export a "
        "reproducible training package.",
        "Training runs externally on a GPU",
    )

    tab_create, tab_manage = st.tabs(["Create experiment", "Experiments and exports"])
    with tab_create:
        _create()
    with tab_manage:
        _manage()


def _create() -> None:
    versions = dataset_service.list_processed_versions()
    if not versions:
        ui.empty_state(
            "No prepared dataset",
            "Create a dataset split in Datasets → Preprocess and split before you configure training.",
        )
        return

    labels = {
        f"{version['dataset_name']} · v{version['version']} · {version['row_count']} rows": version
        for version in versions
    }
    default = st.session_state.get("experiment_dataset_version")
    keys = list(labels)
    default_index = next(
        (
            index
            for index, key in enumerate(keys)
            if default and labels[key]["id"] == default
        ),
        0,
    )
    choice = st.selectbox(
        "Dataset version", keys, index=default_index, key="exp_version"
    )
    version = labels[choice]
    split = version["split"]
    st.caption(
        f"Split {split['split_id']} · train {split['counts']['train']} / "
        f"validation {split['counts']['validation']} / test {split['counts']['test']} · "
        f"test checksum {split['test_checksum'][:16]}"
    )

    model_names = {
        f"{model['name']} · {model['parameters']}": model for model in MODEL_REGISTRY
    }
    model_choice = st.selectbox("Base model", list(model_names), key="exp_model")
    model = model_names[model_choice]
    st.markdown(
        f"<div class='ft-card'><strong>{model['id']}</strong><br>"
        f"<span style='font-size:13px;color:#475569;'>License: {model['license']} · "
        f"{model['hardware']}</span><br>"
        f"<a href='{model['card_url']}' target='_blank' style='font-size:13px;'>Open model card</a></div>",
        unsafe_allow_html=True,
    )

    st.markdown("**LoRA settings**")
    col1, col2, col3, col4 = st.columns(4)
    mode = col1.selectbox(
        "Mode",
        ["lora", "qlora"],
        help="QLoRA loads the base model in 4-bit form and needs a CUDA GPU.",
    )
    rank = col1.number_input("Rank (r)", 1, 256, LORA_DEFAULTS["rank"], 1)
    alpha = col2.number_input("Alpha", 1, 512, LORA_DEFAULTS["alpha"], 1)
    dropout = col2.number_input(
        "Dropout", 0.0, 0.9, LORA_DEFAULTS["dropout"], 0.01, format="%.2f"
    )
    learning_rate = col3.number_input(
        "Learning rate", 1e-6, 1e-2, LORA_DEFAULTS["learning_rate"], 1e-5, format="%.5f"
    )
    epochs = col3.number_input("Epochs", 1, 20, LORA_DEFAULTS["epochs"], 1)
    batch_size = col4.number_input("Batch size", 1, 64, LORA_DEFAULTS["batch_size"], 1)
    grad_accum = col4.number_input(
        "Grad accumulation", 1, 64, LORA_DEFAULTS["gradient_accumulation"], 1
    )

    col1, col2, col3 = st.columns(3)
    max_seq = col1.number_input(
        "Max sequence length", 64, 2048, LORA_DEFAULTS["max_sequence_length"], 16
    )
    seed = col2.number_input(
        "Random seed", 0, 2**31 - 1, LORA_DEFAULTS["seed"], 1, format="%d"
    )
    modules = col3.multiselect(
        "Target modules", model["target_modules"], default=model["target_modules"]
    )

    warnings = []
    if alpha < rank:
        warnings.append(
            "Alpha is smaller than the rank. This usually reduces the update size."
        )
    if mode == "qlora":
        warnings.append(
            "QLoRA needs a CUDA GPU with bitsandbytes. CPU-only environments must use LoRA."
        )
    for warning in warnings:
        st.caption(f"⚠ {warning}")

    if st.button("Create experiment", type="primary"):
        try:
            experiment = experiment_service.create_experiment(
                dataset_version_id=version["id"],
                model_id=model["id"],
                lora_config={
                    "mode": mode,
                    "rank": int(rank),
                    "alpha": int(alpha),
                    "dropout": float(dropout),
                    "learning_rate": float(learning_rate),
                    "epochs": int(epochs),
                    "batch_size": int(batch_size),
                    "gradient_accumulation": int(grad_accum),
                    "max_sequence_length": int(max_seq),
                    "seed": int(seed),
                    "target_modules": modules,
                },
            )
        except experiment_service.ExperimentError as exc:
            st.error(str(exc))
        else:
            st.success(f"Experiment {experiment['id']} created.")
            st.session_state["experiment_selected"] = experiment["id"]
            st.rerun()

    with st.expander("Parameter bounds"):
        st.dataframe(
            pd.DataFrame(
                [
                    {"parameter": field, "minimum": bounds[0], "maximum": bounds[1]}
                    for field, bounds in LORA_BOUNDS.items()
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )


def _manage() -> None:
    experiment = ui.experiment_picker(
        "experiments_picker", "Create an experiment first."
    )
    if not experiment:
        return

    st.markdown(
        f"{ui.badge_html(experiment['status'].replace('_', ' ').title(), experiment['status'])}"
        f"&nbsp; <strong>{experiment['id']}</strong>",
        unsafe_allow_html=True,
    )
    ui.metric_cards(
        [
            {
                "label": "Dataset",
                "value": experiment["dataset_name"],
                "help": f"Version {experiment['dataset_version']['version']}",
            },
            {
                "label": "Base model",
                "value": experiment["model"]["name"],
                "help": experiment["model_id"],
            },
            {
                "label": "LoRA",
                "value": f"r{experiment['lora']['rank']} · α{experiment['lora']['alpha']}",
                "help": experiment["lora"]["mode"].upper(),
            },
            {
                "label": "Created",
                "value": ui.fmt_time(experiment["created_at"]).split(",")[0],
                "help": ui.fmt_time(experiment["created_at"]),
            },
        ]
    )

    config = experiment_service.training_config(experiment)
    col1, col2 = st.columns([3, 2], gap="large")
    with col1:
        ui.section_title(
            "Configuration snapshot", "Every experiment stores these settings."
        )
        st.code(yaml.safe_dump(config, sort_keys=False), language="yaml")
    with col2:
        ui.section_title("Export")
        st.caption(
            "The package contains the frozen splits, the config, the training script and "
            "the Colab notebook. Train in Colab, then import the results."
        )
        if st.checkbox("Prepare download files", key=f"prep_{experiment['id']}"):
            try:
                paths = experiment_service.download_paths(experiment)
                st.download_button(
                    "Download training package (.zip)",
                    data=paths["package"].read_bytes(),
                    file_name=f"{experiment['id']}_package.zip",
                    mime="application/zip",
                    type="primary",
                )
                st.download_button(
                    "Download notebook (.ipynb)",
                    data=paths["notebook"].read_bytes(),
                    file_name=f"{experiment['id']}_lora_training.ipynb",
                    mime="application/x-ipynb+json",
                )
                st.download_button(
                    "Download config (.yaml)",
                    data=paths["config"].read_bytes(),
                    file_name="training_config.yaml",
                    mime="text/yaml",
                )
            except experiment_service.ExperimentError as exc:
                st.error(str(exc))

        st.markdown("**Run order**")
        st.markdown(
            "1. Download the package.\n2. Open the notebook in Colab with a T4 GPU.\n"
            "3. Upload the package and run all cells.\n4. Download the adapter zip, log and "
            "both prediction files.\n5. Import them under Training and Evaluation."
        )
        ui.note(
            "Colab sessions are temporary. Download the artifacts before the runtime ends.",
            "warning",
        )

    with st.expander("Raw JSON configuration"):
        st.code(json.dumps(config, indent=2), language="json")
