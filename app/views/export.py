"""Model export: adapter artifacts, reload instructions and API usage."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components import ui
from src.services import experiments as experiment_service


def render() -> None:
    ui.page_header(
        "Model Export",
        "Download the adapter, check its checksum and reload it with the base model.",
        "Adapter only, not a merged model",
    )
    experiment = ui.experiment_picker("export_picker", "Create an experiment first.")
    if not experiment:
        return

    adapter = experiment.get("adapter")
    if not adapter:
        ui.empty_state(
            "No adapter imported",
            "Import the adapter zip from the Colab run under Training. The export uses that exact file.",
        )
        return

    ui.metric_cards(
        [
            {
                "label": "Adapter",
                "value": f"{adapter['checksum'][:10]}",
                "help": "SHA-256 prefix of the uploaded zip",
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
                "label": "Imported",
                "value": ui.fmt_time(adapter["created_at"]).split(",")[0],
                "help": ui.fmt_time(adapter["created_at"]),
            },
        ]
    )

    ui.section_title("Adapter files")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "file": item["artifact_type"],
                    "checksum": item["checksum"],
                    "path": item["artifact_path"],
                }
                for item in experiment["artifacts"]
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )
    st.caption(f"Adapter directory on disk: {adapter['artifact_path']}")

    ui.section_title("Download")
    if st.checkbox("Prepare download files", key=f"export_prep_{experiment['id']}"):
        try:
            paths = experiment_service.download_paths(experiment)
            st.download_button(
                "Download reproducibility package (.zip)",
                data=paths["package"].read_bytes(),
                file_name=f"{experiment['id']}_package.zip",
                mime="application/zip",
                type="primary",
            )
            st.caption(
                "The package holds the config, the frozen splits, the scripts and the notebook."
            )
        except experiment_service.ExperimentError as exc:
            st.error(str(exc))

    ui.section_title("Reload the adapter")
    st.markdown(
        "Use the same base model and the PEFT library. The adapter is a separate artifact."
    )
    ui.code_block(
        "from transformers import AutoModelForCausalLM, AutoTokenizer\n"
        "from peft import PeftModel\n\n"
        f'tokenizer = AutoTokenizer.from_pretrained("{experiment["model_id"]}")\n'
        f'model = AutoModelForCausalLM.from_pretrained("{experiment["model_id"]}")\n'
        f'model = PeftModel.from_pretrained(model, "{adapter["artifact_path"]}")\n'
        "model.eval()"
    )

    ui.section_title("Inference API")
    ui.code_block(
        "uvicorn backend.main:app --host 0.0.0.0 --port 8000\n\n"
        "curl -X POST http://localhost:8000/predict \\\n"
        '  -H "Content-Type: application/json" \\\n'
        f'  -d \'{{"experiment_id": "{experiment["id"]}", "text": "Revenue fell 4%."}}\'\n\n'
        "# Requires requirements-ml.txt (torch, transformers, peft)."
    )
    ui.note(
        "The adapter needs the base model to run. Keep the base-model identifier and revision "
        "with the artifact; a different base model will not load it correctly.",
        "info",
    )
    ui.note(
        "This is a research artifact for sentiment classification. Do not use its output as "
        "investment advice.",
        "warning",
    )
