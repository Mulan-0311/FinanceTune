"""Model playground: classify one piece of financial text."""

from __future__ import annotations

import streamlit as st

from app.components import ui
from src.models import inference

EXAMPLE = "Operating profit rose to EUR 12.4 million from EUR 9.1 million a year earlier, helped by stronger demand."


def render() -> None:
    ui.page_header(
        "Model Playground",
        "Send one sentence to the selected model and read its sentiment prediction.",
        "Classification output, not financial advice",
    )

    runtime = inference.runtime_status()
    experiment = ui.experiment_picker(
        "playground_picker", "Create an experiment and export a training package first."
    )
    if not experiment:
        return

    if not experiment.get("adapter"):
        ui.note(
            "This experiment has no imported adapter, so the playground would use the base model only. "
            "Import the adapter under Training to test the fine-tuned model.",
            "warning",
        )

    text = st.text_area(
        "Financial text",
        value=EXAMPLE,
        height=140,
        max_chars=inference.MAX_INPUT_CHARS,
        help=f"Maximum {inference.MAX_INPUT_CHARS} characters.",
    )

    if runtime["available"]:
        submitted = st.button("Classify", type="primary")
        if submitted:
            try:
                result = inference.predict(experiment, text)
            except inference.InferenceError as exc:
                st.error(str(exc))
            except inference.RuntimeUnavailable as exc:
                st.warning(str(exc))
            else:
                ui.metric_cards(
                    [
                        {
                            "label": "Predicted sentiment",
                            "value": result["label"].title(),
                            "help": "Model output",
                        },
                        {
                            "label": "Confidence (first token)",
                            "value": (
                                f"{max(result['scores'].values()):.2f}"
                                if result["scores"]
                                else "—"
                            ),
                            "help": "Only when the model gives scores",
                        },
                        {
                            "label": "Adapter",
                            "value": (
                                "Applied"
                                if result["model"]["adapter_version"]
                                else "None"
                            ),
                            "help": result["model"]["adapter_version"] or "Base model",
                        },
                    ]
                )
                if result["scores"]:
                    st.dataframe(
                        [
                            {"label": key, "score": value}
                            for key, value in result["scores"].items()
                        ],
                        hide_index=True,
                        use_container_width=True,
                    )
                if not result["parsed"]:
                    st.warning(
                        f"The model reply could not be mapped to a label. Raw reply: {result['raw_output']}"
                    )
                st.caption(result["disclaimer"])
    else:
        ui.empty_state(
            "Local model runtime is not installed",
            runtime["reason"],
        )
        st.markdown(
            "The playground uses the local runtime only. To test the model now, run this in a "
            "GPU environment with `requirements-ml.txt`:"
        )
        ui.code_block(
            "python training/evaluate_model.py --config training_config.yaml \\\n"
            "    --model lora --adapter outputs/adapter\n\n"
            "# or start the API with the ML extras installed and call:\n"
            "curl -X POST http://localhost:8000/predict \\\n"
            '  -H "Content-Type: application/json" \\\n'
            f'  -d \'{{"experiment_id": "{experiment["id"]}", "text": "Revenue fell 4%."}}\''
        )
        ui.note(
            "FinanceTune does not invent predictions. Without a model runtime it reports that "
            "inference is unavailable instead of showing a fake result.",
            "info",
        )
