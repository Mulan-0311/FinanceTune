"""Evaluation import, metric inspection and base vs fine-tuned comparison."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components import ui
from src.services import datasets as dataset_service
from src.services import evaluation as evaluation_service
from src.utils.config import LABELS


def render() -> None:
    ui.page_header(
        "Evaluation",
        "Score the base model and the fine-tuned adapter on the same frozen test split, "
        "with the same prompt and decoding settings.",
        "Metrics are computed only from imported predictions",
    )
    experiment = ui.experiment_picker(
        "evaluation_picker", "Create an experiment first."
    )
    if not experiment:
        return

    version = experiment["dataset_version"]
    if not version or not version.get("split"):
        st.error("This experiment has no test split.")
        return
    split = version["split"]
    ui.metric_cards(
        [
            {
                "label": "Test rows",
                "value": split["counts"]["test"],
                "help": "Held out",
            },
            {
                "label": "Test checksum",
                "value": split["test_checksum"][:10],
                "help": "Frozen split",
            },
            {"label": "Split seed", "value": split["seed"], "help": split["split_id"]},
            {
                "label": "Adapter",
                "value": "Imported" if experiment.get("adapter") else "Missing",
                "help": "Required for fine-tuned evaluation",
            },
        ]
    )

    tab_import, tab_results, tab_compare = st.tabs(
        ["Import predictions", "Results", "Comparison"]
    )
    with tab_import:
        _import(experiment)
    with tab_results:
        _results(experiment)
    with tab_compare:
        _comparison(experiment)


def _import(experiment: dict) -> None:
    ui.section_title(
        "Import prediction file",
        "Both scripts in the training package write this file on the test split.",
    )
    st.markdown(
        "Required columns: `id`, `gold`, `pred`. The `id` values must match the frozen test "
        "split exactly. Accepted formats: CSV and JSON lines."
    )
    st.caption(
        "Base model file: outputs_base/base_test_predictions.jsonl · "
        "Fine-tuned file: outputs/test_predictions.jsonl"
    )
    with st.form(f"eval_import_{experiment['id']}"):
        kind = st.radio(
            "Model",
            ["base", "lora"],
            horizontal=True,
            format_func=lambda value: (
                "Base model" if value == "base" else "Fine-tuned adapter"
            ),
        )
        file = st.file_uploader("Predictions (.csv or .jsonl)", type=["csv", "jsonl"])
        model_version = st.text_input("Model version label (optional)", max_chars=200)
        submitted = st.form_submit_button("Import predictions", type="primary")

    if submitted:
        if not file:
            st.error("Select a prediction file.")
            return
        try:
            evaluation = evaluation_service.import_predictions(
                experiment["id"],
                model_kind=kind,
                data=file.getvalue(),
                filename=file.name,
                model_version=model_version or None,
            )
        except evaluation_service.EvaluationError as exc:
            st.error(str(exc))
        else:
            metrics = evaluation["metrics"]
            st.success(
                f"Evaluation stored: macro F1 {metrics['macro_f1']:.4f}, "
                f"accuracy {metrics['accuracy']:.4f} on {metrics['rows']} rows."
            )
            st.rerun()


def _metric_table(evaluation: dict) -> pd.DataFrame:
    metrics = evaluation["metrics"]
    return pd.DataFrame(
        [
            {"metric": "Accuracy", "value": metrics["accuracy"]},
            {"metric": "Macro precision", "value": metrics["macro_precision"]},
            {"metric": "Macro recall", "value": metrics["macro_recall"]},
            {"metric": "Macro F1", "value": metrics["macro_f1"]},
        ]
    )


def _results(experiment: dict) -> None:
    latest = evaluation_service.latest_by_kind(experiment["id"])
    if not latest["base"] and not latest["lora"]:
        ui.empty_state(
            "No evaluations yet",
            "Import the base-model predictions first, then the fine-tuned predictions.",
        )
        return

    for kind, label in (("base", "Base model"), ("lora", "Fine-tuned adapter")):
        evaluation = latest[kind]
        st.markdown(f"### {label}")
        if not evaluation:
            ui.empty_state(
                f"No {label.lower()} evaluation",
                "Import its prediction file in the first tab.",
            )
            continue
        metrics = evaluation["metrics"]
        provenance = metrics.get("provenance", {})
        ui.metric_cards(
            [
                {
                    "label": "Macro F1",
                    "value": f"{metrics['macro_f1']:.3f}",
                    "help": "Unweighted mean",
                },
                {
                    "label": "Accuracy",
                    "value": f"{metrics['accuracy']:.3f}",
                    "help": f"{metrics['rows']} test rows",
                },
                {
                    "label": "Macro precision",
                    "value": f"{metrics['macro_precision']:.3f}",
                    "help": "Per-class mean",
                },
                {
                    "label": "Macro recall",
                    "value": f"{metrics['macro_recall']:.3f}",
                    "help": "Per-class mean",
                },
            ]
        )
        col1, col2 = st.columns(2, gap="large")
        with col1:
            st.caption("Per-class metrics")
            rows = [
                {
                    "label": label_name,
                    "precision": values["precision"],
                    "recall": values["recall"],
                    "f1": values["f1"],
                    "support": values["support"],
                }
                for label_name, values in metrics["per_class"].items()
            ]
            st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)
        with col2:
            st.caption("Confusion matrix (rows = true label)")
            st.dataframe(
                pd.DataFrame(metrics["confusion_rows"]),
                hide_index=True,
                use_container_width=True,
            )

        st.caption(
            f"Model version: {evaluation['model_version']} · evaluated {ui.fmt_time(evaluation['created_at'])} · "
            f"test checksum {provenance.get('test_checksum', '')[:12]}"
        )
        with st.expander(f"Sample errors ({metrics.get('error_count', 0)})"):
            if metrics.get("errors"):
                st.dataframe(
                    pd.DataFrame(metrics["errors"])[["text", "gold", "pred"]],
                    hide_index=True,
                    use_container_width=True,
                )
            else:
                st.markdown("No misclassified rows on this test set.")
        with st.expander("Prompt, decoding and provenance"):
            ui.code_block(
                f"prompt template:\n{evaluation['prompt_template']}\n\n"
                f"decoding: {evaluation['decoding']}\n"
                f"dataset: {provenance.get('dataset_name')} v{provenance.get('dataset_version')}\n"
                f"split: {provenance.get('split_id')}\n"
                f"test checksum: {provenance.get('test_checksum')}\n"
                f"model: {provenance.get('model_id')} ({provenance.get('model_kind')})"
            )


def _comparison(experiment: dict) -> None:
    try:
        comparison = evaluation_service.compare(experiment["id"])
    except evaluation_service.EvaluationError as exc:
        st.error(str(exc))
        return

    if not comparison.get("ready"):
        missing = " and ".join(
            "base-model" if kind == "base" else "fine-tuned"
            for kind in comparison["missing"]
        )
        ui.empty_state(
            "Comparison not ready",
            f"Import the {missing} evaluation on this test split to compare the models.",
        )
        return

    direction_label = {
        "improved": "Improved on all four metrics",
        "regressed": "Lower on all four metrics",
        "mixed": "Mixed result",
        "no_change": "No measured change",
    }[comparison["direction"]]
    st.markdown(
        ui.badge_html(direction_label, comparison["direction"]), unsafe_allow_html=True
    )
    st.caption(
        "This statement is limited to this test split and these decoding settings. "
        "It is not a general performance claim."
    )

    base = comparison["base"]["metrics"]
    tuned = comparison["tuned"]["metrics"]
    rows = []
    for key, label in (
        ("accuracy", "Accuracy"),
        ("macro_precision", "Macro precision"),
        ("macro_recall", "Macro recall"),
        ("macro_f1", "Macro F1"),
    ):
        rows.append(
            {
                "metric": label,
                "base": base[key],
                "fine-tuned": tuned[key],
                "delta": comparison["delta"][key],
            }
        )
    st.dataframe(pd.DataFrame(rows), hide_index=True, use_container_width=True)

    st.caption("Per-class F1")
    st.dataframe(
        pd.DataFrame(
            [
                {"label": label, **values}
                for label, values in comparison["per_class"].items()
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )

    col1, col2 = st.columns(2, gap="large")
    with col1:
        st.caption("Base model confusion matrix")
        st.dataframe(
            pd.DataFrame(base["confusion_rows"]),
            hide_index=True,
            use_container_width=True,
        )
    with col2:
        st.caption("Fine-tuned confusion matrix")
        st.dataframe(
            pd.DataFrame(tuned["confusion_rows"]),
            hide_index=True,
            use_container_width=True,
        )

    provenance = comparison["provenance"]
    ui.note(
        f"Same test split: {provenance['test_rows']} rows, checksum "
        f"{provenance['test_checksum'][:16]}. Prompt identical: "
        f"{'yes' if provenance['prompt_identical'] else 'no'}. Decoding identical: "
        f"{'yes' if provenance['decoding_identical'] else 'no'}.",
        (
            "info"
            if provenance["prompt_identical"] and provenance["decoding_identical"]
            else "warning"
        ),
    )
    if not (provenance["prompt_identical"] and provenance["decoding_identical"]):
        st.error("The comparison is not fair: the prompt or decoding settings differ.")
