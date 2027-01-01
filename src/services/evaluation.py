"""Base vs fine-tuned evaluation on the same frozen test split."""

from __future__ import annotations

import csv
import io
import json
from pathlib import Path

import pandas as pd

from src.data import loader
from src.db import log_activity, new_id, now_iso, query, query_one, transaction
from src.evaluation.metrics import compare_metrics, compute_metrics, confusion_rows
from src.services import datasets as dataset_service
from src.services import experiments as experiment_service
from src.utils.config import (
    ARTIFACT_DIR,
    DECODING_DEFAULTS,
    LABELS,
    PROMPT_TEMPLATE,
    ensure_dirs,
)


class EvaluationError(ValueError):
    pass


def _decode_json(value, default=None):
    """Decode a JSON string from the database, returning default on failure."""
    if value is None:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def parse_predictions(data: bytes, filename: str) -> list[dict]:
    """Parse predictions from CSV or JSON/JSONL file."""
    name = (filename or "predictions").lower()
    rows: list[dict] = []
    if name.endswith(".jsonl") or name.endswith(".json"):
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise EvaluationError("The predictions file must be UTF-8 text.") from exc
        stripped = text.strip()
        if name.endswith(".json") and stripped.startswith("["):
            try:
                rows = json.loads(stripped)
            except ValueError as exc:
                raise EvaluationError("The predictions JSON is not valid.") from exc
        else:
            for line_number, line in enumerate(text.splitlines(), start=1):
                if not line.strip():
                    continue
                try:
                    rows.append(json.loads(line))
                except ValueError as exc:
                    raise EvaluationError(
                        f"Line {line_number} of the predictions file is not valid JSON."
                    ) from exc
    elif name.endswith(".csv"):
        frame, _ = loader.read_csv_bytes(data)
        rows = frame.to_dict(orient="records")
    else:
        raise EvaluationError("Predictions must be a .csv or .jsonl file.")

    if not rows:
        raise EvaluationError("The predictions file has no rows.")
    cleaned = []
    for index, row in enumerate(rows, start=1):
        if not isinstance(row, dict):
            raise EvaluationError(f"Row {index} is not an object.")
        item = {str(key).strip().lower(): value for key, value in row.items()}
        if missing := [key for key in ("id", "gold", "pred") if key not in item]:
            raise EvaluationError(
                f"Row {index} is missing: {', '.join(missing)}. "
                "Every row needs id, gold and pred."
            )
        cleaned.append(
            {
                "id": str(item["id"]).strip(),
                "text": str(item.get("text", "")),
                "gold": str(item["gold"]).strip().lower(),
                "pred": str(item["pred"]).strip().lower(),
            }
        )
    return cleaned


def _test_frame(version: dict) -> pd.DataFrame:
    """Return the test DataFrame for a dataset version."""
    frame = dataset_service.test_split(version)
    if not {"id", "text", "label"} <= set(frame.columns):
        raise EvaluationError("The test split file is missing required columns.")
    return frame


def import_predictions(
    experiment_id: str,
    *,
    model_kind: str,
    data: bytes,
    filename: str,
    prompt_template: str | None = None,
    decoding: dict | None = None,
    model_version: str | None = None,
) -> dict:
    """Import and evaluate predictions against the frozen test split."""
    ensure_dirs()
    if model_kind not in ("base", "lora"):
        raise EvaluationError("Model kind must be 'base' or 'lora'.")
    experiment = experiment_service.get_experiment(experiment_id)
    if not experiment:
        raise EvaluationError("Experiment not found.")
    version = experiment["dataset_version"]
    if not version or not version.get("split"):
        raise EvaluationError("The experiment dataset has no test split.")
    if model_kind == "lora" and not experiment.get("adapter"):
        raise EvaluationError(
            "Import the LoRA adapter before you evaluate the fine-tuned model."
        )

    test = _test_frame(version)
    predictions = parse_predictions(data, filename)

    expected = {
        str(row["id"]): str(row["label"]).strip().lower() for _, row in test.iterrows()
    }
    seen: dict[str, dict] = {}
    for item in predictions:
        if item["id"] in seen:
            raise EvaluationError(
                f"Prediction id '{item['id']}' appears more than once."
            )
        seen[item["id"]] = item

    missing = sorted(set(expected) - set(seen))
    extra = sorted(set(seen) - set(expected))
    if missing or extra:
        raise EvaluationError(
            "The predictions do not match the frozen test split. "
            f"{len(missing)} test row(s) have no prediction and {len(extra)} rows are unknown. "
            "Use the test split from this experiment."
        )
    for item in seen.values():
        if item["gold"] != expected[item["id"]]:
            raise EvaluationError(
                f"Prediction id '{item['id']}' has gold label '{item['gold']}', "
                f"but the test split says '{expected[item['id']]}'."
            )
        if item["pred"] not in LABELS:
            raise EvaluationError(
                f"Prediction id '{item['id']}' has an invalid label '{item['pred']}'."
            )

    ordered = sorted(seen.values(), key=lambda row: row["id"])
    gold = [item["gold"] for item in ordered]
    predicted = [item["pred"] for item in ordered]
    metrics = compute_metrics(gold, predicted)

    text_by_id = {str(row["id"]): str(row["text"]) for _, row in test.iterrows()}
    errors = [
        {
            "id": item["id"],
            "text": text_by_id.get(item["id"], item["text"])[:400],
            "gold": item["gold"],
            "pred": item["pred"],
        }
        for item in ordered
        if item["gold"] != item["pred"]
    ]
    correct = [
        {
            "id": item["id"],
            "text": text_by_id.get(item["id"], item["text"])[:400],
            "gold": item["gold"],
            "pred": item["pred"],
        }
        for item in ordered
        if item["gold"] == item["pred"]
    ]
    metrics["errors"] = errors[:25]
    metrics["error_count"] = len(errors)
    metrics["samples"] = correct[:10]
    metrics["confusion_rows"] = confusion_rows(metrics["confusion_matrix"])

    evaluation_id = new_id("eval")
    folder = ARTIFACT_DIR / "evaluations" / evaluation_id
    folder.mkdir(parents=True, exist_ok=True)
    predictions_path = folder / "predictions.csv"
    with open(predictions_path, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "text", "gold", "pred"])
        writer.writeheader()
        for item in ordered:
            writer.writerow(
                {**item, "text": text_by_id.get(item["id"], item["text"])[:2000]}
            )

    if model_kind == "base":
        default_version = (
            f"{experiment['model_id']}@{experiment.get('model_revision') or 'main'}"
        )
    else:
        default_version = f"adapter:{experiment['adapter']['checksum'][:12]}"
    provenance = {
        "dataset_name": experiment["dataset_name"],
        "dataset_version_id": version["id"],
        "dataset_version": version["version"],
        "dataset_checksum": version["checksum"],
        "split_id": version["split"]["split_id"],
        "test_checksum": version["split"]["test_checksum"],
        "test_rows": int(len(test)),
        "model_id": experiment["model_id"],
        "model_kind": model_kind,
        "model_version": model_version or default_version,
        "prompt_template": prompt_template or PROMPT_TEMPLATE,
        "decoding": decoding or DECODING_DEFAULTS,
        "evaluated_at": now_iso(),
        "source": "imported predictions",
    }
    metrics["provenance"] = provenance

    created = now_iso()
    with transaction() as conn:
        conn.execute(
            "INSERT INTO evaluations (id, experiment_id, split_id, model_kind, model_version,"
            " dataset_version_id, predictions_path, prompt_template, decoding_json, metrics_json,"
            " created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (
                evaluation_id,
                experiment_id,
                version["split"]["split_id"],
                model_kind,
                provenance["model_version"],
                version["id"],
                str(predictions_path),
                provenance["prompt_template"],
                json.dumps(provenance["decoding"], default=str),
                json.dumps(metrics, default=str),
                created,
            ),
        )
    experiment_service.mark_status(experiment_id, "evaluated")
    log_activity(
        "evaluation",
        f"{'Fine-tuned' if model_kind == 'lora' else 'Base'} model evaluated: "
        f"macro F1 {metrics['macro_f1']:.3f} on {metrics['rows']} test rows.",
        experiment_id,
    )
    return get_evaluation(evaluation_id)


def get_evaluation(evaluation_id: str) -> dict | None:
    """Retrieve an evaluation with decoded metrics and decoding JSON."""
    row = query_one("SELECT * FROM evaluations WHERE id = ?", (evaluation_id,))
    if not row:
        return None
    evaluation = dict(row)
    evaluation["metrics"] = _decode_json(evaluation.pop("metrics_json"), {})
    evaluation["decoding"] = _decode_json(evaluation.pop("decoding_json"), {})
    return evaluation


def list_evaluations(experiment_id: str) -> list[dict]:
    """List all evaluations for an experiment."""
    rows = query(
        "SELECT id FROM evaluations WHERE experiment_id = ? ORDER BY created_at DESC",
        (experiment_id,),
    )
    return [item for item in (get_evaluation(row["id"]) for row in rows) if item]


def latest_by_kind(experiment_id: str) -> dict:
    """Get the latest evaluation for each model kind (base and lora)."""
    result = {}
    for kind in ("base", "lora"):
        row = query_one(
            "SELECT id FROM evaluations WHERE experiment_id = ? AND model_kind = ?"
            " ORDER BY created_at DESC LIMIT 1",
            (experiment_id, kind),
        )
        result[kind] = get_evaluation(row["id"]) if row else None
    return result


def compare(experiment_id: str) -> dict:
    """Compare base vs fine-tuned model evaluations for an experiment."""
    experiment = experiment_service.get_experiment(experiment_id)
    if not experiment:
        raise EvaluationError("Experiment not found.")
    latest = latest_by_kind(experiment_id)
    missing = [kind for kind, value in latest.items() if value is None]
    if missing:
        return {
            "ready": False,
            "missing": missing,
            "base": latest["base"],
            "tuned": latest["lora"],
        }
    base = latest["base"]
    tuned = latest["lora"]
    if base["split_id"] != tuned["split_id"]:
        raise EvaluationError(
            "The two evaluations use different test splits, so a comparison is not valid."
        )
    if base["metrics"].get("provenance", {}).get("test_checksum") != tuned[
        "metrics"
    ].get("provenance", {}).get("test_checksum"):
        raise EvaluationError(
            "The test set checksums differ. Re-run both evaluations on the same split."
        )

    comparison = compare_metrics(base["metrics"], tuned["metrics"])
    per_class = {}
    for label in LABELS:
        base_class = base["metrics"]["per_class"].get(label, {})
        tuned_class = tuned["metrics"]["per_class"].get(label, {})
        per_class[label] = {
            "base_f1": base_class.get("f1"),
            "tuned_f1": tuned_class.get("f1"),
            "delta_f1": round(
                float(tuned_class.get("f1", 0)) - float(base_class.get("f1", 0)), 4
            ),
            "support": tuned_class.get("support"),
        }

    provenance = {
        "split_id": base["split_id"],
        "test_checksum": base["metrics"]["provenance"]["test_checksum"],
        "test_rows": base["metrics"]["rows"],
        "dataset_version_id": base["dataset_version_id"],
        "base_model": base["model_version"],
        "tuned_model": tuned["model_version"],
        "prompt_identical": base["prompt_template"] == tuned["prompt_template"],
        "decoding_identical": base["decoding"] == tuned["decoding"],
    }
    return {
        "ready": True,
        "direction": comparison["direction"],
        "delta": comparison["delta"],
        "base": base,
        "tuned": tuned,
        "per_class": per_class,
        "provenance": provenance,
    }
