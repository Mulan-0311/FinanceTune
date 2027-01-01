"""Training result import: logs, metrics and adapter artifacts."""

from __future__ import annotations

import csv
import io
import json
import shutil
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

from src.data import loader
from src.db import log_activity, new_id, now_iso, query, query_one, transaction
from src.services import experiments as experiment_service
from src.utils.config import ARTIFACT_DIR, STALE_IMPORT_HOURS, ensure_dirs


class TrainingImportError(ValueError):
    pass


LOG_COLUMNS = ("step", "epoch", "train_loss", "validation_loss", "learning_rate")


def _check_name(filename: str, extensions: tuple[str, ...]) -> None:
    """Validate that the filename is safe and has the correct extension."""
    name = (filename or "").strip()
    if not name or name.startswith(".") or "/" in name or "\\" in name or ".." in name:
        raise TrainingImportError("The file name is not allowed.")
    if Path(name).suffix.lower() not in extensions:
        raise TrainingImportError(f"Expected a {extensions[0]} file.")


def _parse_log(data: bytes, filename: str) -> list[dict]:
    """Parse a training log CSV file into a list of metric dictionaries."""
    _check_name(filename, (".csv",))
    frame, _ = loader.read_csv_bytes(data)
    columns = {str(column).strip().lower(): column for column in frame.columns}
    if "step" not in columns:
        raise TrainingImportError("The log file needs a 'step' column.")
    rows = []
    for _, row in frame.iterrows():
        item = {}
        try:
            item["step"] = int(float(str(row[columns["step"]]).strip()))
        except ValueError as exc:
            raise TrainingImportError("Every log row needs a numeric step.") from exc
        item["epoch"] = _to_float(row.get(columns.get("epoch", "")))
        item["train_loss"] = _to_float(row.get(columns.get("train_loss", "")))
        item["validation_loss"] = _to_float(row.get(columns.get("validation_loss", "")))
        item["learning_rate"] = _to_float(row.get(columns.get("learning_rate", "")))
        if (
            item["train_loss"] is None
            and item["validation_loss"] is None
            and item["learning_rate"] is None
        ):
            raise TrainingImportError(
                "The log needs at least one of train_loss, validation_loss or learning_rate."
            )
        rows.append(item)
    if not rows:
        raise TrainingImportError("The log file has no rows.")
    return rows


def _to_float(value) -> float | None:
    """Convert a value to float, returning None for invalid values."""
    try:
        text = str(value).strip()
        if text in ("", "nan", "None"):
            return None
        return float(text)
    except (TypeError, ValueError):
        return None


def _safe_extract_adapter(data: bytes, filename: str, target: Path) -> dict:
    """Safely extract a LoRA adapter zip archive to the target directory."""
    _check_name(filename, (".zip",))
    try:
        archive = zipfile.ZipFile(io.BytesIO(data))
    except zipfile.BadZipFile as exc:
        raise TrainingImportError(
            "The adapter file is not a valid zip archive."
        ) from exc

    names = archive.namelist()
    for name in names:
        if name.startswith("/") or ".." in Path(name).parts:
            raise TrainingImportError("The adapter archive contains an unsafe path.")
    if "adapter_config.json" not in names:
        raise TrainingImportError("The adapter archive needs adapter_config.json.")
    weights = [
        name
        for name in names
        if name.endswith(("adapter_model.safetensors", "adapter_model.bin"))
    ]
    if not weights:
        raise TrainingImportError(
            "The adapter archive needs adapter_model.safetensors or adapter_model.bin."
        )

    target.mkdir(parents=True, exist_ok=True)
    for name in names:
        if name.endswith("/"):
            continue
        destination = (target / name).resolve()
        if (
            target.resolve() not in destination.parents
            and destination != target.resolve()
        ):
            raise TrainingImportError("The adapter archive contains an unsafe path.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with archive.open(name) as source, open(destination, "wb") as out:
            shutil.copyfileobj(source, out)

    try:
        config = json.loads(
            (target / "adapter_config.json").read_text(encoding="utf-8")
        )
    except (OSError, ValueError) as exc:
        raise TrainingImportError("adapter_config.json is not valid JSON.") from exc
    return {"config": config, "weights": weights[0]}


def import_results(
    experiment_id: str,
    *,
    log_file: tuple[str, bytes] | None = None,
    adapter_file: tuple[str, bytes] | None = None,
    metrics_file: tuple[str, bytes] | None = None,
    environment: str = "Google Colab",
    status: str = "completed",
    notes: str = "",
) -> dict:
    """Import training results (logs, adapter, metrics) from an external run."""
    ensure_dirs()
    experiment = experiment_service.get_experiment(experiment_id)
    if not experiment:
        raise TrainingImportError("Experiment not found.")
    if status not in ("completed", "failed", "unknown"):
        raise TrainingImportError("Status must be completed, failed or unknown.")
    if not log_file and not adapter_file and not metrics_file:
        raise TrainingImportError("Add at least one file to import.")

    metrics = _parse_log(log_file[1], log_file[0]) if log_file else []
    job_id = new_id("job")
    imported_at = now_iso()
    artifacts: list[dict] = []

    with transaction() as conn:
        conn.execute(
            "INSERT INTO training_jobs (id, experiment_id, environment, status, source,"
            " started_at, completed_at, imported_at, notes) VALUES (?,?,?,?,?,?,?,?,?)",
            (
                job_id,
                experiment_id,
                environment,
                status,
                "imported",
                None,
                imported_at if status == "completed" else None,
                imported_at,
                (notes or "")[:2000],
            ),
        )
        for metric in metrics:
            conn.execute(
                "INSERT INTO training_metrics (id, job_id, step, epoch, train_loss,"
                " validation_loss, learning_rate) VALUES (?,?,?,?,?,?,?)",
                (
                    new_id("met"),
                    job_id,
                    metric["step"],
                    metric["epoch"],
                    metric["train_loss"],
                    metric["validation_loss"],
                    metric["learning_rate"],
                ),
            )

    if adapter_file:
        target = ARTIFACT_DIR / "adapters" / experiment_id
        filename, data = adapter_file
        info = _safe_extract_adapter(data, filename, target)
        checksum = loader.checksum_bytes(data)
        archive_path = target / "adapter_upload.zip"
        archive_path.write_bytes(data)
        artifact_id = new_id("art")
        with transaction() as conn:
            conn.execute(
                "INSERT INTO model_artifacts (id, experiment_id, artifact_type, artifact_path,"
                " checksum, created_at) VALUES (?,?,?,?,?,?)",
                (
                    artifact_id,
                    experiment_id,
                    "lora_adapter",
                    str(target),
                    checksum,
                    now_iso(),
                ),
            )
        artifacts.append(
            {
                "id": artifact_id,
                "type": "lora_adapter",
                "path": str(target),
                "checksum": checksum,
                "base_model": info["config"].get("base_model_name_or_path"),
                "rank": info["config"].get("r"),
                "alpha": info["config"].get("lora_alpha"),
            }
        )

    if metrics_file:
        filename, data = metrics_file
        _check_name(filename, (".json",))
        try:
            json.loads(data.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise TrainingImportError("The metrics file must be valid JSON.") from exc
        target = ARTIFACT_DIR / "logs" / experiment_id
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"{job_id}_metrics.json"
        path.write_bytes(data)
        with transaction() as conn:
            conn.execute(
                "INSERT INTO model_artifacts (id, experiment_id, artifact_type, artifact_path,"
                " checksum, created_at) VALUES (?,?,?,?,?,?)",
                (
                    new_id("art"),
                    experiment_id,
                    "metrics_report",
                    str(path),
                    loader.checksum_bytes(data),
                    now_iso(),
                ),
            )

    if log_file:
        filename, data = log_file
        target = ARTIFACT_DIR / "logs" / experiment_id
        target.mkdir(parents=True, exist_ok=True)
        path = target / f"{job_id}_{Path(filename).name}"
        path.write_bytes(data)

    if status == "completed":
        experiment_service.mark_status(experiment_id, "training_imported")

    log_activity(
        "training",
        f"Training results imported ({len(metrics)} log rows, {len(artifacts)} adapter).",
        experiment_id,
    )
    return get_status(job_id)


def get_status(job_id: str) -> dict | None:
    """Retrieve a training job with its metrics and display status."""
    row = query_one("SELECT * FROM training_jobs WHERE id = ?", (job_id,))
    if not row:
        return None
    job = dict(row)
    metrics = query(
        "SELECT step, epoch, train_loss, validation_loss, learning_rate FROM training_metrics"
        " WHERE job_id = ? ORDER BY step ASC",
        (job_id,),
    )
    job["metrics"] = [dict(item) for item in metrics]
    job["imported_at_display"] = job["imported_at"]
    job["stale"] = False
    job["display_status"] = "Imported"
    if job["status"] == "failed":
        job["display_status"] = "Failed"
    elif job["status"] == "unknown":
        job["display_status"] = "Unknown"
    else:
        try:
            imported = datetime.fromisoformat(job["imported_at"])
            if imported.tzinfo is None:
                imported = imported.replace(tzinfo=timezone.utc)
            stale_after = timedelta(hours=STALE_IMPORT_HOURS)
            job["stale"] = datetime.now(timezone.utc) - imported > stale_after
        except ValueError:
            job["imported_at_display"] = job["imported_at"]
        job["display_status"] = "Imported" if not job["stale"] else "Stale import"
    job["has_live_integration"] = False
    job["source_label"] = "External run, imported by the user"
    return job


def latest_job(experiment_id: str) -> dict | None:
    """Get the latest training job for an experiment."""
    row = query_one(
        "SELECT id FROM training_jobs WHERE experiment_id = ? ORDER BY imported_at DESC LIMIT 1",
        (experiment_id,),
    )
    return get_status(row["id"]) if row else None


def job_metrics_csv(job: dict) -> bytes:
    """Generate a CSV export of training job metrics."""
    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(LOG_COLUMNS))
    writer.writeheader()
    for metric in job.get("metrics", []):
        writer.writerow({key: metric.get(key) for key in LOG_COLUMNS})
    return buffer.getvalue().encode("utf-8")

    def _validate_lora_config(self, config: dict) -> None:
        """Validate LoRA configuration has all required keys."""
        required = {
            "mode",
            "rank",
            "alpha",
            "dropout",
            "learning_rate",
            "epochs",
            "batch_size",
            "gradient_accumulation",
            "max_sequence_length",
            "seed",
            "target_modules",
        }
        if not required.issubset(config.keys()):
            raise ValueError("Missing required LoRA config keys")
