"""Experiment creation, LoRA validation and reproducible training exports."""

from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import yaml

from src.data import loader
from src.db import log_activity, new_id, now_iso, query, query_one, transaction
from src.services import datasets as dataset_service
from src.utils.config import (
    ARTIFACT_DIR,
    DECODING_DEFAULTS,
    DEFAULT_MODEL_ID,
    DEFAULT_SPLIT,
    LORA_BOUNDS,
    LORA_DEFAULTS,
    MODEL_REGISTRY,
    PROMPT_TEMPLATE,
    ensure_dirs,
    model_entry,
)


class ExperimentError(ValueError):
    pass


def _decode_json(value, default=None):
    """Decode a JSON string from the database, returning default on failure."""
    if value is None:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def validate_lora_config(config: dict) -> dict:
    """Check bounds and incompatible combinations. Returns a clean config."""
    merged = {**LORA_DEFAULTS, **(config or {})}
    merged["mode"] = str(merged.get("mode") or "lora").lower()
    if merged["mode"] not in ("lora", "qlora"):
        raise ExperimentError("The training mode must be 'lora' or 'qlora'.")

    clean: dict = {"mode": merged["mode"]}
    for field, (low, high) in LORA_BOUNDS.items():
        raw = merged.get(field)
        if raw is None or raw == "":
            raise ExperimentError(f"The field '{field}' is required.")
        try:
            value = float(raw) if field in ("dropout", "learning_rate") else int(raw)
        except (TypeError, ValueError) as exc:
            raise ExperimentError(f"The field '{field}' must be a number.") from exc
        if field == "learning_rate":
            if not low <= value <= high:
                raise ExperimentError(
                    f"The learning rate must be between {low:g} and {high:g}."
                )
        elif field == "dropout":
            if not low <= value <= high:
                raise ExperimentError(f"Dropout must be between {low} and {high}.")
        elif not low <= value <= high:
            raise ExperimentError(f"'{field}' must be between {low} and {high}.")
        clean[field] = value

    if clean["alpha"] < clean["rank"]:
        clean["warnings"] = ["Alpha is smaller than the LoRA rank. Check this choice."]
    modules = merged.get("target_modules") or LORA_DEFAULTS["target_modules"]
    if isinstance(modules, str):
        modules = [part.strip() for part in modules.split(",") if part.strip()]
    if not modules:
        raise ExperimentError("Select at least one LoRA target module.")
    clean["target_modules"] = list(dict.fromkeys(modules))
    return clean


def create_experiment(
    *,
    dataset_version_id: str,
    model_id: str = DEFAULT_MODEL_ID,
    lora_config: dict | None = None,
    owner_id: str = "local",
) -> dict:
    """Create a new training experiment with LoRA configuration."""
    ensure_dirs()
    version = dataset_service.get_version(dataset_version_id)
    if not version:
        raise ExperimentError("Dataset version not found.")
    if not version.get("split"):
        raise ExperimentError(
            "Preprocess the dataset version before you create an experiment."
        )

    model = model_entry(model_id)
    if not model:
        raise ExperimentError(f"The model '{model_id}' is not supported.")

    clean = validate_lora_config(lora_config or {})
    experiment_id = new_id("exp")
    now = now_iso()

    with transaction() as conn:
        conn.execute(
            "INSERT INTO experiments (id, owner_id, dataset_version_id, model_id, model_revision,"
            " status, created_at, updated_at) VALUES (?,?,?,?,?,?,?,?)",
            (
                experiment_id,
                owner_id,
                dataset_version_id,
                model_id,
                model.get("revision", "main"),
                "configured",
                now,
                now,
            ),
        )
        conn.execute(
            "INSERT INTO lora_configs (id, experiment_id, mode, rank, alpha, dropout,"
            " learning_rate, epochs, batch_size, gradient_accumulation, max_sequence_length,"
            " seed, target_modules_json, created_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (
                new_id("lora"),
                experiment_id,
                clean["mode"],
                clean["rank"],
                clean["alpha"],
                clean["dropout"],
                clean["learning_rate"],
                clean["epochs"],
                clean["batch_size"],
                clean["gradient_accumulation"],
                clean["max_sequence_length"],
                clean["seed"],
                json.dumps(clean["target_modules"]),
                now,
            ),
        )
    log_activity(
        "experiment", f"Experiment created for {model['name']}.", experiment_id
    )
    return get_experiment(experiment_id)


def update_lora_config(experiment_id: str, config: dict) -> dict:
    """Update the LoRA configuration for an experiment."""
    experiment = get_experiment(experiment_id)
    if not experiment:
        raise ExperimentError("Experiment not found.")
    if experiment.get("training_job"):
        raise ExperimentError("This experiment already has imported training results.")
    clean = validate_lora_config({**experiment["lora"], **config})
    with transaction() as conn:
        conn.execute(
            "UPDATE lora_configs SET mode=?, rank=?, alpha=?, dropout=?, learning_rate=?,"
            " epochs=?, batch_size=?, gradient_accumulation=?, max_sequence_length=?, seed=?,"
            " target_modules_json=?, created_at=? WHERE experiment_id=?",
            (
                clean["mode"],
                clean["rank"],
                clean["alpha"],
                clean["dropout"],
                clean["learning_rate"],
                clean["epochs"],
                clean["batch_size"],
                clean["gradient_accumulation"],
                clean["max_sequence_length"],
                clean["seed"],
                json.dumps(clean["target_modules"]),
                now_iso(),
                experiment_id,
            ),
        )
        conn.execute(
            "UPDATE experiments SET updated_at=? WHERE id=?", (now_iso(), experiment_id)
        )
    log_activity("experiment", "LoRA configuration updated.", experiment_id)
    return get_experiment(experiment_id)


def get_experiment(experiment_id: str) -> dict | None:
    """Retrieve an experiment with all related data (dataset, LoRA config, jobs, artifacts)."""
    row = query_one("SELECT * FROM experiments WHERE id = ?", (experiment_id,))
    if not row:
        return None
    experiment = dict(row)
    version = dataset_service.get_version(experiment["dataset_version_id"])
    experiment["dataset_version"] = version
    experiment["dataset_name"] = version["dataset_name"] if version else "unknown"
    experiment["model"] = model_entry(experiment["model_id"]) or {
        "id": experiment["model_id"],
        "name": experiment["model_id"],
    }

    lora_row = query_one(
        "SELECT * FROM lora_configs WHERE experiment_id = ?", (experiment_id,)
    )
    if lora_row:
        lora = dict(lora_row)
        lora["target_modules"] = _decode_json(lora.pop("target_modules_json"), [])
        experiment["lora"] = lora
    else:
        experiment["lora"] = None

    job_row = query_one(
        "SELECT * FROM training_jobs WHERE experiment_id = ? ORDER BY imported_at DESC LIMIT 1",
        (experiment_id,),
    )
    experiment["training_job"] = dict(job_row) if job_row else None
    artifacts = query(
        "SELECT * FROM model_artifacts WHERE experiment_id = ? ORDER BY created_at DESC",
        (experiment_id,),
    )
    experiment["artifacts"] = [dict(item) for item in artifacts]
    experiment["adapter"] = next(
        (
            item
            for item in experiment["artifacts"]
            if item["artifact_type"] == "lora_adapter"
        ),
        None,
    )
    evaluations = query(
        "SELECT id, model_kind, created_at FROM evaluations WHERE experiment_id = ?"
        " ORDER BY created_at DESC",
        (experiment_id,),
    )
    experiment["evaluations"] = [dict(item) for item in evaluations]
    return experiment


def list_experiments() -> list[dict]:
    """List all experiments with their full details."""
    rows = query("SELECT id FROM experiments ORDER BY created_at DESC")
    return [item for item in (get_experiment(row["id"]) for row in rows) if item]


def training_config(experiment: dict) -> dict:
    """Build the complete training configuration dictionary for an experiment."""
    if not experiment.get("lora"):
        raise ExperimentError("This experiment has no LoRA configuration.")
    version = experiment["dataset_version"]
    split = version["split"]
    return {
        "experiment": {
            "id": experiment["id"],
            "created_at": experiment["created_at"],
            "dataset_name": experiment["dataset_name"],
            "dataset_version_id": version["id"],
            "dataset_version": version["version"],
            "dataset_checksum": version["checksum"],
            "split_id": split["split_id"],
            "test_checksum": split["test_checksum"],
        },
        "dataset": {
            "name": experiment["dataset_name"],
            "text_column": "text",
            "label_column": "label",
            "labels": version["schema"].get("labels", {}),
            "splits": {
                "train": "splits/train.csv",
                "validation": "splits/validation.csv",
                "test": "splits/test.csv",
            },
            "split_counts": split["counts"],
            "seed": split["seed"],
        },
        "model": {
            "id": experiment["model_id"],
            "revision": experiment.get("model_revision") or "main",
            "quantization": (
                "4bit-nf4" if experiment["lora"]["mode"] == "qlora" else "none"
            ),
        },
        "lora": {
            key: experiment["lora"][key]
            for key in (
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
            )
        },
        "prompt": {
            "template": PROMPT_TEMPLATE,
            "decoding": DECODING_DEFAULTS,
        },
        "reproducibility": {
            "python": "3.10+",
            "core_packages": {
                "torch": "2.4.1",
                "transformers": "4.46.3",
                "peft": "0.13.2",
                "accelerate": "1.1.1",
                "bitsandbytes": "0.44.1 (QLoRA only)",
            },
        },
    }


def write_config_files(experiment: dict) -> dict:
    """Write config.yaml and training_config.json files for an experiment."""
    config = training_config(experiment)
    folder = ARTIFACT_DIR / "packages" / experiment["id"]
    folder.mkdir(parents=True, exist_ok=True)
    yaml_path = folder / "training_config.yaml"
    yaml_path.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    json_path = folder / "training_config.json"
    json_path.write_text(json.dumps(config, indent=2), encoding="utf-8")
    return {"yaml": yaml_path, "json": json_path, "config": config}


def notebook_bytes(experiment: dict) -> bytes:
    """Build a self-contained Colab notebook for this experiment as bytes."""
    from src.training.notebook import build_notebook

    config = training_config(experiment)
    notebook = build_notebook(config, experiment["id"])
    return json.dumps(notebook, indent=1).encode("utf-8")


def package_bytes(experiment: dict) -> bytes:
    """Create a zip package with config, dataset splits, training scripts and instructions."""
    from src.training.notebook import build_notebook

    config = training_config(experiment)
    version = experiment["dataset_version"]
    split = version["split"]
    folder = ARTIFACT_DIR / "packages" / experiment["id"]
    folder.mkdir(parents=True, exist_ok=True)
    yaml_text = yaml.safe_dump(config, sort_keys=False)

    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("training_config.yaml", yaml_text)
        archive.writestr("training_config.json", json.dumps(config, indent=2))
        archive.writestr("README.txt", _package_readme(experiment, config))
        for name in ("train", "validation", "test"):
            source = Path(
                split["files"][
                    {"validation": "validation", "train": "train", "test": "test"}[name]
                ]
            )
            if not source.exists():
                raise ExperimentError(f"The split file for {name} is missing.")
            archive.write(source, f"splits/{name}.csv")
        archive.writestr(
            "notebook.ipynb",
            json.dumps(build_notebook(config, experiment["id"]), indent=1),
        )
        for script in (
            "train_lora.py",
            "evaluate_model.py",
            "ft_common.py",
            "smoke_check.py",
        ):
            path = Path(__file__).resolve().parents[2] / "training" / script
            if path.exists():
                archive.write(path, script)
    return buffer.getvalue()


def _package_readme(experiment: dict, config: dict) -> str:
    counts = config["dataset"]["split_counts"]
    return (
        "FinanceTune training package\n"
        "============================\n\n"
        f"Experiment: {experiment['id']}\n"
        f"Base model: {experiment['model_id']}\n"
        f"Dataset: {experiment['dataset_name']} (version {experiment['dataset_version']['version']})\n"
        f"Rows: train {counts['train']}, validation {counts['validation']}, test {counts['test']}\n"
        f"Test split checksum: {config['experiment']['test_checksum']}\n\n"
        "Contents\n"
        "--------\n"
        "training_config.yaml   all LoRA and training settings\n"
        "splits/*.csv           frozen train, validation and test rows\n"
        "train_lora.py          LoRA/QLoRA training script\n"
        "evaluate_model.py      base or adapter evaluation script\n"
        "smoke_check.py         CPU check of tokenization, padding and parsing\n"
        "notebook.ipynb         the same steps in a Colab notebook\n\n"
        "Run order\n"
        "---------\n"
        "1. In Colab: pip install -r requirements-ml.txt (from the repository).\n"
        "2. Unzip this package into /content/financetune_package.\n"
        "3. Run smoke_check.py. It needs no GPU and takes a few seconds.\n"
        "4. Run train_lora.py. It writes adapter files, training_log.csv,\n"
        "   and test_predictions.jsonl for the fine-tuned model.\n"
        "5. Run evaluate_model.py --model base to get base_test_predictions.jsonl.\n"
        "6. Import both prediction files in FinanceTune under Evaluation.\n\n"
        "The test split must not be used for training or tuning.\n"
    )


def mark_status(experiment_id: str, status: str) -> None:
    """Update the status of an experiment."""
    with transaction() as conn:
        conn.execute(
            "UPDATE experiments SET status=?, updated_at=? WHERE id=?",
            (status, now_iso(), experiment_id),
        )


def model_catalogue() -> list[dict]:
    """Return the list of supported models for training."""
    return MODEL_REGISTRY


def download_paths(experiment: dict) -> dict:
    """Generate and return paths for config, notebook, and package files."""
    written = write_config_files(experiment)
    notebook_path = written["yaml"].parent / f"{experiment['id']}.ipynb"
    notebook_path.write_bytes(notebook_bytes(experiment))
    package_path = written["yaml"].parent / f"{experiment['id']}_package.zip"
    package_path.write_bytes(package_bytes(experiment))
    return {
        "config": written["yaml"],
        "notebook": notebook_path,
        "package": package_path,
    }


def defaults_for(experiment: dict | None = None) -> dict:
    """Get default LoRA configuration, optionally from an existing experiment."""
    if experiment and experiment.get("lora"):
        return {
            key: experiment["lora"][key]
            for key in LORA_DEFAULTS
            if key in experiment["lora"]
        }
    return dict(LORA_DEFAULTS, seed=DEFAULT_SPLIT["seed"])


def prompt_and_decoding() -> dict:
    """Return the default prompt template and decoding settings."""
    return {"template": PROMPT_TEMPLATE, "decoding": DECODING_DEFAULTS}


def unused_split_check(version: dict) -> list[str]:
    """Return split warnings for display in the UI."""
    split = (version or {}).get("split") or {}
    return list(split.get("warnings", []))
