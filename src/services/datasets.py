"""Dataset records, validation, preview, preprocessing and split persistence."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from src.data import loader
from src.data import preprocess as prep
from src.db import log_activity, new_id, now_iso, query, query_one, transaction
from src.utils.config import (
    ARTIFACT_DIR,
    DEFAULT_SPLIT,
    LABELS,
    SAMPLE_DATASET_INFO,
    SAMPLE_DATASET_PATH,
    ensure_dirs,
)


class DatasetServiceError(ValueError):
    pass


def _decode_json(value, default=None):
    """Decode a JSON string from the database, returning default on failure."""
    if value is None:
        return default
    try:
        return json.loads(value)
    except (TypeError, ValueError):
        return default


def inspect_csv(
    data: bytes,
    *,
    filename: str | None = None,
    text_column: str | None = None,
    label_column: str | None = None,
    label_map: dict | None = None,
) -> dict:
    """Inspect a CSV file and return a validation report."""
    frame, encoding = loader.read_csv_bytes(data)
    report = loader.validate_frame(frame, text_column, label_column, label_map)
    report["encoding"] = encoding
    report["filename"] = filename
    report["text_column"] = text_column
    report["label_column"] = label_column

    numeric = (
        set(frame[label_column].astype(str).str.strip()) if label_column else set()
    )
    if label_column and numeric and numeric <= {"0", "1", "2"}:
        report["warnings"].append(
            "Numeric labels were mapped with the Financial PhraseBank convention "
            "(0=negative, 1=neutral, 2=positive). Check this mapping before training."
        )
    if report["unmapped_labels"]:
        report["label_mapping_suggestion"] = {
            value: (
                "negative"
                if "neg" in value.lower()
                else "positive" if "pos" in value.lower() else "neutral"
            )
            for value in report["unmapped_labels"]
        }
    return report


def save_dataset(
    *,
    name: str,
    data: bytes,
    filename: str,
    source: str = "upload",
    text_column: str,
    label_column: str,
    label_map: dict | None = None,
) -> dict:
    """Persist the original upload as dataset version 1."""
    ensure_dirs()
    clean_name = (name or "").strip()[:120] or Path(filename).stem
    if source == "upload":
        loader.check_filename(filename)
        loader.check_size(data)

    frame, encoding = loader.read_csv_bytes(data)
    report = loader.validate_frame(frame, text_column, label_column, label_map)
    report["encoding"] = encoding
    report["filename"] = filename
    report["text_column"] = text_column
    report["label_column"] = label_column
    if report["unmapped_labels"]:
        report["errors"].append(
            "Map or remove the unknown label values before training."
        )
    report["valid"] = not report["errors"]

    dataset_id = new_id("ds")
    version_id = new_id("dsv")
    target = ARTIFACT_DIR / "datasets" / version_id
    target.mkdir(parents=True, exist_ok=True)
    raw_path = target / "raw.csv"
    raw_path.write_bytes(data)
    checksum = loader.checksum_bytes(data)
    created = now_iso()

    with transaction() as conn:
        conn.execute(
            "INSERT INTO datasets (id, owner_id, name, source, created_at) VALUES (?,?,?,?,?)",
            (dataset_id, "local", clean_name, source, created),
        )
        conn.execute(
            "INSERT INTO dataset_versions (id, dataset_id, version, file_path, row_count, checksum,"
            " schema_json, preprocessing_json, split_json, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                version_id,
                dataset_id,
                1,
                str(raw_path),
                len(frame),
                checksum,
                json.dumps(report, default=str),
                json.dumps({"actions": [], "label_map": label_map or {}}),
                None,
                created,
            ),
        )
    log_activity(
        "dataset",
        f"Dataset '{clean_name}' saved with {len(frame)} rows.",
        dataset_id,
    )
    return {
        "dataset": get_dataset(dataset_id),
        "version": get_version(version_id),
    }


def create_sample_dataset() -> dict:
    existing = query_one(
        "SELECT d.id AS dataset_id, v.id AS version_id FROM datasets d"
        " JOIN dataset_versions v ON v.dataset_id = d.id"
        " WHERE d.source = 'sample' ORDER BY v.version DESC LIMIT 1"
    )
    if existing:
        return {
            "dataset": get_dataset(existing["dataset_id"]),
            "version": get_version(existing["version_id"]),
        }

    if not SAMPLE_DATASET_PATH.exists():
        raise DatasetServiceError(
            "The sample dataset is not installed. Upload a CSV file instead."
        )
    data = SAMPLE_DATASET_PATH.read_bytes()
    return save_dataset(
        name=SAMPLE_DATASET_INFO["name"],
        data=data,
        filename=SAMPLE_DATASET_PATH.name,
        source="sample",
        text_column="sentence",
        label_column="label",
    )


def get_dataset(dataset_id: str) -> dict | None:
    """Retrieve a dataset with all its versions."""
    row = query_one("SELECT * FROM datasets WHERE id = ?", (dataset_id,))
    if not row:
        return None
    versions = query(
        "SELECT id FROM dataset_versions WHERE dataset_id = ? ORDER BY version DESC",
        (dataset_id,),
    )
    dataset = dict(row)
    dataset["versions"] = [get_version(version["id"]) for version in versions]
    return dataset


def get_version(version_id: str) -> dict | None:
    """Retrieve a dataset version with decoded JSON fields."""
    row = query_one(
        "SELECT v.*, d.name AS dataset_name, d.source, d.created_at AS dataset_created_at"
        " FROM dataset_versions v JOIN datasets d ON d.id = v.dataset_id"
        " WHERE v.id = ?",
        (version_id,),
    )
    if not row:
        return None
    version = dict(row)
    version["schema"] = _decode_json(version.pop("schema_json"), {})
    version["preprocessing"] = _decode_json(version.pop("preprocessing_json"), {})
    version["split"] = _decode_json(version.pop("split_json"), None)
    version["processed"] = bool(version["split"])
    return version


def list_datasets() -> list[dict]:
    """List all datasets with their latest versions."""
    rows = query("SELECT id FROM datasets ORDER BY created_at DESC")
    datasets = []
    for row in rows:
        dataset = get_dataset(row["id"])
        if dataset:
            dataset["latest_version"] = (
                dataset["versions"][0] if dataset["versions"] else None
            )
            datasets.append(dataset)
    return datasets


def list_processed_versions() -> list[dict]:
    """List all dataset versions that have been preprocessed and split."""
    rows = query(
        "SELECT v.id FROM dataset_versions v JOIN datasets d ON d.id = v.dataset_id"
        " WHERE v.split_json IS NOT NULL ORDER BY v.created_at DESC"
    )
    versions = [get_version(row["id"]) for row in rows]
    return [version for version in versions if version]


def preview_version(version_id: str, limit: int = 20) -> list[dict]:
    """Return a preview of the dataset version rows."""
    version = get_version(version_id)
    if not version or not version["file_path"]:
        raise DatasetServiceError("This dataset version has no file.")
    frame = loader.read_csv_path(version["file_path"]).head(limit)
    return frame.fillna("").to_dict(orient="records")


def preprocess_version(
    version_id: str,
    *,
    text_column: str,
    label_column: str,
    label_map: dict | None = None,
    drop_duplicates: bool = True,
    normalize_whitespace: bool = False,
    train: float = DEFAULT_SPLIT["train"],
    validation: float = DEFAULT_SPLIT["validation"],
    test: float = DEFAULT_SPLIT["test"],
    seed: int = DEFAULT_SPLIT["seed"],
) -> dict:
    """Create a new, reproducible dataset version with train/validation/test splits."""
    ensure_dirs()
    source_version = get_version(version_id)
    if not source_version:
        raise DatasetServiceError("Dataset version not found.")
    frame = loader.read_csv_path(source_version["file_path"])
    if text_column not in frame.columns or label_column not in frame.columns:
        raise DatasetServiceError("The chosen columns are not in this dataset version.")

    working = pd.DataFrame(
        {
            "text": frame[text_column].astype(str),
            "label": frame[label_column].astype(str),
        }
    )
    actions: list[str] = []
    if normalize_whitespace:
        working["text"] = working["text"].map(prep.normalize_text)
        actions.append("Collapsed whitespace runs and stripped text ends.")

    working, clean_actions = prep.drop_missing_and_duplicates(
        working, "text", "label", drop_duplicates=drop_duplicates
    )
    actions.extend(clean_actions)

    mapped = working["label"].map(
        lambda value: loader.normalise_label(value, label_map)
    )
    unmapped = working.loc[mapped.isna(), "label"].unique().tolist()
    if unmapped:
        raise DatasetServiceError(
            "These label values have no mapping: "
            + ", ".join(sorted(map(str, unmapped)))
        )
    working["label"] = mapped
    if label_map:
        actions.append("Mapped label values with the chosen label map.")

    report = loader.validate_frame(working, "text", "label", label_map)
    if not report["valid"]:
        raise DatasetServiceError(" ".join(report["errors"]))
    if normalize_whitespace:
        working["text"] = working["text"].map(prep.normalize_text)
    working = working[working["text"].str.len() > 0].reset_index(drop=True)

    train_frame, val_frame, test_frame, split_meta = prep.split_frame(
        working,
        "label",
        train=train,
        validation=validation,
        test=test,
        seed=seed,
    )

    salt = source_version["checksum"] or source_version["id"]
    train_frame = prep.assign_ids(train_frame, "tr", salt)
    val_frame = prep.assign_ids(val_frame, "va", salt)
    test_frame = prep.assign_ids(test_frame, "te", salt)

    new_version_id = new_id("dsv")
    target = ARTIFACT_DIR / "datasets" / new_version_id
    splits_dir = target / "splits"
    splits_dir.mkdir(parents=True, exist_ok=True)
    processed_path = target / "processed.csv"
    working.to_csv(processed_path, index=False)
    paths = {
        "train": splits_dir / "train.csv",
        "validation": splits_dir / "validation.csv",
        "test": splits_dir / "test.csv",
    }
    train_frame.to_csv(paths["train"], index=False)
    val_frame.to_csv(paths["validation"], index=False)
    test_frame.to_csv(paths["test"], index=False)

    next_version = (
        int(
            query_one(
                "SELECT MAX(version) AS latest FROM dataset_versions WHERE dataset_id = ?",
                (source_version["dataset_id"],),
            )["latest"]
            or 0
        )
        + 1
    )

    split_id = f"{new_version_id}:split"
    split_meta.update(
        {
            "split_id": split_id,
            "label_distribution": {
                "train": loader.label_distribution(train_frame, "label", None),
                "validation": loader.label_distribution(val_frame, "label", None),
                "test": loader.label_distribution(test_frame, "label", None),
            },
            "files": {key: str(path) for key, path in paths.items()},
            "checksums": {
                key: loader.checksum_file(path) for key, path in paths.items()
            },
            "test_checksum": loader.checksum_file(paths["test"]),
            "source_version_id": source_version["id"],
            "test_rows": int(len(test_frame)),
            "labels": list(LABELS),
        }
    )
    preprocessing = {
        "actions": actions,
        "label_map": label_map or {},
        "text_column": text_column,
        "label_column": label_column,
        "normalize_whitespace": normalize_whitespace,
        "drop_duplicates": drop_duplicates,
        "created_at": now_iso(),
    }
    schema = {
        **source_version["schema"],
        "valid": True,
        "row_count": int(len(working)),
        "labels": loader.label_distribution(working, "label", None),
    }

    created = now_iso()
    with transaction() as conn:
        conn.execute(
            "INSERT INTO dataset_versions (id, dataset_id, version, file_path, row_count, checksum,"
            " schema_json, preprocessing_json, split_json, created_at)"
            " VALUES (?,?,?,?,?,?,?,?,?,?)",
            (
                new_version_id,
                source_version["dataset_id"],
                next_version,
                str(processed_path),
                len(working),
                loader.checksum_file(processed_path),
                json.dumps(schema, default=str),
                json.dumps(preprocessing, default=str),
                json.dumps(split_meta, default=str),
                created,
            ),
        )
    log_activity(
        "dataset",
        f"Prepared dataset version {next_version} with {len(working)} rows "
        f"({split_meta['counts']['train']}/{split_meta['counts']['validation']}/{split_meta['counts']['test']}).",
        source_version["dataset_id"],
    )
    return get_version(new_version_id)


def test_split(version: dict) -> pd.DataFrame:
    """Return the test split DataFrame for a dataset version."""
    if not version or not version.get("split"):
        raise DatasetServiceError(
            "This dataset version has no split. Run preprocessing first."
        )
    path = version["split"]["files"]["test"]
    return loader.read_csv_path(path)
