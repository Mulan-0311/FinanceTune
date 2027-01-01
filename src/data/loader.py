"""CSV loading and schema validation for financial sentiment data."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path

import pandas as pd

from src.utils.config import (
    ALLOWED_ENCODINGS,
    ALLOWED_EXTENSIONS,
    DEFAULT_LABEL_MAP,
    LABEL_ALIASES,
    LABELS,
    MAX_UPLOAD_BYTES,
    PREVIEW_ROWS,
)


class DatasetError(ValueError):
    """Raised when a file cannot be read or is unsafe to process."""

    def __init__(self, message: str, report: dict | None = None):
        super().__init__(message)
        self.report = report or {}


def checksum_bytes(data: bytes) -> str:
    """Compute SHA256 checksum of bytes."""
    return hashlib.sha256(data).hexdigest()


def checksum_file(path: str | Path) -> str:
    """Compute SHA256 checksum of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_filename(filename: str) -> None:
    """Validate that the filename is safe and has an allowed extension."""
    name = (filename or "").strip()
    if not name:
        raise DatasetError("No file name was given.")
    if name.startswith(".") or "/" in name or "\\" in name or ".." in name:
        raise DatasetError("The file name is not allowed.")
    if Path(name).suffix.lower() not in ALLOWED_EXTENSIONS:
        raise DatasetError("Only .csv files are accepted.")


def check_size(data: bytes) -> None:
    """Validate that the file size is within allowed limits."""
    if not data:
        raise DatasetError("The file is empty.")
    if len(data) > MAX_UPLOAD_BYTES:
        raise DatasetError(
            f"The file is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit."
        )


def decode_csv(data: bytes) -> tuple[str, str]:
    """Decode CSV bytes using allowed encodings."""
    check_size(data)
    if b"\x00" in data:
        raise DatasetError("The file looks like a binary file, not a CSV file.")
    for encoding in ALLOWED_ENCODINGS:
        try:
            text = data.decode(encoding)
        except UnicodeDecodeError:
            continue
        if not text.strip():
            raise DatasetError("The file has no text content.")
        return text, encoding
    raise DatasetError("The file uses an unsupported encoding. Save it as UTF-8.")


def read_csv_bytes(data: bytes, nrows: int | None = None) -> tuple[pd.DataFrame, str]:
    """Read CSV bytes into a DataFrame with the detected encoding."""
    text, encoding = decode_csv(data)
    try:
        frame = pd.read_csv(
            io.StringIO(text),
            dtype=str,
            keep_default_na=False,
            nrows=nrows,
            on_bad_lines="error",
        )
    except pd.errors.ParserError as exc:
        raise DatasetError(f"The CSV structure is not valid: {exc}") from exc
    except Exception as exc:  # pragma: no cover - rare pandas errors
        raise DatasetError(f"The CSV file could not be read: {exc}") from exc
    if frame.empty:
        raise DatasetError("The CSV file has a header but no data rows.")
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame, encoding


def read_csv_path(path: str | Path) -> pd.DataFrame:
    """Read a CSV file from a path into a DataFrame."""
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    frame.columns = [str(column).strip() for column in frame.columns]
    return frame


def normalise_label(value: str, label_map: dict[str, str] | None = None) -> str | None:
    """Normalize a label value using the default and custom label maps."""
    raw = str(value).strip()
    mapping = {**DEFAULT_LABEL_MAP, **LABEL_ALIASES}
    if label_map:
        mapping.update(
            {
                str(k).strip().lower(): str(v).strip().lower()
                for k, v in label_map.items()
            }
        )
    key = raw.lower()
    return mapping.get(key)


def validate_frame(
    frame: pd.DataFrame,
    text_column: str | None,
    label_column: str | None,
    label_map: dict[str, str] | None = None,
) -> dict:
    """Build a validation report. The report never raises for data problems."""
    report: dict = {
        "valid": False,
        "errors": [],
        "warnings": [],
        "columns": list(frame.columns),
        "row_count": int(len(frame)),
        "missing": {"text": 0, "label": 0},
        "empty_text": 0,
        "duplicate_count": 0,
        "labels": {},
        "unmapped_labels": {},
        "label_map": dict(label_map or {}),
        "preview": [],
    }

    if not text_column or not label_column:
        report["errors"].append("Select a text column and a label column.")
        report["preview"] = _preview(frame, None, None)
        return report

    for column, role in ((text_column, "text"), (label_column, "label")):
        if column not in frame.columns:
            report["errors"].append(f"The {role} column '{column}' does not exist.")
    if report["errors"]:
        report["preview"] = _preview(frame, None, None)
        return report

    if text_column == label_column:
        report["errors"].append(
            "The text column and the label column must be different."
        )
        report["preview"] = _preview(frame, text_column, label_column)
        return report

    text = frame[text_column].astype(str).str.strip()
    label_raw = frame[label_column].astype(str).str.strip()

    report["missing"] = {
        "text": int((text == "").sum() + frame[text_column].isna().sum()),
        "label": int((label_raw == "").sum() + frame[label_column].isna().sum()),
    }
    report["empty_text"] = int((text == "").sum())

    mapped = label_raw.map(lambda value: normalise_label(value, label_map))
    unmapped = label_raw[mapped.isna()]
    report["unmapped_labels"] = {
        str(key): int(value) for key, value in unmapped.value_counts().items()
    }
    counts = mapped.dropna().value_counts()
    report["labels"] = {label: int(counts.get(label, 0)) for label in LABELS}

    duplicate_mask = frame.assign(_text=text, _label=label_raw).duplicated(
        subset=["_text", "_label"], keep="first"
    )
    report["duplicate_count"] = int(duplicate_mask.sum())

    if report["missing"]["text"] or report["missing"]["label"]:
        report["warnings"].append(
            f"{report['missing']['text']} row(s) have empty text and "
            f"{report['missing']['label']} row(s) have an empty label."
        )
    if report["duplicate_count"]:
        report["warnings"].append(
            f"{report['duplicate_count']} exact duplicate row(s) were found."
        )
    if report["unmapped_labels"]:
        report["errors"].append(
            "These label values are not mapped: "
            + ", ".join(sorted(report["unmapped_labels"]))
            + f". Allowed labels are {', '.join(LABELS)}."
        )
    if len(frame) < 30:
        report["errors"].append("The dataset needs at least 30 rows to create splits.")
    present = [label for label, count in report["labels"].items() if count > 0]
    if len(present) < 2:
        report["errors"].append("The dataset needs at least two label classes.")
    elif any(0 < report["labels"][label] < 3 for label in present):
        report["warnings"].append(
            "A class has fewer than 3 rows. Stratified splitting may fall back."
        )
    if not report["duplicate_count"] and report["row_count"] < 60:
        report["warnings"].append("The dataset is small. Metrics will be unstable.")

    report["preview"] = _preview(frame, text_column, label_column, mapped)
    report["valid"] = not report["errors"]
    return report


def _preview(
    frame: pd.DataFrame,
    text_column: str | None,
    label_column: str | None,
    mapped: pd.Series | None = None,
) -> list[dict]:
    rows = []
    for index, row in frame.head(PREVIEW_ROWS).iterrows():
        item = {str(column): str(row[column]) for column in frame.columns}
        item["_row"] = int(index) + 2  # account for the header line
        if text_column:
            item["_text"] = str(row[text_column])
        if label_column:
            item["_label"] = str(row[label_column])
            if mapped is not None:
                item["_label_mapped"] = mapped.loc[index]
        rows.append(item)
    return rows


def label_distribution(
    frame: pd.DataFrame, label_column: str, label_map: dict | None
) -> dict:
    """Compute the label distribution for a DataFrame."""
    values = (
        frame[label_column]
        .astype(str)
        .map(lambda value: normalise_label(value, label_map))
    )
    counts = values.dropna().value_counts()
    return {label: int(counts.get(label, 0)) for label in LABELS}
