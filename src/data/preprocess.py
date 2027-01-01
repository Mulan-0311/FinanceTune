"""Deterministic preprocessing and stratified splitting."""

from __future__ import annotations

from typing import Any, Protocol


class Tokenizer(Protocol):
    def encode(self, text: str) -> list[int]: ...


import hashlib
import re

WHITESPACE_RE = re.compile(r"\s+")

import pandas as pd
from sklearn.model_selection import train_test_split

from src.utils.config import DEFAULT_SPLIT

_WHITESPACE = re.compile(r"\s+")


def normalize_text(value: str) -> str:
    """Collapse whitespace runs and strip the ends. Word order is unchanged."""
    return _WHITESPACE.sub(" ", str(value)).strip()


def drop_missing_and_duplicates(
    frame: pd.DataFrame,
    text_column: str,
    label_column: str,
    *,
    drop_duplicates: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    """Drop rows with missing/empty text or label, optionally drop duplicates."""
    actions: list[str] = []
    before = len(frame)
    frame = frame[(frame[text_column].astype(str).str.strip() != "")].copy()
    frame = frame[(frame[label_column].astype(str).str.strip() != "")].copy()
    frame = frame[frame[text_column].notna() & frame[label_column].notna()]
    removed_empty = before - len(frame)
    if removed_empty:
        actions.append(f"Removed {removed_empty} row(s) with an empty text or label.")

    if drop_duplicates:
        before = len(frame)
        frame = frame.drop_duplicates(subset=[text_column, label_column], keep="first")
        removed = before - len(frame)
        if removed:
            actions.append(
                f"Removed {removed} exact duplicate row(s), keeping the first."
            )
    return frame.reset_index(drop=True), actions


def split_frame(
    frame: pd.DataFrame,
    label_column: str,
    *,
    train: float = DEFAULT_SPLIT["train"],
    validation: float = DEFAULT_SPLIT["validation"],
    test: float = DEFAULT_SPLIT["test"],
    seed: int = DEFAULT_SPLIT["seed"],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict]:
    """Create train/validation/test splits with stratification when possible."""
    total = train + validation + test
    if abs(total - 1.0) > 1e-6:
        raise ValueError("The split proportions must add up to 1.0.")
    if min(train, validation, test) <= 0:
        raise ValueError("Every split proportion must be greater than zero.")
    if len(frame) < 10:
        raise ValueError("At least 10 rows are needed to create splits.")

    warnings: list[str] = []
    labels = frame[label_column]
    counts = labels.value_counts()
    stratify_first = labels if counts.min() >= 3 and len(frame) >= 30 else None
    if stratify_first is None:
        warnings.append(
            "At least one class has fewer than 3 rows. The split is not stratified."
        )

    try:
        rest, test_frame = train_test_split(
            frame,
            test_size=test,
            random_state=seed,
            shuffle=True,
            stratify=stratify_first,
        )
        val_share = validation / (train + validation)
        stratify_second = rest[label_column] if stratify_first is not None else None
        train_frame, val_frame = train_test_split(
            rest,
            test_size=val_share,
            random_state=seed,
            shuffle=True,
            stratify=stratify_second,
        )
    except ValueError as exc:
        warnings.append(
            f"Stratified split was not possible ({exc}). Used a random split."
        )
        rest, test_frame = train_test_split(
            frame, test_size=test, random_state=seed, shuffle=True
        )
        val_share = validation / (train + validation)
        train_frame, val_frame = train_test_split(
            rest, test_size=val_share, random_state=seed, shuffle=True
        )

    train_frame = train_frame.reset_index(drop=True)
    val_frame = val_frame.reset_index(drop=True)
    test_frame = test_frame.reset_index(drop=True)

    for name, part in (
        ("train", train_frame),
        ("validation", val_frame),
        ("test", test_frame),
    ):
        if len(part) == 0:
            raise ValueError(f"The {name} split is empty. Change the proportions.")

    meta = {
        "stratified": stratify_first is not None,
        "seed": seed,
        "proportions": {"train": train, "validation": validation, "test": test},
        "counts": {
            "train": int(len(train_frame)),
            "validation": int(len(val_frame)),
            "test": int(len(test_frame)),
        },
        "warnings": warnings,
    }
    return train_frame, val_frame, test_frame, meta


def assign_ids(frame: pd.DataFrame, prefix: str, salt: str) -> pd.DataFrame:
    """Give every row a stable ID that does not change between runs."""
    ids = []
    for position, text in enumerate(frame["text"].astype(str)):
        digest = hashlib.sha256(
            f"{salt}|{position}|{text}".encode("utf-8")
        ).hexdigest()[:12]
        ids.append(f"{prefix}_{digest}")
    frame = frame.copy()
    frame.insert(0, "id", ids)
    return frame


def split_checksum(frame: pd.DataFrame) -> str:
    """Compute a checksum of the split data for reproducibility verification."""
    payload = frame.sort_values("id")[["id", "text", "label"]].to_csv(index=False)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
