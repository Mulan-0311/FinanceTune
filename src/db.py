"""SQLite metadata store.

The schema follows the entities in the technical architecture document.
Every call opens its own short-lived connection, which is safe for
Streamlit reruns and for the threaded FastAPI server.
"""

from __future__ import annotations

import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone

from src.utils.config import DB_PATH, ensure_dirs

SCHEMA = """
CREATE TABLE IF NOT EXISTS datasets (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL DEFAULT 'local',
    name TEXT NOT NULL,
    source TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS dataset_versions (
    id TEXT PRIMARY KEY,
    dataset_id TEXT NOT NULL REFERENCES datasets(id) ON DELETE CASCADE,
    version INTEGER NOT NULL,
    file_path TEXT,
    row_count INTEGER NOT NULL DEFAULT 0,
    checksum TEXT,
    schema_json TEXT,
    preprocessing_json TEXT,
    split_json TEXT,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS experiments (
    id TEXT PRIMARY KEY,
    owner_id TEXT NOT NULL DEFAULT 'local',
    dataset_version_id TEXT NOT NULL REFERENCES dataset_versions(id),
    model_id TEXT NOT NULL,
    model_revision TEXT,
    status TEXT NOT NULL DEFAULT 'configured',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS lora_configs (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    mode TEXT NOT NULL,
    rank INTEGER NOT NULL,
    alpha INTEGER NOT NULL,
    dropout REAL NOT NULL,
    learning_rate REAL NOT NULL,
    epochs INTEGER NOT NULL,
    batch_size INTEGER NOT NULL,
    gradient_accumulation INTEGER NOT NULL,
    max_sequence_length INTEGER NOT NULL,
    seed INTEGER NOT NULL,
    target_modules_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS training_jobs (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    environment TEXT NOT NULL,
    status TEXT NOT NULL,
    source TEXT NOT NULL,
    started_at TEXT,
    completed_at TEXT,
    imported_at TEXT NOT NULL,
    notes TEXT
);

CREATE TABLE IF NOT EXISTS training_metrics (
    id TEXT PRIMARY KEY,
    job_id TEXT NOT NULL REFERENCES training_jobs(id) ON DELETE CASCADE,
    step INTEGER,
    epoch REAL,
    train_loss REAL,
    validation_loss REAL,
    learning_rate REAL
);

CREATE TABLE IF NOT EXISTS evaluations (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    split_id TEXT NOT NULL,
    model_kind TEXT NOT NULL,
    model_version TEXT NOT NULL,
    dataset_version_id TEXT NOT NULL,
    predictions_path TEXT,
    prompt_template TEXT,
    decoding_json TEXT,
    metrics_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS model_artifacts (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    artifact_type TEXT NOT NULL,
    artifact_path TEXT NOT NULL,
    checksum TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS deployments (
    id TEXT PRIMARY KEY,
    experiment_id TEXT NOT NULL REFERENCES experiments(id) ON DELETE CASCADE,
    endpoint_config_json TEXT,
    status TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS activity (
    id TEXT PRIMARY KEY,
    kind TEXT NOT NULL,
    ref_id TEXT,
    message TEXT NOT NULL,
    created_at TEXT NOT NULL
);
"""

_initialised: bool = False


def now_iso() -> str:
    """Return current UTC time as ISO 8601 string without microseconds."""
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat()


def new_id(prefix: str) -> str:
    """Generate a unique ID with the given prefix."""
    return f"{prefix}_{uuid.uuid4().hex[:10]}"


def connect() -> sqlite3.Connection:
    """Create a new database connection with row factory."""
    ensure_dirs()
    conn = sqlite3.connect(DB_PATH, timeout=15)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db() -> None:
    """Initialize database schema if not already initialized."""
    global _initialised
    if _initialised:
        return
    with connect() as conn:
        conn.executescript(SCHEMA)
    _initialised = True


@contextmanager
def transaction() -> sqlite3.Connection:
    """Context manager for database transactions."""
    init_db()
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def query(sql: str, params: tuple | dict = ()) -> list[sqlite3.Row]:
    """Execute a SELECT query and return all rows."""
    init_db()
    with connect() as conn:
        return conn.execute(sql, params).fetchall()


def query_one(sql: str, params: tuple | dict = ()) -> sqlite3.Row | None:
    """Execute a SELECT query and return the first row or None."""
    rows = query(sql, params)
    return rows[0] if rows else None


def execute(sql: str, params: tuple | dict = ()) -> None:
    """Execute a non-SELECT statement within a transaction."""
    with transaction() as conn:
        conn.execute(sql, params)


def log_activity(kind: str, message: str, ref_id: str | None = None) -> None:
    """Log an activity event to the database."""
    with transaction() as conn:
        conn.execute(
            "INSERT INTO activity (id, kind, ref_id, message, created_at) VALUES (?,?,?,?,?)",
            (new_id("act"), kind, ref_id, message, now_iso()),
        )


def recent_activity(limit: int = 8) -> list[dict]:
    rows = query("SELECT * FROM activity ORDER BY created_at DESC LIMIT ?", (limit,))
    return [dict(row) for row in rows]
