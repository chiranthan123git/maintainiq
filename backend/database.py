"""Persistent storage layout, SQLite schema/connection helpers, safe paths, and atomic I/O."""

from __future__ import annotations

import hashlib
import os
import re
import sqlite3
import tempfile
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath
from typing import Any

import joblib

PROJECT_ROOT = Path(__file__).resolve().parent.parent
STORAGE_ENV_VAR = "PREDICTIVE_MAINTENANCE_STORAGE_DIR"
SAFE_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{3,64}$")

_WINDOWS_DRIVE_PREFIX_RE = re.compile(r"^[A-Za-z]:")
_WINDOWS_PATH_RE = re.compile(r"[A-Za-z]:[\\/][^\s\"']*")
_POSIX_PATH_RE = re.compile(r"/(?:home|Users|var|tmp|opt|srv|app|etc)[^\s\"']*")

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS datasets (
    dataset_id        TEXT PRIMARY KEY,
    name              TEXT NOT NULL,
    original_filename TEXT NOT NULL,
    version           INTEGER NOT NULL CHECK (version >= 1),
    is_baseline       INTEGER NOT NULL DEFAULT 0 CHECK (is_baseline IN (0, 1)),
    file_path         TEXT NOT NULL,
    file_size_bytes   INTEGER NOT NULL CHECK (file_size_bytes >= 0),
    sha256            TEXT NOT NULL,
    row_count         INTEGER NOT NULL CHECK (row_count >= 0),
    column_count      INTEGER NOT NULL CHECK (column_count >= 0),
    duplicate_count   INTEGER NOT NULL CHECK (duplicate_count >= 0),
    columns_json      TEXT NOT NULL,
    inspection_json   TEXT NOT NULL,
    created_at        TEXT NOT NULL,
    UNIQUE (name, version)
);

CREATE TABLE IF NOT EXISTS models (
    model_id                TEXT PRIMARY KEY,
    dataset_id              TEXT NOT NULL REFERENCES datasets(dataset_id) ON DELETE RESTRICT,
    name                    TEXT NOT NULL,
    version                 TEXT NOT NULL,
    version_num             INTEGER NOT NULL CHECK (version_num >= 1),
    is_baseline             INTEGER NOT NULL DEFAULT 0 CHECK (is_baseline IN (0, 1)),
    status                  TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed')),
    algorithm               TEXT NOT NULL,
    target_column           TEXT NOT NULL,
    positive_label          TEXT NOT NULL,
    negative_label          TEXT NOT NULL,
    feature_columns_json    TEXT NOT NULL,
    feature_schema_json     TEXT NOT NULL,
    excluded_columns_json   TEXT NOT NULL,
    hyperparameters_json    TEXT NOT NULL,
    artifact_path           TEXT,
    artifact_sha256         TEXT,
    eval_path               TEXT,
    shap_bg_path            TEXT,
    shap_supported          INTEGER NOT NULL DEFAULT 0 CHECK (shap_supported IN (0, 1)),
    shap_unsupported_reason TEXT,
    encoded_feature_count   INTEGER,
    failure_modes_supported INTEGER NOT NULL DEFAULT 0 CHECK (failure_modes_supported IN (0, 1)),
    metrics_json            TEXT,
    confusion_matrix_json   TEXT,
    split_metadata_json     TEXT,
    warnings_json           TEXT NOT NULL DEFAULT '[]',
    error_message           TEXT,
    created_at              TEXT NOT NULL,
    completed_at            TEXT,
    UNIQUE (dataset_id, version_num)
);

CREATE TABLE IF NOT EXISTS app_state (
    id                INTEGER PRIMARY KEY CHECK (id = 1),
    active_dataset_id TEXT NOT NULL REFERENCES datasets(dataset_id),
    active_model_id   TEXT NOT NULL REFERENCES models(model_id),
    updated_at        TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_datasets_created_at ON datasets(created_at DESC);
CREATE INDEX IF NOT EXISTS idx_models_dataset_id ON models(dataset_id, version_num DESC);
CREATE INDEX IF NOT EXISTS idx_models_created_at ON models(created_at DESC);

CREATE TABLE IF NOT EXISTS prediction_history (
    prediction_id              TEXT PRIMARY KEY,
    created_at                 TEXT NOT NULL,
    updated_at                 TEXT NOT NULL,
    dataset_id                 TEXT NOT NULL,
    dataset_name               TEXT NOT NULL,
    dataset_version            INTEGER NOT NULL,
    model_id                   TEXT NOT NULL,
    model_name                 TEXT NOT NULL,
    model_version              TEXT NOT NULL,
    algorithm                  TEXT NOT NULL,
    is_baseline                INTEGER NOT NULL CHECK (is_baseline IN (0, 1)),
    prediction_type            TEXT NOT NULL CHECK (prediction_type IN ('baseline_ai4i', 'custom_binary')),
    target_column              TEXT NOT NULL,
    positive_label             TEXT NOT NULL,
    negative_label             TEXT NOT NULL,
    predicted_class            TEXT NOT NULL CHECK (predicted_class IN ('Normal', 'Failure')),
    predicted_label            TEXT NOT NULL,
    normal_probability         REAL NOT NULL,
    failure_probability        REAL NOT NULL,
    classification_threshold   REAL NOT NULL,
    input_status               TEXT NOT NULL CHECK (input_status IN ('nominal', 'out_of_distribution', 'physically_inconsistent')),
    out_of_distribution        INTEGER NOT NULL CHECK (out_of_distribution IN (0, 1)),
    inputs_json                TEXT NOT NULL,
    inputs_fingerprint         TEXT NOT NULL,
    warnings_json              TEXT NOT NULL DEFAULT '[]',
    shap_supported             INTEGER NOT NULL DEFAULT 0 CHECK (shap_supported IN (0, 1)),
    shap_json                  TEXT,
    shap_generated_at          TEXT,
    failure_modes_supported    INTEGER NOT NULL DEFAULT 0 CHECK (failure_modes_supported IN (0, 1)),
    failure_modes_json         TEXT,
    failure_modes_generated_at TEXT
);

CREATE INDEX IF NOT EXISTS idx_history_created_at
    ON prediction_history(created_at DESC, prediction_id DESC);
CREATE INDEX IF NOT EXISTS idx_history_model_created
    ON prediction_history(model_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_history_dataset_created
    ON prediction_history(dataset_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_history_class_created
    ON prediction_history(predicted_class, created_at DESC);
"""


def resolve_storage_dir(storage_dir: Path | None = None) -> Path:
    """Resolve and canonicalize the persistent storage root directory."""
    if storage_dir is not None:
        raw_dir = Path(storage_dir)
    else:
        env_value = os.environ.get(STORAGE_ENV_VAR)
        raw_dir = Path(env_value) if env_value else (PROJECT_ROOT / "storage")
    return raw_dir.resolve()


def ensure_storage_layout(storage_root: Path) -> dict[str, Path]:
    """Create the managed storage directory hierarchy idempotently."""
    root = Path(storage_root).resolve()
    database_dir = root / "database"
    datasets_dir = root / "datasets"
    models_dir = root / "models"
    reports_dir = root / "reports"

    for directory in (root, database_dir, datasets_dir, models_dir, reports_dir):
        directory.mkdir(parents=True, exist_ok=True)

    return {
        "root": root,
        "database_dir": database_dir,
        "db_path": database_dir / "app.db",
        "datasets_dir": datasets_dir,
        "models_dir": models_dir,
        "reports_dir": reports_dir,
    }


def get_connection(db_path: Path) -> sqlite3.Connection:
    """Open a configured SQLite connection with foreign keys and busy timeout enabled."""
    conn = sqlite3.connect(str(db_path), timeout=30.0, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    conn.execute("PRAGMA busy_timeout = 5000;")
    return conn


_CURRENT_SCHEMA_VERSION = 2

_HISTORY_OPTIONAL_COLUMNS: tuple[tuple[str, str], ...] = (
    ("updated_at", "TEXT NOT NULL DEFAULT ''"),
    ("inputs_fingerprint", "TEXT NOT NULL DEFAULT ''"),
    ("shap_supported", "INTEGER NOT NULL DEFAULT 0"),
    ("shap_json", "TEXT"),
    ("shap_generated_at", "TEXT"),
    ("failure_modes_supported", "INTEGER NOT NULL DEFAULT 0"),
    ("failure_modes_json", "TEXT"),
    ("failure_modes_generated_at", "TEXT"),
)


def _apply_migrations(conn: sqlite3.Connection) -> None:
    """Safely upgrade pre-Stage-3 databases without modifying existing registry rows."""
    row = conn.execute("PRAGMA user_version;").fetchone()
    version = int(row[0]) if row is not None else 0
    if version >= _CURRENT_SCHEMA_VERSION:
        return

    existing_cols = {
        str(info[1])
        for info in conn.execute("PRAGMA table_info(prediction_history);").fetchall()
    }
    for col_name, col_def in _HISTORY_OPTIONAL_COLUMNS:
        if col_name not in existing_cols:
            conn.execute(f"ALTER TABLE prediction_history ADD COLUMN {col_name} {col_def};")

    conn.execute(f"PRAGMA user_version = {_CURRENT_SCHEMA_VERSION};")


def init_database(db_path: Path) -> None:
    """Initialize SQLite WAL mode, tables, indexes, and non-destructive migrations."""
    db_file = Path(db_path)
    db_file.parent.mkdir(parents=True, exist_ok=True)
    conn = get_connection(db_file)
    try:
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.executescript(_SCHEMA_SQL)
        _apply_migrations(conn)
        conn.commit()
    finally:
        conn.close()


def utc_now_iso() -> str:
    """Return the current UTC timestamp in ISO-8601 format."""
    return datetime.now(timezone.utc).isoformat()


def validate_safe_id(identifier: str, kind: str = "id") -> str:
    """Validate that an identifier matches SAFE_ID_RE without traversal characters."""
    if not isinstance(identifier, str) or not SAFE_ID_RE.fullmatch(identifier):
        raise ValueError(
            f"Invalid {kind}: must be 3-64 alphanumeric, underscore, or hyphen characters."
        )
    return identifier


def resolve_managed_path(storage_root: Path, rel_path: str) -> Path:
    """Resolve a canonical relative POSIX path strictly inside storage_root."""
    if not isinstance(rel_path, str) or not rel_path or not rel_path.strip():
        raise ValueError("Managed relative path must be a non-empty string.")
    if "\x00" in rel_path:
        raise ValueError("Managed relative path must not contain null bytes.")
    if "\\" in rel_path:
        raise ValueError("Managed relative path must use POSIX forward slashes.")
    if _WINDOWS_DRIVE_PREFIX_RE.match(rel_path):
        raise ValueError("Managed relative path must not be drive-qualified.")
    if rel_path.startswith("/") or Path(rel_path).is_absolute():
        raise ValueError("Managed relative path must be relative, not absolute.")

    posix_rel = PurePosixPath(rel_path)
    if posix_rel.is_absolute():
        raise ValueError("Managed relative path must be relative, not absolute.")

    parts = posix_rel.parts
    if not parts or any(part in ("", ".", "..") for part in parts):
        raise ValueError("Managed relative path contains invalid or traversal segments.")

    root_resolved = Path(storage_root).resolve()
    resolved = (root_resolved / posix_rel).resolve()
    if not resolved.is_relative_to(root_resolved) or resolved == root_resolved:
        raise ValueError("Managed path resolves outside the storage root.")
    return resolved


def compute_file_sha256(file_path: Path) -> str:
    """Compute the lowercase SHA-256 hex digest of a file using streaming reads."""
    digest = hashlib.sha256()
    with Path(file_path).open("rb") as handle:
        while True:
            chunk = handle.read(65536)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_bytes(target_path: Path, data: bytes) -> str:
    """Atomically write bytes to target_path and return the SHA-256 hex digest."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            delete=False,
            prefix=".tmp_",
            suffix=".part",
        ) as tmp_file:
            tmp_name = tmp_file.name
            tmp_file.write(data)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                Path(tmp_name).unlink(missing_ok=True)
            except OSError:
                pass
    return hashlib.sha256(data).hexdigest()


def atomic_write_text(target_path: Path, text: str) -> str:
    """Atomically write UTF-8 text to target_path and return the SHA-256 hex digest."""
    return atomic_write_bytes(target_path, text.encode("utf-8"))


def atomic_write_joblib(target_path: Path, obj: Any) -> str:
    """Atomically serialize an object with joblib and return the file SHA-256 hex digest."""
    target = Path(target_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb",
            dir=target.parent,
            delete=False,
            prefix=".tmp_",
            suffix=".part",
        ) as tmp_file:
            tmp_name = tmp_file.name
            joblib.dump(obj, tmp_file)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())
        sha256 = compute_file_sha256(Path(tmp_name))
        os.replace(tmp_name, target)
        tmp_name = None
    finally:
        if tmp_name is not None:
            try:
                Path(tmp_name).unlink(missing_ok=True)
            except OSError:
                pass
    return sha256


def sanitize_error_message(
    exc: Exception | str,
    *,
    storage_root: Path | None = None,
    project_root: Path | None = None,
) -> str:
    """Redact filesystem paths from exception/error strings before persistence or API exposure."""
    raw = str(exc).strip() if exc is not None else ""
    if not raw:
        raw = type(exc).__name__ if isinstance(exc, Exception) else "Unexpected error"

    root_variants: list[str] = []
    for root in (storage_root, project_root):
        if root is None:
            continue
        p = Path(root)
        candidates = {str(p)}
        try:
            resolved = p.resolve()
            candidates.add(str(resolved))
            candidates.add(resolved.as_posix())
        except OSError:
            pass
        candidates.add(p.as_posix())
        root_variants.extend(c for c in candidates if c)

    # Replace longer root paths first so prefixes and nested suffixes are redacted completely.
    for variant in sorted(set(root_variants), key=len, reverse=True):
        pattern = re.compile(re.escape(variant) + r"[^\s\"']*", re.IGNORECASE)
        raw = pattern.sub("[REDACTED_PATH]", raw)

    raw = _WINDOWS_PATH_RE.sub("[REDACTED_PATH]", raw)
    raw = _POSIX_PATH_RE.sub("[REDACTED_PATH]", raw)
    return raw[:2000]
