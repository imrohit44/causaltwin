"""Local SQLite persistence for uploaded CausalTwin datasets."""

from __future__ import annotations

from contextlib import closing
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

import numpy as np
import pandas as pd


class DatasetStoreError(RuntimeError):
    """A persisted dataset is unavailable, corrupt, or cannot be stored safely."""


def default_dataset_database_path() -> Path:
    """Choose a local application-data path; deployments should set an explicit path."""
    configured = os.environ.get("CAUSALTWIN_DATASET_DB")
    if configured:
        return Path(configured).expanduser().resolve()
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return (root / "CausalTwin" / "datasets.sqlite3").resolve()
    if os.sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "CausalTwin" / "datasets.sqlite3").resolve()
    root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return (root / "causaltwin" / "datasets.sqlite3").expanduser().resolve()


def _json_value(value: Any) -> Any:
    if value is None or value is pd.NA or value is pd.NaT:
        return None
    if isinstance(value, (pd.Timestamp,)):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not np.isfinite(value):
        raise ValueError("Dataset storage does not accept non-finite numeric values.")
    if isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"Unsupported persisted dataset value type: {type(value).__name__}.")


def _frame_payload(data: pd.DataFrame) -> dict[str, Any]:
    return {
        "columns": [str(column) for column in data.columns],
        "dtypes": [str(dtype) for dtype in data.dtypes],
        "rows": [[_json_value(value) for value in row] for row in data.to_numpy(dtype=object).tolist()],
        "index": [_json_value(value) for value in data.index.tolist()],
        "index_dtype": str(data.index.dtype),
        "index_name": _json_value(data.index.name),
    }


def _frame_from_payload(payload: Any) -> pd.DataFrame:
    if not isinstance(payload, dict):
        raise ValueError("Dataset data payload must be an object.")
    columns, dtypes, rows = payload.get("columns"), payload.get("dtypes"), payload.get("rows")
    if not isinstance(columns, list) or not isinstance(dtypes, list) or len(columns) != len(dtypes):
        raise ValueError("Dataset column metadata is invalid.")
    if not isinstance(rows, list) or any(not isinstance(row, list) or len(row) != len(columns) for row in rows):
        raise ValueError("Dataset row payload is invalid.")
    frame = pd.DataFrame(rows, columns=columns)
    try:
        for column, dtype in zip(columns, dtypes, strict=True):
            frame[column] = frame[column].astype(dtype)
        index_values = payload.get("index")
        if not isinstance(index_values, list) or len(index_values) != len(frame):
            raise ValueError("Dataset index payload is invalid.")
        frame.index = pd.Index(index_values, dtype=payload.get("index_dtype"), name=payload.get("index_name"))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("Dataset values do not match their stored type metadata.") from exc
    return frame


class SQLiteDatasetStore:
    """Transactional SQLite store for bounded uploaded datasets and provenance."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        self.path = Path(database_path).expanduser().resolve() if database_path is not None else default_dataset_database_path()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(self._connect()) as connection:
                connection.execute("PRAGMA journal_mode = WAL")
                connection.execute("PRAGMA synchronous = FULL")
                connection.execute("""CREATE TABLE IF NOT EXISTS datasets (
                    dataset_id TEXT PRIMARY KEY,
                    fingerprint TEXT NOT NULL,
                    row_count INTEGER NOT NULL,
                    data_json TEXT NOT NULL,
                    specification_json TEXT,
                    source_metadata_json TEXT NOT NULL,
                    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
                )""")
        except (OSError, sqlite3.Error) as exc:
            raise DatasetStoreError("Could not initialize the local dataset database.") from exc

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        return connection

    def insert(self, dataset_id: str, data: pd.DataFrame, fingerprint: str, *, specification_json: str | None, source_metadata: dict[str, Any]) -> None:
        try:
            data_json = json.dumps(_frame_payload(data), ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            metadata_json = json.dumps(source_metadata, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
            if specification_json is not None:
                json.loads(specification_json, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    connection.execute(
                        "INSERT INTO datasets(dataset_id, fingerprint, row_count, data_json, specification_json, source_metadata_json) VALUES (?, ?, ?, ?, ?, ?)",
                        (dataset_id, fingerprint, len(data), data_json, specification_json, metadata_json),
                    )
                    connection.commit()
                except Exception:
                    connection.rollback()
                    raise
        except sqlite3.IntegrityError as exc:
            raise ValueError(f"Dataset ID {dataset_id!r} is already stored.") from exc
        except (sqlite3.Error, OSError, TypeError, ValueError) as exc:
            if isinstance(exc, DatasetStoreError):
                raise
            raise DatasetStoreError("Could not persist the uploaded dataset safely.") from exc

    def get(self, dataset_id: str) -> dict[str, Any] | None:
        try:
            with closing(self._connect()) as connection:
                row = connection.execute("SELECT * FROM datasets WHERE dataset_id = ?", (dataset_id,)).fetchone()
            if row is None:
                return None
            try:
                data_payload = json.loads(row["data_json"], parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                metadata = json.loads(row["source_metadata_json"], parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                specification = row["specification_json"]
                if specification is not None:
                    json.loads(specification, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
                data = _frame_from_payload(data_payload)
                if len(data) != row["row_count"] or not isinstance(metadata, dict):
                    raise ValueError("Stored row count or metadata is invalid.")
                return {"data": data, "fingerprint": row["fingerprint"], "specification_json": specification, "source_metadata": metadata}
            except (json.JSONDecodeError, ValueError, TypeError, KeyError) as exc:
                raise DatasetStoreError(f"Stored dataset {dataset_id!r} is corrupt; upload the file again.") from exc
        except sqlite3.Error as exc:
            raise DatasetStoreError("Could not read the local dataset database.") from exc

    def list_ids(self) -> tuple[str, ...]:
        try:
            with closing(self._connect()) as connection:
                rows = connection.execute("SELECT dataset_id FROM datasets ORDER BY created_at, dataset_id").fetchall()
            return tuple(str(row["dataset_id"]) for row in rows)
        except sqlite3.Error as exc:
            raise DatasetStoreError("Could not list persisted datasets.") from exc
