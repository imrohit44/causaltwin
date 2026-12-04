"""Immutable, local SQLite persistence for generic graph snapshots."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sqlite3
from contextlib import closing
from typing import Any

SCHEMA_VERSION = 1


class SnapshotStoreError(RuntimeError):
    """Stored snapshot data is corrupt or cannot be accessed safely."""


class DuplicateSnapshotIdError(ValueError):
    """An immutable snapshot ID already exists in the database."""


def default_snapshot_database_path() -> Path:
    """Resolve the platform's normal per-user application data directory."""
    configured = os.environ.get("CAUSALTWIN_GRAPH_SNAPSHOT_DB")
    if configured:
        return Path(configured).expanduser().resolve()
    if os.name == "nt":
        root = os.environ.get("LOCALAPPDATA")
        if root:
            return (Path(root) / "CausalTwin" / "graph-snapshots.sqlite3").resolve()
        return (Path.home() / "AppData" / "Local" / "CausalTwin" / "graph-snapshots.sqlite3").resolve()
    if os.sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "CausalTwin" / "graph-snapshots.sqlite3").resolve()
    data_home = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return (data_home / "causaltwin" / "graph-snapshots.sqlite3").expanduser().resolve()


class SQLiteGraphSnapshotStore:
    """Append-only SQLite store; each operation uses an independent connection."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        if database_path is not None and str(database_path) == ":memory:":
            raise ValueError("Graph snapshot storage must use a durable filesystem path, not :memory:.")
        self.path = Path(database_path).expanduser().resolve() if database_path is not None else default_snapshot_database_path()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()
        except (OSError, sqlite3.Error) as exc:
            raise SnapshotStoreError(f"Could not initialize graph snapshot database at {self.path}: {exc}") from exc

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = FULL")
            version = int(connection.execute("PRAGMA user_version").fetchone()[0])
            if version not in (0, SCHEMA_VERSION):
                raise SnapshotStoreError(f"Unsupported graph snapshot database schema version {version}; expected {SCHEMA_VERSION}.")
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS graph_snapshots (
                        snapshot_id TEXT PRIMARY KEY,
                        dataset_id TEXT NOT NULL,
                        dataset_fingerprint TEXT NOT NULL,
                        specification_identifier TEXT NOT NULL,
                        specification_version TEXT NOT NULL,
                        series_id TEXT,
                        window_start_row INTEGER NOT NULL,
                        window_end_row INTEGER NOT NULL,
                        created_at TEXT NOT NULL,
                        payload_json TEXT NOT NULL
                    )"""
                )
                connection.execute("CREATE INDEX IF NOT EXISTS idx_graph_snapshots_dataset_window ON graph_snapshots(dataset_id, window_start_row, window_end_row, snapshot_id)")
                connection.execute("CREATE INDEX IF NOT EXISTS idx_graph_snapshots_dataset_series_window ON graph_snapshots(dataset_id, series_id, window_start_row, window_end_row, snapshot_id)")
                connection.execute("""CREATE TRIGGER IF NOT EXISTS graph_snapshots_no_update BEFORE UPDATE ON graph_snapshots BEGIN SELECT RAISE(ABORT, 'graph snapshots are immutable'); END""")
                connection.execute("""CREATE TRIGGER IF NOT EXISTS graph_snapshots_no_delete BEFORE DELETE ON graph_snapshots BEGIN SELECT RAISE(ABORT, 'graph snapshots are immutable'); END""")
                connection.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    @staticmethod
    def _serialize(snapshot: dict[str, Any]) -> str:
        try:
            return json.dumps(snapshot, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Snapshot is not strict JSON: {exc}") from exc

    def insert(self, snapshot_id: str, snapshot: dict[str, Any]) -> None:
        """Insert a complete snapshot in one transaction without replacing existing IDs."""
        if not isinstance(snapshot_id, str) or not snapshot_id:
            raise ValueError("snapshot_id must be a non-empty string.")
        payload = dict(snapshot)
        payload["snapshot_id"] = snapshot_id
        required = ("dataset_id", "dataset_fingerprint", "specification_identifier", "specification_version", "window_start_row", "window_end_row", "created_at")
        missing = [field for field in required if field not in payload]
        if missing:
            raise ValueError(f"Snapshot is missing required provenance fields: {missing}.")
        for field in ("dataset_id", "dataset_fingerprint", "specification_identifier", "specification_version", "created_at"):
            if not isinstance(payload[field], str) or not payload[field]:
                raise ValueError(f"Snapshot provenance field {field} must be a non-empty string.")
        for field in ("window_start_row", "window_end_row"):
            if isinstance(payload[field], bool) or not isinstance(payload[field], int):
                raise ValueError(f"Snapshot {field} must be an integer.")
        if payload.get("series_id") is not None and not isinstance(payload["series_id"], str):
            raise ValueError("Snapshot series_id must be a string or null.")
        encoded = self._serialize(payload)
        try:
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    connection.execute(
                        """INSERT INTO graph_snapshots(
                            snapshot_id, dataset_id, dataset_fingerprint, specification_identifier,
                            specification_version, series_id, window_start_row, window_end_row, created_at, payload_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (snapshot_id, payload["dataset_id"], payload["dataset_fingerprint"],
                         payload["specification_identifier"], payload["specification_version"],
                         payload.get("series_id"), int(payload["window_start_row"]),
                         int(payload["window_end_row"]), payload["created_at"], encoded),
                    )
                    connection.commit()
                except sqlite3.IntegrityError as exc:
                    connection.rollback()
                    if "snapshot_id" in str(exc).lower() or "unique constraint" in str(exc).lower():
                        raise DuplicateSnapshotIdError(f"Snapshot ID {snapshot_id!r} already exists; snapshots are never overwritten.") from exc
                    raise
                except Exception:
                    connection.rollback()
                    raise
        except DuplicateSnapshotIdError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise SnapshotStoreError(f"Could not persist graph snapshot {snapshot_id!r}: {exc}") from exc

    def migrate_existing(self, snapshot_id: str, snapshot: dict[str, Any]) -> None:
        """Migrate a live in-memory record, accepting only an identical existing row."""
        try:
            self.insert(snapshot_id, snapshot)
        except DuplicateSnapshotIdError:
            existing = self.get(str(snapshot.get("dataset_id", "")), snapshot_id)
            expected = dict(snapshot)
            expected["snapshot_id"] = snapshot_id
            if existing != expected:
                raise SnapshotStoreError(
                    f"Cannot migrate in-memory snapshot {snapshot_id!r}: a different stored record already uses that ID."
                )

    def _decode_row(self, row: sqlite3.Row) -> dict[str, Any]:
        try:
            snapshot = json.loads(row["payload_json"], parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            raise SnapshotStoreError(f"Stored graph snapshot {row['snapshot_id']!r} contains invalid JSON.") from exc
        if not isinstance(snapshot, dict):
            raise SnapshotStoreError(f"Stored graph snapshot {row['snapshot_id']!r} is not a JSON object.")
        expected = {
            "snapshot_id": row["snapshot_id"], "dataset_id": row["dataset_id"],
            "dataset_fingerprint": row["dataset_fingerprint"],
            "specification_identifier": row["specification_identifier"],
            "specification_version": row["specification_version"],
            "series_id": row["series_id"], "window_start_row": row["window_start_row"],
            "window_end_row": row["window_end_row"], "created_at": row["created_at"],
        }
        if any(snapshot.get(key) != value for key, value in expected.items()):
            raise SnapshotStoreError(f"Stored graph snapshot {row['snapshot_id']!r} failed its provenance integrity check.")
        return snapshot

    def get(self, dataset_id: str, snapshot_id: str) -> dict[str, Any] | None:
        try:
            with closing(self._connect()) as connection:
                row = connection.execute("SELECT * FROM graph_snapshots WHERE dataset_id = ? AND snapshot_id = ?", (dataset_id, snapshot_id)).fetchone()
            return self._decode_row(row) if row is not None else None
        except SnapshotStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise SnapshotStoreError(f"Could not retrieve graph snapshot {snapshot_id!r}: {exc}") from exc

    def list(self, dataset_id: str, *, series_id: str | None = None) -> tuple[dict[str, Any], ...]:
        try:
            with closing(self._connect()) as connection:
                if series_id is None:
                    rows = connection.execute("SELECT * FROM graph_snapshots WHERE dataset_id = ? ORDER BY window_start_row, window_end_row, snapshot_id", (dataset_id,)).fetchall()
                else:
                    rows = connection.execute("SELECT * FROM graph_snapshots WHERE dataset_id = ? AND series_id = ? ORDER BY window_start_row, window_end_row, snapshot_id", (dataset_id, series_id)).fetchall()
            return tuple(self._decode_row(row) for row in rows)
        except SnapshotStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise SnapshotStoreError(f"Could not list graph snapshots for dataset {dataset_id!r}: {exc}") from exc
