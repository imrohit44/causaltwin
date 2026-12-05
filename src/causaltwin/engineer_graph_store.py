"""Durable local storage for engineer-declared DAG declarations.

This store is intentionally separate from discovered graph snapshot storage.
Graph IDs are immutable primary keys: a new declaration version must use a
new graph ID; registering an existing ID never replaces its record.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime
import json
import os
from pathlib import Path
import sqlite3
from typing import Any

from causaltwin.engineer_graph import EngineerDeclaredDAG, EngineerDeclaredEdge

_SCHEMA_VERSION = 1


class EngineerGraphStoreError(RuntimeError):
    """An engineer graph declaration is corrupt or cannot be stored safely."""


class DuplicateEngineerGraphError(ValueError):
    """An immutable engineer graph ID is already stored."""


def default_engineer_graph_database_path() -> Path:
    """Resolve a configurable, durable per-user application data path."""
    configured = os.environ.get("CAUSALTWIN_ENGINEER_GRAPH_DB")
    if configured:
        return Path(configured).expanduser().resolve()
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return (root / "CausalTwin" / "engineer-graphs.sqlite3").resolve()
    if os.sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "CausalTwin" / "engineer-graphs.sqlite3").resolve()
    root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return (root / "causaltwin" / "engineer-graphs.sqlite3").expanduser().resolve()


def _strict_json(payload: Any) -> str:
    try:
        return json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Engineer graph declaration is not strict JSON serializable.") from exc


class EngineerGraphStore:
    """Append-only SQLite store for immutable ``EngineerDeclaredDAG`` values."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        if database_path is not None and str(database_path) == ":memory:":
            raise ValueError("Engineer graph storage must use a filesystem path, not :memory:.")
        self.path = Path(database_path).expanduser().resolve() if database_path is not None else default_engineer_graph_database_path()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()
        except (OSError, sqlite3.Error) as exc:
            raise EngineerGraphStoreError("Could not initialize the engineer graph database.") from exc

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
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute("""CREATE TABLE IF NOT EXISTS engineer_graph_store_meta (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    schema_version INTEGER NOT NULL
                )""")
                meta = connection.execute("SELECT schema_version FROM engineer_graph_store_meta WHERE singleton = 1").fetchone()
                if meta is None:
                    connection.execute("INSERT INTO engineer_graph_store_meta(singleton, schema_version) VALUES (1, ?)", (_SCHEMA_VERSION,))
                else:
                    raw_version = meta["schema_version"]
                    try:
                        parsed_version = int(raw_version)
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise EngineerGraphStoreError("Stored engineer graph schema version is invalid.") from exc
                    if isinstance(raw_version, bool) or not isinstance(raw_version, int):
                        cause = ValueError("schema_version metadata must be stored as an integer.")
                        raise EngineerGraphStoreError("Stored engineer graph schema version is invalid.") from cause
                    if parsed_version != _SCHEMA_VERSION:
                        raise EngineerGraphStoreError(
                            f"Unsupported engineer graph schema version {parsed_version}; expected {_SCHEMA_VERSION}."
                        )
                connection.execute("""CREATE TABLE IF NOT EXISTS engineer_declared_graphs (
                    graph_id TEXT PRIMARY KEY,
                    version TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    dataset_fingerprint TEXT NOT NULL,
                    specification_identifier TEXT NOT NULL,
                    specification_version TEXT NOT NULL,
                    graph_fingerprint TEXT NOT NULL,
                    origin TEXT NOT NULL CHECK (origin = 'ENGINEER_DECLARED'),
                    declaration_json TEXT NOT NULL
                )""")
                connection.execute("CREATE INDEX IF NOT EXISTS idx_engineer_graphs_dataset ON engineer_declared_graphs(dataset_id, graph_id)")
                connection.execute("""CREATE TRIGGER IF NOT EXISTS engineer_graphs_no_update
                    BEFORE UPDATE ON engineer_declared_graphs BEGIN
                    SELECT RAISE(ABORT, 'engineer graph declarations are immutable'); END""")
                connection.execute("""CREATE TRIGGER IF NOT EXISTS engineer_graphs_no_delete
                    BEFORE DELETE ON engineer_declared_graphs BEGIN
                    SELECT RAISE(ABORT, 'engineer graph declarations are immutable'); END""")
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def close(self) -> None:
        """Close hook for callers; each operation already closes its own connection."""

    def register(self, graph: EngineerDeclaredDAG) -> str:
        """Persist a complete declaration atomically without replacing its ID."""
        if not isinstance(graph, EngineerDeclaredDAG):
            raise TypeError("graph must be an EngineerDeclaredDAG.")
        declaration = graph.to_dict()
        encoded = _strict_json(declaration)
        try:
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    connection.execute(
                        """INSERT INTO engineer_declared_graphs(
                            graph_id, version, dataset_id, dataset_fingerprint,
                            specification_identifier, specification_version,
                            graph_fingerprint, origin, declaration_json
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (
                            graph.graph_id, graph.version, graph.dataset_id,
                            graph.dataset_fingerprint, graph.specification_identifier,
                            graph.specification_version, graph.fingerprint, graph.origin, encoded,
                        ),
                    )
                    connection.commit()
                except sqlite3.IntegrityError as exc:
                    connection.rollback()
                    if "graph_id" in str(exc).lower() or "unique constraint" in str(exc).lower():
                        raise DuplicateEngineerGraphError(
                            f"Engineer graph ID {graph.graph_id!r} already exists; declarations are never overwritten."
                        ) from exc
                    raise
                except Exception:
                    connection.rollback()
                    raise
            return graph.graph_id
        except DuplicateEngineerGraphError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise EngineerGraphStoreError(f"Could not persist engineer graph {graph.graph_id!r}.") from exc

    @staticmethod
    def _decode_row(row: sqlite3.Row) -> EngineerDeclaredDAG:
        graph_id = str(row["graph_id"])
        try:
            payload = json.loads(row["declaration_json"], parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            expected_keys = {
                "graph_id", "version", "origin", "dataset_id", "variables", "edges",
                "dataset_fingerprint", "specification_identifier", "specification_version",
                "author", "source_reference", "declared_at", "assumptions",
            }
            if not isinstance(payload, dict) or set(payload) != expected_keys:
                raise ValueError("Declaration fields are missing or unexpected.")
            if payload["origin"] != "ENGINEER_DECLARED":
                raise ValueError("Declaration origin is invalid.")
            if not isinstance(payload["edges"], list):
                raise ValueError("Declaration edges are invalid.")
            edges = []
            for edge in payload["edges"]:
                if not isinstance(edge, dict) or set(edge) != {"source", "target"}:
                    raise ValueError("Declaration contains an invalid directed edge.")
                edges.append(EngineerDeclaredEdge(source=edge["source"], target=edge["target"]))
            if not isinstance(payload["declared_at"], str):
                raise ValueError("Declaration timestamp is invalid.")
            declared_at = datetime.fromisoformat(payload["declared_at"])
            graph = EngineerDeclaredDAG(
                graph_id=payload["graph_id"], version=payload["version"], dataset_id=payload["dataset_id"],
                variables=payload["variables"], edges=tuple(edges),
                dataset_fingerprint=payload["dataset_fingerprint"],
                specification_identifier=payload["specification_identifier"],
                specification_version=payload["specification_version"], author=payload["author"],
                source_reference=payload["source_reference"], declared_at=declared_at,
                assumptions=payload["assumptions"],
            )
            column_values = {
                "graph_id": graph.graph_id, "version": graph.version, "dataset_id": graph.dataset_id,
                "dataset_fingerprint": graph.dataset_fingerprint,
                "specification_identifier": graph.specification_identifier,
                "specification_version": graph.specification_version,
                "graph_fingerprint": graph.fingerprint, "origin": graph.origin,
            }
            if any(row[key] != value for key, value in column_values.items()):
                raise ValueError("Stored declaration columns do not match its payload.")
            if graph.to_dict() != payload:
                raise ValueError("Stored declaration is not in canonical form.")
            return graph
        except (KeyError, TypeError, ValueError, OverflowError, json.JSONDecodeError) as exc:
            raise EngineerGraphStoreError(f"Stored engineer graph {graph_id!r} is corrupt or inconsistent.") from exc

    def get(self, graph_id: str) -> EngineerDeclaredDAG | None:
        """Retrieve and integrity-check a declaration by its immutable graph ID."""
        try:
            with closing(self._connect()) as connection:
                row = connection.execute("SELECT * FROM engineer_declared_graphs WHERE graph_id = ?", (graph_id,)).fetchone()
            return self._decode_row(row) if row is not None else None
        except EngineerGraphStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise EngineerGraphStoreError(f"Could not retrieve engineer graph {graph_id!r}.") from exc

    def list_for_dataset(self, dataset_id: str) -> tuple[EngineerDeclaredDAG, ...]:
        """List declarations for a dataset in deterministic graph-ID order."""
        try:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    "SELECT * FROM engineer_declared_graphs WHERE dataset_id = ? ORDER BY graph_id",
                    (dataset_id,),
                ).fetchall()
            return tuple(self._decode_row(row) for row in rows)
        except EngineerGraphStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise EngineerGraphStoreError(f"Could not list engineer graphs for dataset {dataset_id!r}.") from exc
