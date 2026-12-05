"""Append-only SQLite persistence for observational model-based simulation runs.

These records preserve the native ``ModelBasedSimulationReport`` payload and
remain distinct from engineer-declared conditional prediction runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import re
import sqlite3
from pathlib import Path
from typing import Any, Literal
import uuid

from causaltwin.discovery.models import DiscoveryReport

from causaltwin.prediction_run_store import (
    _canonical_json,
    _freeze_json,
    _thaw_json,
    default_prediction_run_database_path,
)
from causaltwin.simulation.generic import ModelBasedSimulationReport, SimulationStatus

_SCHEMA_VERSION = 2
_RUN_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
_STATUSES = {"SIMULATED", "ABSTAINED", "UNSUPPORTED"}
_PREDICTION_KIND = "OBSERVATIONAL_MODEL_SIMULATION"
_GRAPH_ORIGIN = "OBSERVATIONAL_DISCOVERY"
_REPORT_FIELDS = {
    "status", "treatment", "outcome", "target_value", "baseline_value", "reasons",
    "baseline_outcome", "intervention_outcome", "estimated_difference",
    "paired_difference_distribution", "uncertainty", "mechanisms", "graph_provenance",
    "identification", "support_gate", "simulation_metadata", "assumptions", "limitations",
    "actual_intervention_executed",
}


class ObservationalSimulationRunStoreError(RuntimeError):
    """An observational simulation run cannot be safely stored or decoded."""


class DuplicateObservationalSimulationRunError(ValueError):
    """A run ID already belongs to either supported prediction-run type."""


def _fingerprint(value: object, label: str) -> str:
    if not isinstance(value, str) or not _FINGERPRINT.fullmatch(value):
        raise ValueError(f"{label} must be a lowercase SHA-256 digest.")
    return value


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"{label} must be a stable identifier.")
    return value


def observational_report_fingerprint(report: Mapping[str, Any]) -> str:
    """Return SHA-256 of the canonical, complete native report payload."""
    return hashlib.sha256(_canonical_json(_thaw_json(report)).encode("utf-8")).hexdigest()


def observational_graph_fingerprint(
    report: DiscoveryReport,
    *,
    discovery_report_id: str,
    graph_snapshot_id: str | None,
    dataset_id: str,
    dataset_fingerprint: str,
    specification_id: str,
    specification_version: str,
) -> str:
    """Fingerprint the canonical observational graph and its execution lineage.

    Variable order is retained because it is part of the DiscoveryReport graph
    representation. Edges are sorted by their canonical serialization so an
    equivalent edge sequence hashes identically without changing edge direction
    or endpoint marks.
    """
    if not isinstance(report, DiscoveryReport):
        raise TypeError("report must be a DiscoveryReport.")
    edges = [edge.to_dict() for edge in report.edges]
    edges.sort(key=_canonical_json)
    payload = {
        "graph_origin": _GRAPH_ORIGIN,
        "discovery_report_id": discovery_report_id,
        "graph_snapshot_id": graph_snapshot_id,
        "dataset_id": dataset_id,
        "dataset_fingerprint": dataset_fingerprint,
        "specification_id": specification_id,
        "specification_version": specification_version,
        "graph": {
            "status": report.status,
            "variables": list(report.variables),
            "edges": edges,
        },
        "discovery_provenance": {
            "algorithm": report.algorithm,
            "ci_test": report.ci_test,
            "alpha": report.alpha,
            "background_knowledge_constraints_enabled": report.enforce_setpoint_tiers,
            "regime_label": report.regime_label,
            "window_start_row": report.window_start_row,
            "window_end_row": report.window_end_row,
            "assumptions": list(report.assumptions),
        },
    }
    return hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()


def _record_fingerprint(record: Mapping[str, Any]) -> str:
    """Protect stored lineage columns as well as the independently hashed report."""
    return hashlib.sha256(_canonical_json(record).encode("utf-8")).hexdigest()


def new_observational_run_id() -> str:
    """Create a run ID independently of report contents."""
    return f"observational_run_{uuid.uuid4().hex}"


@dataclass(frozen=True)
class ObservationalSimulationRun:
    """Immutable observational simulation result and its source lineage."""

    run_id: str
    investigation_id: str
    investigation_revision: int
    dataset_id: str
    dataset_fingerprint: str
    specification_id: str
    specification_version: str
    discovery_report_id: str
    graph_snapshot_id: str | None
    status: SimulationStatus
    created_at: datetime
    report: Mapping[str, Any]
    report_fingerprint: str
    prediction_kind: Literal["OBSERVATIONAL_MODEL_SIMULATION"] = _PREDICTION_KIND
    graph_origin: Literal["OBSERVATIONAL_DISCOVERY"] = _GRAPH_ORIGIN
    # None is reserved for historical schema-v1 runs whose graph was not
    # fingerprinted at execution time. New writes are rejected without a hash.
    graph_fingerprint: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.run_id, "run_id")
        _identifier(self.investigation_id, "investigation_id")
        if isinstance(self.investigation_revision, bool) or not isinstance(self.investigation_revision, int) or self.investigation_revision < 1:
            raise ValueError("investigation_revision must be a positive integer.")
        if not isinstance(self.dataset_id, str) or not self.dataset_id or self.dataset_id.strip() != self.dataset_id or any(c.isspace() for c in self.dataset_id):
            raise ValueError("dataset_id must be a non-empty string without whitespace.")
        _fingerprint(self.dataset_fingerprint, "dataset_fingerprint")
        _identifier(self.specification_id, "specification_id")
        if not isinstance(self.specification_version, str) or not self.specification_version.strip() or self.specification_version != self.specification_version.strip():
            raise ValueError("specification_version must be a non-empty string without surrounding whitespace.")
        _identifier(self.discovery_report_id, "discovery_report_id")
        if self.graph_snapshot_id is not None:
            _identifier(self.graph_snapshot_id, "graph_snapshot_id")
        if self.graph_fingerprint is not None:
            _fingerprint(self.graph_fingerprint, "graph_fingerprint")
        if self.status not in _STATUSES:
            raise ValueError("status must be SIMULATED, ABSTAINED, or UNSUPPORTED.")
        if self.prediction_kind != _PREDICTION_KIND or self.graph_origin != _GRAPH_ORIGIN:
            raise ValueError("Observational run kind and graph origin are fixed by this record type.")
        if not isinstance(self.created_at, datetime) or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be a timezone-aware datetime.")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))
        if not isinstance(self.report, Mapping):
            raise TypeError("report must be the serialized native ModelBasedSimulationReport mapping.")
        frozen = _freeze_json(self.report)
        object.__setattr__(self, "report", frozen)
        payload = _thaw_json(frozen)
        if not _REPORT_FIELDS.issubset(payload):
            raise ValueError("report is missing fields from ModelBasedSimulationReport.to_dict().")
        if payload.get("status") != self.status:
            raise ValueError("Run status must match the native report status.")
        if observational_report_fingerprint(payload) != self.report_fingerprint:
            raise ValueError("report_fingerprint does not match the complete report payload.")
        if payload.get("actual_intervention_executed") is not False:
            raise ValueError("A model-based observational simulation record cannot claim an executed intervention.")
        if self.status == "SIMULATED":
            if payload.get("baseline_outcome") is None or payload.get("intervention_outcome") is None or payload.get("estimated_difference") is None:
                raise ValueError("A SIMULATED report must preserve its outcome summaries and estimated difference.")
        elif payload.get("baseline_outcome") is not None or payload.get("intervention_outcome") is not None or payload.get("estimated_difference") is not None:
            raise ValueError("ABSTAINED and UNSUPPORTED reports must not contain simulated outcome summaries.")

    @classmethod
    def from_report(
        cls,
        *,
        run_id: str,
        investigation_id: str,
        investigation_revision: int,
        dataset_id: str,
        dataset_fingerprint: str,
        specification_id: str,
        specification_version: str,
        discovery_report_id: str,
        graph_snapshot_id: str | None,
        report: ModelBasedSimulationReport,
        graph_fingerprint: str,
        created_at: datetime | None = None,
    ) -> "ObservationalSimulationRun":
        if not isinstance(report, ModelBasedSimulationReport):
            raise TypeError("report must be a ModelBasedSimulationReport.")
        payload = report.to_dict()
        return cls(
            run_id=run_id,
            investigation_id=investigation_id,
            investigation_revision=investigation_revision,
            dataset_id=dataset_id,
            dataset_fingerprint=dataset_fingerprint,
            specification_id=specification_id,
            specification_version=specification_version,
            discovery_report_id=discovery_report_id,
            graph_snapshot_id=graph_snapshot_id,
            status=report.status,
            created_at=created_at or datetime.now(timezone.utc),
            report=payload,
            report_fingerprint=observational_report_fingerprint(payload),
            graph_fingerprint=_fingerprint(graph_fingerprint, "graph_fingerprint"),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "prediction_kind": self.prediction_kind,
            "graph_origin": self.graph_origin,
            "investigation_id": self.investigation_id,
            "investigation_revision": self.investigation_revision,
            "dataset_id": self.dataset_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "specification_id": self.specification_id,
            "specification_version": self.specification_version,
            "discovery_report_id": self.discovery_report_id,
            "graph_snapshot_id": self.graph_snapshot_id,
            "graph_fingerprint": self.graph_fingerprint,
            "graph_fingerprint_status": "AVAILABLE" if self.graph_fingerprint is not None else "UNAVAILABLE_LEGACY",
            "status": self.status,
            "created_at": self.created_at.isoformat(),
            "report": _thaw_json(self.report),
            "report_fingerprint": self.report_fingerprint,
        }


class ObservationalSimulationRunStore:
    """Dedicated append-only table for native observational simulation reports.

    This store shares the configured prediction-run database file with
    ``PredictionRunStore`` so both run kinds can enforce one global run-ID
    namespace within a transaction.
    """

    def __init__(self, database_path: str | Path | None = None) -> None:
        if database_path is not None and str(database_path) == ":memory:":
            raise ValueError("Observational simulation run storage requires a filesystem database path.")
        self.path = Path(database_path).expanduser().resolve() if database_path is not None else default_prediction_run_database_path()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()
        except ObservationalSimulationRunStoreError:
            raise
        except (OSError, sqlite3.Error) as exc:
            raise ObservationalSimulationRunStoreError("Could not initialize observational simulation run storage.") from exc

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    @staticmethod
    def _table_exists(connection: sqlite3.Connection, table: str) -> bool:
        return connection.execute("SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?", (table,)).fetchone() is not None

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = FULL")
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute("CREATE TABLE IF NOT EXISTS observational_simulation_store_meta (schema_version TEXT NOT NULL)")
                versions = connection.execute("SELECT schema_version FROM observational_simulation_store_meta").fetchall()
                if not versions:
                    connection.execute("INSERT INTO observational_simulation_store_meta(schema_version) VALUES (?)", (str(_SCHEMA_VERSION),))
                elif len(versions) != 1:
                    raise ObservationalSimulationRunStoreError("Observational run store schema metadata is corrupt.")
                else:
                    try:
                        version = int(versions[0]["schema_version"])
                    except (TypeError, ValueError) as exc:
                        raise ObservationalSimulationRunStoreError("Observational run store schema version is malformed.") from exc
                    if version == 1:
                        if not self._table_exists(connection, "observational_simulation_runs"):
                            raise ObservationalSimulationRunStoreError("Schema-v1 observational run table is missing.")
                        columns = {row["name"] for row in connection.execute("PRAGMA table_info(observational_simulation_runs)").fetchall()}
                        expected_v1 = {
                            "run_id", "prediction_kind", "graph_origin", "investigation_id", "investigation_revision",
                            "dataset_id", "dataset_fingerprint", "specification_id", "specification_version",
                            "discovery_report_id", "graph_snapshot_id", "status", "created_at", "report_json",
                            "report_fingerprint", "record_fingerprint",
                        }
                        if columns != expected_v1:
                            raise ObservationalSimulationRunStoreError("Schema-v1 observational run database layout is incompatible.")
                        # Historical runs have no recoverable execution-time graph
                        # fingerprint. Add a nullable column and leave old records
                        # explicitly unavailable rather than deriving a current hash.
                        connection.execute("ALTER TABLE observational_simulation_runs ADD COLUMN graph_fingerprint TEXT")
                        connection.execute("UPDATE observational_simulation_store_meta SET schema_version = ?", (str(_SCHEMA_VERSION),))
                    elif version != _SCHEMA_VERSION:
                        raise ObservationalSimulationRunStoreError(f"Unsupported observational run store schema version {version}.")
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS observational_simulation_runs (
                        run_id TEXT PRIMARY KEY,
                        prediction_kind TEXT NOT NULL,
                        graph_origin TEXT NOT NULL,
                        investigation_id TEXT NOT NULL,
                        investigation_revision INTEGER NOT NULL,
                        dataset_id TEXT NOT NULL,
                        dataset_fingerprint TEXT NOT NULL,
                        specification_id TEXT NOT NULL,
                        specification_version TEXT NOT NULL,
                        discovery_report_id TEXT NOT NULL,
                        graph_snapshot_id TEXT,
                        status TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        report_json TEXT NOT NULL,
                        report_fingerprint TEXT NOT NULL,
                        record_fingerprint TEXT NOT NULL,
                        graph_fingerprint TEXT
                    )"""
                )
                connection.execute("CREATE INDEX IF NOT EXISTS idx_observational_runs_investigation ON observational_simulation_runs(investigation_id, investigation_revision, created_at, run_id)")
                connection.execute("CREATE TRIGGER IF NOT EXISTS observational_runs_no_update BEFORE UPDATE ON observational_simulation_runs BEGIN SELECT RAISE(ABORT, 'observational simulation runs are immutable'); END")
                connection.execute("CREATE TRIGGER IF NOT EXISTS observational_runs_no_delete BEFORE DELETE ON observational_simulation_runs BEGIN SELECT RAISE(ABORT, 'observational simulation runs are immutable'); END")
                expected = {
                    "run_id", "prediction_kind", "graph_origin", "investigation_id", "investigation_revision",
                    "dataset_id", "dataset_fingerprint", "specification_id", "specification_version",
                    "discovery_report_id", "graph_snapshot_id", "status", "created_at", "report_json", "report_fingerprint", "record_fingerprint", "graph_fingerprint",
                }
                actual = {row["name"] for row in connection.execute("PRAGMA table_info(observational_simulation_runs)").fetchall()}
                if actual != expected:
                    raise ObservationalSimulationRunStoreError("Observational run database schema does not match the supported layout.")
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def register(self, run: ObservationalSimulationRun) -> str:
        if not isinstance(run, ObservationalSimulationRun):
            raise TypeError("run must be an ObservationalSimulationRun.")
        if run.graph_fingerprint is None:
            raise ValueError("New observational runs require an execution-time graph_fingerprint.")
        try:
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    if self._table_exists(connection, "conditional_prediction_runs") and connection.execute(
                        "SELECT 1 FROM conditional_prediction_runs WHERE run_id = ?", (run.run_id,)
                    ).fetchone() is not None:
                        raise DuplicateObservationalSimulationRunError(f"Prediction run ID {run.run_id!r} already exists.")
                    payload = run.to_dict()
                    record_fingerprint = _record_fingerprint(payload)
                    connection.execute(
                        """INSERT INTO observational_simulation_runs(
                            run_id, prediction_kind, graph_origin, investigation_id, investigation_revision,
                            dataset_id, dataset_fingerprint, specification_id, specification_version,
                            discovery_report_id, graph_snapshot_id, status, created_at, report_json, report_fingerprint,
                            record_fingerprint, graph_fingerprint
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (run.run_id, run.prediction_kind, run.graph_origin, run.investigation_id,
                         run.investigation_revision, run.dataset_id, run.dataset_fingerprint,
                         run.specification_id, run.specification_version, run.discovery_report_id,
                         run.graph_snapshot_id, run.status, run.created_at.isoformat(),
                         _canonical_json(payload["report"]), run.report_fingerprint, record_fingerprint,
                         run.graph_fingerprint),
                    )
                    connection.commit()
                except DuplicateObservationalSimulationRunError:
                    connection.rollback()
                    raise
                except sqlite3.IntegrityError as exc:
                    connection.rollback()
                    if "run_id" in str(exc).lower() or "unique constraint" in str(exc).lower():
                        raise DuplicateObservationalSimulationRunError(f"Prediction run ID {run.run_id!r} already exists.") from exc
                    raise
                except Exception:
                    connection.rollback()
                    raise
            return run.run_id
        except DuplicateObservationalSimulationRunError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise ObservationalSimulationRunStoreError("Could not persist the observational simulation run.") from exc

    @staticmethod
    def _decode(row: sqlite3.Row) -> ObservationalSimulationRun:
        try:
            report = json.loads(row["report_json"], parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            run = ObservationalSimulationRun(
                run_id=row["run_id"], investigation_id=row["investigation_id"],
                investigation_revision=row["investigation_revision"], dataset_id=row["dataset_id"],
                dataset_fingerprint=row["dataset_fingerprint"], specification_id=row["specification_id"],
                specification_version=row["specification_version"], discovery_report_id=row["discovery_report_id"],
                graph_snapshot_id=row["graph_snapshot_id"], status=row["status"],
                created_at=datetime.fromisoformat(row["created_at"]), report=report,
                report_fingerprint=row["report_fingerprint"], prediction_kind=row["prediction_kind"],
                graph_origin=row["graph_origin"], graph_fingerprint=row["graph_fingerprint"],
            )
            if _canonical_json(run.to_dict()["report"]) != row["report_json"]:
                raise ValueError("Stored report is not canonical JSON.")
            metadata_payload = run.to_dict()
            if run.graph_fingerprint is None:
                # Schema-v1 hashes did not contain graph fingerprint fields.
                # Validate the exact old envelope while reporting the missing
                # historical metadata as unavailable on the loaded model.
                metadata_payload.pop("graph_fingerprint")
                metadata_payload.pop("graph_fingerprint_status")
            if _record_fingerprint(metadata_payload) != row["record_fingerprint"]:
                raise ValueError("Stored provenance or run metadata fingerprint does not match.")
            return run
        except (KeyError, TypeError, ValueError, OverflowError, json.JSONDecodeError) as exc:
            raise ObservationalSimulationRunStoreError(f"Stored observational run {row['run_id']!r} is corrupt or inconsistent.") from exc

    def get(self, run_id: str) -> ObservationalSimulationRun | None:
        try:
            with closing(self._connect()) as connection:
                row = connection.execute("SELECT * FROM observational_simulation_runs WHERE run_id = ?", (run_id,)).fetchone()
            return self._decode(row) if row is not None else None
        except ObservationalSimulationRunStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise ObservationalSimulationRunStoreError("Could not retrieve the observational simulation run.") from exc

    def list_by_investigation(self, investigation_id: str) -> tuple[ObservationalSimulationRun, ...]:
        try:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    "SELECT * FROM observational_simulation_runs WHERE investigation_id = ? ORDER BY investigation_revision, created_at, run_id",
                    (investigation_id,),
                ).fetchall()
            return tuple(self._decode(row) for row in rows)
        except ObservationalSimulationRunStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise ObservationalSimulationRunStoreError("Could not list observational simulation runs.") from exc

    def close(self) -> None:
        """Each operation owns and closes its SQLite connection."""

