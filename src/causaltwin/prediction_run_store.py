"""Append-only local persistence for complete conditional prediction runs."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
from types import MappingProxyType
from typing import Any, Literal

_SCHEMA_VERSION = 1
_RUN_ID = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_FINGERPRINT = re.compile(r"^[0-9a-f]{64}$")
_STATUSES = {"CONDITIONALLY_PREDICTED", "ABSTAINED", "UNSUPPORTED"}
_EVIDENCE_CLASSIFICATION = "model_based_prediction_conditional_on_engineer_declared_graph_and_observationally_fitted_mechanisms"
_REPORT_FIELDS = {
    "status", "provenance", "treatment", "outcome", "baseline_value", "target_value",
    "row_window", "row_count", "mechanism_diagnostics", "intervention_assigned_nodes",
    "regime_diagnostic", "baseline_outcome", "target_outcome", "paired_difference",
    "evidence_classification", "actual_intervention_executed", "uncertainty", "reasons",
    "engineer_assumptions", "model_assumptions", "limitations",
}


class PredictionRunStoreError(RuntimeError):
    """A prediction run is corrupt or cannot be safely persisted."""


class DuplicatePredictionRunError(ValueError):
    """An immutable prediction run ID already exists."""


def _freeze_json(value: Any, path: str = "report") -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} contains a non-finite number.")
        return value
    if isinstance(value, Mapping):
        if any(not isinstance(key, str) for key in value):
            raise ValueError(f"{path} keys must be strings.")
        return MappingProxyType({key: _freeze_json(item, f"{path}.{key}") for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, f"{path}[]") for item in value)
    raise TypeError(f"{path} contains unsupported value type {type(value).__name__}.")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Prediction run data must be strict JSON.") from exc


def _report_fingerprint(report: Mapping[str, Any]) -> str:
    return hashlib.sha256(_canonical_json(report).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class ConditionalPredictionRun:
    """Immutable persisted report with its investigation and graph provenance."""

    run_id: str
    investigation_id: str
    investigation_revision: int
    dataset_id: str
    dataset_fingerprint: str
    specification_id: str
    specification_version: str
    graph_id: str
    graph_version: str
    graph_fingerprint: str
    graph_origin: Literal["ENGINEER_DECLARED"]
    treatment: str | None
    outcome: str | None
    baseline_value: float | None
    target_value: float | None
    created_at: datetime
    report: Mapping[str, Any]
    report_fingerprint: str

    def __post_init__(self) -> None:
        for name in ("run_id", "investigation_id", "graph_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _RUN_ID.fullmatch(value):
                raise ValueError(f"{name} must be a stable identifier.")
        if isinstance(self.investigation_revision, bool) or not isinstance(self.investigation_revision, int) or self.investigation_revision < 1:
            raise ValueError("investigation_revision must be a positive integer.")
        for name in ("dataset_id", "specification_id", "specification_version", "graph_version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip() or value != value.strip():
                raise ValueError(f"{name} must be a non-empty string without surrounding whitespace.")
        for name in ("dataset_fingerprint", "graph_fingerprint", "report_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or not _FINGERPRINT.fullmatch(value):
                raise ValueError(f"{name} must be a lowercase SHA-256 digest.")
        if self.graph_origin != "ENGINEER_DECLARED":
            raise ValueError("graph_origin must be ENGINEER_DECLARED for conditional prediction runs.")
        for name in ("treatment", "outcome"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string or None.")
        for name in ("baseline_value", "target_value"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                    raise ValueError(f"{name} must be finite or None.")
                object.__setattr__(self, name, float(value))
        if not isinstance(self.created_at, datetime) or self.created_at.utcoffset() is None:
            raise ValueError("created_at must be timezone-aware.")
        object.__setattr__(self, "created_at", self.created_at.astimezone(timezone.utc))
        if not isinstance(self.report, Mapping):
            raise TypeError("report must be a serialized report mapping.")
        frozen_report = _freeze_json(self.report)
        object.__setattr__(self, "report", frozen_report)
        report = _thaw_json(frozen_report)
        if not _REPORT_FIELDS.issubset(report):
            raise ValueError("report is missing required ConditionalPredictionReport fields.")
        if _report_fingerprint(report) != self.report_fingerprint:
            raise ValueError("report_fingerprint does not match the serialized report.")
        report_provenance = report.get("provenance")
        expected_provenance = {
            "dataset_id": self.dataset_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "specification_id": self.specification_id,
            "specification_version": self.specification_version,
            "engineer_graph_id": self.graph_id,
            "engineer_graph_version": self.graph_version,
            "engineer_graph_fingerprint": self.graph_fingerprint,
            "graph_origin": self.graph_origin,
        }
        expected_inputs = {
            "treatment": self.treatment,
            "outcome": self.outcome,
            "baseline_value": self.baseline_value,
            "target_value": self.target_value,
        }
        if report.get("status") not in _STATUSES:
            raise ValueError("report has an unsupported conditional prediction status.")
        if not isinstance(report_provenance, Mapping) or any(
            report_provenance.get(key) != value for key, value in expected_provenance.items()
        ) or any(report.get(key) != value for key, value in expected_inputs.items()):
            raise ValueError("Prediction run fields do not match report provenance and inputs.")
        if report.get("actual_intervention_executed") is not False:
            raise ValueError("A conditional prediction run cannot claim an executed intervention.")
        if report.get("evidence_classification") != _EVIDENCE_CLASSIFICATION:
            raise ValueError("The report evidence classification is not the supported conditional-prediction label.")
        uncertainty = report.get("uncertainty")
        if not isinstance(uncertainty, Mapping) or any(
            uncertainty.get(name) is not False
            for name in ("parameter_uncertainty_quantified", "graph_uncertainty_quantified", "residual_spread_is_confidence_interval")
        ):
            raise ValueError("The report uncertainty declarations are inconsistent with this provider.")
        if report["status"] == "CONDITIONALLY_PREDICTED":
            if report["baseline_outcome"] is None or report["target_outcome"] is None or report["paired_difference"] is None:
                raise ValueError("A predicted report must contain complete outcome summaries and a paired difference.")
        elif report["baseline_outcome"] is not None or report["target_outcome"] is not None or report["paired_difference"] is not None or not report["reasons"]:
            raise ValueError("An abstained or unsupported report must have reasons and no numeric outputs.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "investigation_id": self.investigation_id,
            "investigation_revision": self.investigation_revision,
            "dataset_id": self.dataset_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "specification_id": self.specification_id,
            "specification_version": self.specification_version,
            "graph_id": self.graph_id,
            "graph_version": self.graph_version,
            "graph_fingerprint": self.graph_fingerprint,
            "graph_origin": self.graph_origin,
            "treatment": self.treatment,
            "outcome": self.outcome,
            "baseline_value": self.baseline_value,
            "target_value": self.target_value,
            "created_at": self.created_at.isoformat(),
            "report": _thaw_json(self.report),
            "report_fingerprint": self.report_fingerprint,
        }


def default_prediction_run_database_path() -> Path:
    configured = os.environ.get("CAUSALTWIN_PREDICTION_RUN_DB")
    if configured:
        return Path(configured).expanduser().resolve()
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return (root / "CausalTwin" / "prediction-runs.sqlite3").resolve()
    if os.sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "CausalTwin" / "prediction-runs.sqlite3").resolve()
    root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return (root / "causaltwin" / "prediction-runs.sqlite3").expanduser().resolve()


class PredictionRunStore:
    """SQLite store for immutable complete conditional prediction reports."""

    def __init__(self, database_path: str | Path | None = None) -> None:
        if database_path is not None and str(database_path) == ":memory:":
            raise ValueError("Prediction run storage requires a filesystem database path.")
        self.path = Path(database_path).expanduser().resolve() if database_path is not None else default_prediction_run_database_path()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()
        except PredictionRunStoreError:
            raise
        except (OSError, sqlite3.Error) as exc:
            raise PredictionRunStoreError("Could not initialize prediction run storage.") from exc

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
            if version not in (0, _SCHEMA_VERSION):
                raise PredictionRunStoreError(f"Unsupported prediction run schema version {version}.")
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS conditional_prediction_runs (
                        run_id TEXT PRIMARY KEY,
                        investigation_id TEXT NOT NULL,
                        investigation_revision INTEGER NOT NULL,
                        dataset_id TEXT NOT NULL,
                        dataset_fingerprint TEXT NOT NULL,
                        specification_id TEXT NOT NULL,
                        specification_version TEXT NOT NULL,
                        graph_id TEXT NOT NULL,
                        graph_version TEXT NOT NULL,
                        graph_fingerprint TEXT NOT NULL,
                        graph_origin TEXT NOT NULL,
                        treatment TEXT,
                        outcome TEXT,
                        baseline_value REAL,
                        target_value REAL,
                        created_at TEXT NOT NULL,
                        report_json TEXT NOT NULL,
                        report_fingerprint TEXT NOT NULL
                    )"""
                )
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_prediction_runs_investigation ON conditional_prediction_runs(investigation_id, investigation_revision, created_at, run_id)"
                )
                connection.execute("""CREATE TRIGGER IF NOT EXISTS prediction_runs_no_update BEFORE UPDATE ON conditional_prediction_runs BEGIN SELECT RAISE(ABORT, 'prediction runs are immutable'); END""")
                connection.execute("""CREATE TRIGGER IF NOT EXISTS prediction_runs_no_delete BEFORE DELETE ON conditional_prediction_runs BEGIN SELECT RAISE(ABORT, 'prediction runs are immutable'); END""")
                expected_columns = {
                    "run_id", "investigation_id", "investigation_revision", "dataset_id", "dataset_fingerprint",
                    "specification_id", "specification_version", "graph_id", "graph_version", "graph_fingerprint",
                    "graph_origin", "treatment", "outcome", "baseline_value", "target_value", "created_at",
                    "report_json", "report_fingerprint",
                }
                actual_columns = {
                    row["name"] for row in connection.execute("PRAGMA table_info(conditional_prediction_runs)").fetchall()
                }
                if actual_columns != expected_columns:
                    raise PredictionRunStoreError("Prediction run database schema does not match the supported layout.")
                connection.execute(f"PRAGMA user_version = {_SCHEMA_VERSION}")
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def register(self, run: ConditionalPredictionRun) -> str:
        if not isinstance(run, ConditionalPredictionRun):
            raise TypeError("run must be a ConditionalPredictionRun.")
        payload = run.to_dict()
        report_json = _canonical_json(payload["report"])
        try:
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    # Both run types share one configured SQLite file and one
                    # run-ID namespace. Checking inside BEGIN IMMEDIATE makes
                    # cross-type duplicate prevention atomic with either insert.
                    observational_table = connection.execute(
                        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
                        ("observational_simulation_runs",),
                    ).fetchone()
                    if observational_table is not None and connection.execute(
                        "SELECT 1 FROM observational_simulation_runs WHERE run_id = ?", (run.run_id,)
                    ).fetchone() is not None:
                        raise DuplicatePredictionRunError(f"Prediction run ID {run.run_id!r} already exists.")
                    connection.execute(
                        """INSERT INTO conditional_prediction_runs(
                            run_id, investigation_id, investigation_revision, dataset_id, dataset_fingerprint,
                            specification_id, specification_version, graph_id, graph_version, graph_fingerprint, graph_origin, treatment, outcome,
                            baseline_value, target_value, created_at, report_json, report_fingerprint
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                        (run.run_id, run.investigation_id, run.investigation_revision, run.dataset_id,
                         run.dataset_fingerprint, run.specification_id, run.specification_version,
                         run.graph_id, run.graph_version, run.graph_fingerprint,
                         run.graph_origin, run.treatment, run.outcome, run.baseline_value, run.target_value,
                         run.created_at.isoformat(), report_json, run.report_fingerprint),
                    )
                    connection.commit()
                except DuplicatePredictionRunError:
                    connection.rollback()
                    raise
                except sqlite3.IntegrityError as exc:
                    connection.rollback()
                    if "run_id" in str(exc).lower() or "unique constraint" in str(exc).lower():
                        raise DuplicatePredictionRunError(f"Prediction run ID {run.run_id!r} already exists.") from exc
                    raise
                except Exception:
                    connection.rollback()
                    raise
            return run.run_id
        except DuplicatePredictionRunError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise PredictionRunStoreError("Could not persist the conditional prediction run.") from exc

    @staticmethod
    def _decode(row: sqlite3.Row) -> ConditionalPredictionRun:
        try:
            report = json.loads(row["report_json"], parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            run = ConditionalPredictionRun(
                run_id=row["run_id"], investigation_id=row["investigation_id"],
                investigation_revision=row["investigation_revision"], dataset_id=row["dataset_id"],
                dataset_fingerprint=row["dataset_fingerprint"], graph_id=row["graph_id"],
                specification_id=row["specification_id"], specification_version=row["specification_version"],
                graph_version=row["graph_version"], graph_fingerprint=row["graph_fingerprint"],
                graph_origin=row["graph_origin"], treatment=row["treatment"], outcome=row["outcome"],
                baseline_value=row["baseline_value"], target_value=row["target_value"],
                created_at=datetime.fromisoformat(row["created_at"]), report=report,
                report_fingerprint=row["report_fingerprint"],
            )
            if _canonical_json(run.to_dict()["report"]) != row["report_json"]:
                raise ValueError("Stored report is not canonical JSON.")
            return run
        except (KeyError, TypeError, ValueError, OverflowError, json.JSONDecodeError) as exc:
            raise PredictionRunStoreError(f"Stored prediction run {row['run_id']!r} is corrupt or inconsistent.") from exc

    def get(self, run_id: str) -> ConditionalPredictionRun | None:
        try:
            with closing(self._connect()) as connection:
                row = connection.execute("SELECT * FROM conditional_prediction_runs WHERE run_id = ?", (run_id,)).fetchone()
            return self._decode(row) if row is not None else None
        except PredictionRunStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise PredictionRunStoreError("Could not retrieve the conditional prediction run.") from exc

    def list_by_investigation(self, investigation_id: str) -> tuple[ConditionalPredictionRun, ...]:
        try:
            with closing(self._connect()) as connection:
                rows = connection.execute(
                    "SELECT * FROM conditional_prediction_runs WHERE investigation_id = ? ORDER BY investigation_revision, created_at, run_id",
                    (investigation_id,),
                ).fetchall()
            return tuple(self._decode(row) for row in rows)
        except PredictionRunStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise PredictionRunStoreError("Could not list conditional prediction runs.") from exc

    def close(self) -> None:
        """Each operation owns its SQLite connection; retained for lifecycle symmetry."""

