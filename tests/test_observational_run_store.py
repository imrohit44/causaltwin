from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import sqlite3

import pytest

from causaltwin.observational_run_store import (
    DuplicateObservationalSimulationRunError,
    ObservationalSimulationRun,
    ObservationalSimulationRunStore,
    ObservationalSimulationRunStoreError,
    new_observational_run_id,
    observational_report_fingerprint,
)
from causaltwin.prediction_run_store import _canonical_json
from causaltwin.prediction_run_store import (
    ConditionalPredictionRun,
    DuplicatePredictionRunError,
    PredictionRunStore,
)
from causaltwin.simulation.conditional_prediction import (
    ConditionalPredictionReport,
    MechanismDiagnostic,
    PredictionReason,
)
from causaltwin.simulation.generic import ModelBasedSimulationReport

DATA_FP = "a" * 64


def _report(status: str = "SIMULATED") -> ModelBasedSimulationReport:
    common = dict(
        status=status,
        treatment="coolant_setpoint",
        outcome="failure",
        target_value=24.0,
        baseline_value=28.0,
        graph_provenance={"algorithm": "pc", "orientation_provenance": "observational discovery"},
        assumptions=("The fitted graph is used as a model assumption.",),
        actual_intervention_executed=False,
    )
    if status == "SIMULATED":
        return ModelBasedSimulationReport(
            **common,
            reasons=(),
            limitations=("This is not an executed intervention.",),
            baseline_outcome={"mean": 0.4, "std": 0.1},
            intervention_outcome={"mean": 0.2, "std": 0.08},
            estimated_difference=-0.2,
            paired_difference_distribution={"n_simulations": 50, "mean": -0.2},
            uncertainty={"status": "NOT_ESTIMATED"},
            mechanisms=({"variable": "failure", "method": "logistic_irls"},),
            identification={"status": "IDENTIFIED"},
            support_gate={"status": "SUPPORTED"},
            simulation_metadata={"seed": 42},
        )
    return ModelBasedSimulationReport(
        **common,
        reasons=("A conservative gate prevented simulation.",),
        limitations=("No outcome was simulated.",),
    )


def _run(status: str = "SIMULATED", run_id: str = "observation_run_a", *, snapshot_id: str | None = None, graph_fingerprint: str = "e" * 64):
    return ObservationalSimulationRun.from_report(
        run_id=run_id,
        investigation_id="inv_observational",
        investigation_revision=2,
        dataset_id="ds_observational",
        dataset_fingerprint=DATA_FP,
        specification_id="factory_spec",
        specification_version="1",
        discovery_report_id="discovery_report_7",
        graph_snapshot_id=snapshot_id,
        report=_report(status),
        graph_fingerprint=graph_fingerprint,
        created_at=datetime(2026, 3, 4, tzinfo=timezone.utc),
    )


def _engineer_run(run_id: str) -> ConditionalPredictionRun:
    report = ConditionalPredictionReport(
        status="ABSTAINED",
        dataset_id="ds_engineer", dataset_fingerprint="b" * 64,
        specification_id="engineer_spec", specification_version="1",
        engineer_graph_id="engineer_graph", engineer_graph_version="1",
        engineer_graph_fingerprint="c" * 64,
        treatment="input", outcome="failure", baseline_value=1.0, target_value=0.0,
        reasons=(PredictionReason("GATE", "Not enough support."),),
            row_window=None, row_count=None,
        mechanism_diagnostics=(MechanismDiagnostic("failure", "binary", "logistic_irls", {"n": 20}),),
        engineer_assumptions=("Declared edge direction.",),
        model_assumptions=("Observational mechanisms.",),
        limitations=("No real intervention was executed.",),
    )
    payload = report.to_dict()
    return ConditionalPredictionRun(
        run_id=run_id, investigation_id="inv_engineer", investigation_revision=1,
        dataset_id=report.dataset_id, dataset_fingerprint=report.dataset_fingerprint,
        specification_id=report.specification_id, specification_version=report.specification_version,
        graph_id=report.engineer_graph_id, graph_version=report.engineer_graph_version,
        graph_fingerprint=report.engineer_graph_fingerprint, graph_origin="ENGINEER_DECLARED",
        treatment=report.treatment, outcome=report.outcome,
        baseline_value=report.baseline_value, target_value=report.target_value,
        created_at=datetime(2026, 3, 4, tzinfo=timezone.utc), report=payload,
        report_fingerprint=observational_report_fingerprint(payload),
    )


@pytest.mark.parametrize("status", ["SIMULATED", "ABSTAINED", "UNSUPPORTED"])
def test_native_status_and_complete_report_round_trip(tmp_path, status):
    path = tmp_path / "runs.sqlite3"
    run = _run(status, snapshot_id="snapshot_5")
    store = ObservationalSimulationRunStore(path)
    assert store.register(run) == run.run_id
    store.close()

    loaded = ObservationalSimulationRunStore(path).get(run.run_id)
    assert loaded is not None
    assert loaded.to_dict() == run.to_dict()
    assert loaded.status == status
    assert loaded.graph_origin == "OBSERVATIONAL_DISCOVERY"
    assert loaded.prediction_kind == "OBSERVATIONAL_MODEL_SIMULATION"
    assert loaded.report == run.report
    if status != "SIMULATED":
        assert loaded.report["baseline_outcome"] is None
        assert loaded.report["reasons"]


def test_optional_snapshot_does_not_replace_discovery_report_id():
    run = _run(snapshot_id=None)
    assert run.discovery_report_id == "discovery_report_7"
    assert run.graph_snapshot_id is None
    snapshot_run = _run(run_id="observation_run_b", snapshot_id="snapshot_9")
    assert snapshot_run.discovery_report_id == "discovery_report_7"
    assert snapshot_run.graph_snapshot_id == "snapshot_9"


def test_payload_fingerprint_and_canonical_payload_are_checked_on_read(tmp_path):
    path = tmp_path / "tampered.sqlite3"
    store = ObservationalSimulationRunStore(path)
    run = _run()
    store.register(run)
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TRIGGER observational_runs_no_update")
        connection.execute(
            "UPDATE observational_simulation_runs SET report_json = ? WHERE run_id = ?",
            (json.dumps({"status": "ABSTAINED"}), run.run_id),
        )
    with pytest.raises(ObservationalSimulationRunStoreError, match="corrupt or inconsistent"):
        store.get(run.run_id)


def test_stored_provenance_tampering_is_detected(tmp_path):
    path = tmp_path / "provenance-tampered.sqlite3"
    store = ObservationalSimulationRunStore(path)
    run = _run()
    store.register(run)
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TRIGGER observational_runs_no_update")
        connection.execute(
            "UPDATE observational_simulation_runs SET dataset_fingerprint = ? WHERE run_id = ?",
            ("f" * 64, run.run_id),
        )
    with pytest.raises(ObservationalSimulationRunStoreError, match="corrupt or inconsistent"):
        store.get(run.run_id)


@pytest.mark.parametrize(
    "changes",
    [
        {"investigation_revision": 0},
        {"dataset_fingerprint": "bad"},
        {"specification_id": ""},
        {"discovery_report_id": ""},
        {"graph_snapshot_id": "bad id"},
    ],
)
def test_required_provenance_and_lineage_are_validated(changes):
    run = _run()
    with pytest.raises((ValueError, TypeError)):
        ObservationalSimulationRun(**{**run.__dict__, **changes})


def test_report_fingerprint_status_and_prediction_kind_must_match():
    run = _run()
    with pytest.raises(ValueError, match="report_fingerprint"):
        ObservationalSimulationRun(**{**run.__dict__, "report_fingerprint": "0" * 64})
    with pytest.raises(ValueError, match="status"):
        ObservationalSimulationRun(**{**run.__dict__, "status": "ABSTAINED"})
    with pytest.raises(ValueError, match="fixed"):
        ObservationalSimulationRun(**{**run.__dict__, "graph_origin": "ENGINEER_DECLARED"})


def test_immutable_rows_and_atomic_insert_failure(tmp_path):
    path = tmp_path / "immutable.sqlite3"
    store = ObservationalSimulationRunStore(path)
    run = _run()
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TRIGGER reject_observation_insert BEFORE INSERT ON observational_simulation_runs "
            "BEGIN SELECT RAISE(ABORT, 'forced insert failure'); END"
        )
    with pytest.raises(ObservationalSimulationRunStoreError):
        store.register(run)
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM observational_simulation_runs").fetchone()[0] == 0
        connection.execute("DROP TRIGGER reject_observation_insert")
    store.register(run)
    with sqlite3.connect(path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("UPDATE observational_simulation_runs SET status='ABSTAINED' WHERE run_id=?", (run.run_id,))
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("DELETE FROM observational_simulation_runs WHERE run_id=?", (run.run_id,))


def test_ids_are_unique_across_engineer_and_observational_run_types(tmp_path):
    path = tmp_path / "shared-runs.sqlite3"
    engineer = PredictionRunStore(path)
    observational = ObservationalSimulationRunStore(path)
    run_id = "shared_run_id"
    engineer.register(_engineer_run(run_id))
    with pytest.raises(DuplicateObservationalSimulationRunError):
        observational.register(_run(run_id=run_id))

    observation_first_id = "shared_run_id_2"
    observational.register(_run(run_id=observation_first_id))
    with pytest.raises(DuplicatePredictionRunError):
        engineer.register(_engineer_run(observation_first_id))


def test_listing_retrieval_is_isolated_by_investigation(tmp_path):
    store = ObservationalSimulationRunStore(tmp_path / "listing.sqlite3")
    first = _run()
    second = ObservationalSimulationRun.from_report(
        run_id="observation_run_other", investigation_id="inv_other", investigation_revision=1,
        dataset_id="ds_other", dataset_fingerprint="d" * 64,
        specification_id="other_spec", specification_version="2",
        discovery_report_id="discovery_report_other", graph_snapshot_id=None,
        report=_report("ABSTAINED"), graph_fingerprint="f" * 64,
        created_at=datetime(2026, 3, 5, tzinfo=timezone.utc),
    )
    store.register(first)
    store.register(second)
    assert [item.run_id for item in store.list_by_investigation("inv_observational")] == [first.run_id]
    assert [item.run_id for item in store.list_by_investigation("inv_other")] == [second.run_id]
    assert store.get("missing_run") is None


def test_existing_schema_version_one_engineer_records_remain_readable(tmp_path):
    path = tmp_path / "existing-v1.sqlite3"
    engineer = PredictionRunStore(path)
    stored = _engineer_run("engineer_existing")
    engineer.register(stored)
    engineer.close()

    observation = ObservationalSimulationRunStore(path)
    assert observation.register(_run()) == "observation_run_a"
    assert PredictionRunStore(path).get(stored.run_id).to_dict() == stored.to_dict()
    with sqlite3.connect(path) as connection:
        assert connection.execute("PRAGMA user_version").fetchone()[0] == 1
        assert connection.execute("SELECT COUNT(*) FROM conditional_prediction_runs").fetchone()[0] == 1


def test_run_id_generator_is_independent_of_report_fingerprint():
    assert new_observational_run_id() != new_observational_run_id()
    run = _run()
    assert run.report_fingerprint == observational_report_fingerprint(run.report)


def test_store_uses_existing_prediction_run_database_configuration(tmp_path, monkeypatch):
    path = tmp_path / "configured-prediction-runs.sqlite3"
    monkeypatch.setenv("CAUSALTWIN_PREDICTION_RUN_DB", str(path))
    assert ObservationalSimulationRunStore().path == path.resolve()


def test_schema_v1_run_migrates_with_graph_provenance_explicitly_unavailable(tmp_path):
    path = tmp_path / "legacy-observational-v1.sqlite3"
    legacy_source = _run(graph_fingerprint="e" * 64)
    legacy = legacy_source.to_dict()
    legacy.pop("graph_fingerprint")
    legacy.pop("graph_fingerprint_status")
    record_fingerprint = hashlib.sha256(_canonical_json(legacy).encode("utf-8")).hexdigest()
    with sqlite3.connect(path) as connection:
        connection.execute("CREATE TABLE observational_simulation_store_meta (schema_version TEXT NOT NULL)")
        connection.execute("INSERT INTO observational_simulation_store_meta VALUES ('1')")
        connection.execute(
            """CREATE TABLE observational_simulation_runs (
                run_id TEXT PRIMARY KEY, prediction_kind TEXT NOT NULL, graph_origin TEXT NOT NULL,
                investigation_id TEXT NOT NULL, investigation_revision INTEGER NOT NULL,
                dataset_id TEXT NOT NULL, dataset_fingerprint TEXT NOT NULL,
                specification_id TEXT NOT NULL, specification_version TEXT NOT NULL,
                discovery_report_id TEXT NOT NULL, graph_snapshot_id TEXT, status TEXT NOT NULL,
                created_at TEXT NOT NULL, report_json TEXT NOT NULL, report_fingerprint TEXT NOT NULL,
                record_fingerprint TEXT NOT NULL
            )"""
        )
        connection.execute(
            """INSERT INTO observational_simulation_runs VALUES
               (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (legacy_source.run_id, legacy_source.prediction_kind, legacy_source.graph_origin,
             legacy_source.investigation_id, legacy_source.investigation_revision,
             legacy_source.dataset_id, legacy_source.dataset_fingerprint, legacy_source.specification_id,
             legacy_source.specification_version, legacy_source.discovery_report_id,
             legacy_source.graph_snapshot_id, legacy_source.status, legacy_source.created_at.isoformat(),
             _canonical_json(legacy["report"]), legacy_source.report_fingerprint, record_fingerprint),
        )

    store = ObservationalSimulationRunStore(path)
    loaded = store.get(legacy_source.run_id)
    assert loaded is not None
    assert loaded.graph_fingerprint is None
    assert loaded.to_dict()["graph_fingerprint_status"] == "UNAVAILABLE_LEGACY"
    assert loaded.report == legacy_source.report
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT schema_version FROM observational_simulation_store_meta").fetchone()[0] == "2"
        assert connection.execute("SELECT graph_fingerprint FROM observational_simulation_runs").fetchone()[0] is None


def test_new_observational_run_cannot_be_registered_without_execution_graph_fingerprint(tmp_path):
    run = _run()
    legacy_like = ObservationalSimulationRun(**{**run.__dict__, "graph_fingerprint": None})
    store = ObservationalSimulationRunStore(tmp_path / "no-graph-fingerprint.sqlite3")
    with pytest.raises(ValueError, match="execution-time graph_fingerprint"):
        store.register(legacy_like)
