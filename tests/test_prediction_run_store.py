from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import sqlite3

import pytest

from causaltwin.prediction_run_store import (
    ConditionalPredictionRun,
    DuplicatePredictionRunError,
    PredictionRunStore,
    PredictionRunStoreError,
)
from causaltwin.simulation.conditional_prediction import (
    ConditionalPredictionReport,
    MechanismDiagnostic,
    PredictionReason,
)

DATA_FP = "a" * 64
GRAPH_FP = "b" * 64


def _report(status: str = "CONDITIONALLY_PREDICTED") -> ConditionalPredictionReport:
    common = dict(
        status=status,
        dataset_id="ds_prediction",
        dataset_fingerprint=DATA_FP,
        specification_id="prediction_spec",
        specification_version="1",
        engineer_graph_id="prediction_graph",
        engineer_graph_version="1",
        engineer_graph_fingerprint=GRAPH_FP,
        treatment="input",
        outcome="failure",
        baseline_value=1.0,
        target_value=0.5,
        row_window=(0, 12) if status == "CONDITIONALLY_PREDICTED" else None,
        row_count=12 if status == "CONDITIONALLY_PREDICTED" else None,
        mechanism_diagnostics=(MechanismDiagnostic("failure", "binary", "logistic_irls", {"n": 12, "converged": True}),),
        engineer_assumptions=("The edge direction was declared by an engineer.",),
        model_assumptions=("Residual innovations are resampled empirically.",),
        limitations=("Graph and parameter uncertainty are not quantified.",),
    )
    if status == "CONDITIONALLY_PREDICTED":
        return ConditionalPredictionReport(
            **common,
            baseline_outcome={"mean": 0.4, "event_rate": 0.4},
            target_outcome={"mean": 0.2, "event_rate": 0.2},
            paired_difference=-0.2,
        )
    return ConditionalPredictionReport(
        **common,
        reasons=(PredictionReason("GATE", "A conservative gate prevented prediction."),),
    )


def _run(report: ConditionalPredictionReport, run_id: str = "run_alpha") -> ConditionalPredictionRun:
    payload = report.to_dict()
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return ConditionalPredictionRun(
        run_id=run_id,
        investigation_id="inv_prediction",
        investigation_revision=3,
        dataset_id=report.dataset_id,
        dataset_fingerprint=report.dataset_fingerprint,
        specification_id=report.specification_id,
        specification_version=report.specification_version,
        graph_id=report.engineer_graph_id,
        graph_version=report.engineer_graph_version,
        graph_fingerprint=report.engineer_graph_fingerprint,
        graph_origin="ENGINEER_DECLARED",
        treatment=report.treatment,
        outcome=report.outcome,
        baseline_value=report.baseline_value,
        target_value=report.target_value,
        created_at=datetime(2026, 2, 3, tzinfo=timezone.utc),
        report=payload,
        report_fingerprint=hashlib.sha256(encoded.encode("utf-8")).hexdigest(),
    )


@pytest.mark.parametrize("status", ["CONDITIONALLY_PREDICTED", "ABSTAINED", "UNSUPPORTED"])
def test_persists_complete_report_and_round_trips_across_restart(tmp_path, status):
    path = tmp_path / "prediction-runs.sqlite3"
    original = _run(_report(status))
    store = PredictionRunStore(path)
    assert store.register(original) == original.run_id
    store.close()

    reopened = PredictionRunStore(path)
    restored = reopened.get(original.run_id)
    assert restored is not None
    assert restored.to_dict() == original.to_dict()
    assert restored.report["status"] == status
    if status != "CONDITIONALLY_PREDICTED":
        assert restored.report["baseline_outcome"] is None
        assert restored.report["reasons"][0]["code"] == "GATE"
    else:
        assert restored.report["mechanism_diagnostics"][0]["diagnostics"]["converged"] is True


def test_run_ids_are_independent_of_report_fingerprint_and_duplicates_are_rejected(tmp_path):
    store = PredictionRunStore(tmp_path / "runs.sqlite3")
    report = _report()
    first = _run(report, "run_one")
    second = _run(report, "run_two")
    assert first.report_fingerprint == second.report_fingerprint
    assert first.run_id != second.run_id
    store.register(first)
    store.register(second)
    with pytest.raises(DuplicatePredictionRunError):
        store.register(first)
    assert [item.run_id for item in store.list_by_investigation("inv_prediction")] == ["run_one", "run_two"]


def test_retrieval_detects_report_payload_fingerprint_corruption(tmp_path):
    path = tmp_path / "corrupt.sqlite3"
    store = PredictionRunStore(path)
    run = _run(_report())
    store.register(run)
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TRIGGER prediction_runs_no_update")
        connection.execute(
            "UPDATE conditional_prediction_runs SET report_json = ? WHERE run_id = ?",
            ('{"status":"ABSTAINED"}', run.run_id),
        )
    with pytest.raises(PredictionRunStoreError, match="corrupt or inconsistent"):
        store.get(run.run_id)


def test_run_record_rejects_fingerprint_and_provenance_mismatch():
    report = _report("ABSTAINED")
    with pytest.raises(ValueError, match="report_fingerprint"):
        _run(report).__class__(**{**_run(report).__dict__, "report_fingerprint": "0" * 64})
    run = _run(report)
    with pytest.raises(ValueError, match="provenance and inputs"):
        ConditionalPredictionRun(**{**run.__dict__, "graph_id": "another_graph"})


def test_configured_store_path_and_atomic_insert_failure(tmp_path, monkeypatch):
    path = tmp_path / "configured.sqlite3"
    monkeypatch.setenv("CAUSALTWIN_PREDICTION_RUN_DB", str(path))
    store = PredictionRunStore()
    assert store.path == path.resolve()
    run = _run(_report())
    with sqlite3.connect(path) as connection:
        connection.execute(
            "CREATE TRIGGER reject_prediction_insert BEFORE INSERT ON conditional_prediction_runs "
            "BEGIN SELECT RAISE(ABORT, 'forced insert failure'); END"
        )
    with pytest.raises(PredictionRunStoreError):
        store.register(run)
    with sqlite3.connect(path) as connection:
        assert connection.execute("SELECT COUNT(*) FROM conditional_prediction_runs").fetchone()[0] == 0
