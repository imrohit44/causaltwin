from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.engineer_graph import EngineerDeclaredDAG, EngineerDeclaredEdge
from causaltwin.engineer_graph_store import EngineerGraphStore
from causaltwin.investigation import EngineerDeclaredGraphReference
from causaltwin.investigation_service import (
    InvestigationLineageError,
    InvestigationNotFoundError,
    InvestigationOrchestrator,
    InvestigationReferenceError,
    InvestigationStateConflictError,
    PredictionRunRecordingResult,
)
from causaltwin.investigation_store import InvestigationStore, InvestigationStoreError
from causaltwin.mcp.session import SessionRegistry
from causaltwin.prediction_run_store import PredictionRunStore
from causaltwin.simulation.conditional_prediction import ConditionalPredictionReport, PredictionReason
from causaltwin.specification import DatasetSpecification, VariableSpecification


def _setup(tmp_path):
    rng = np.random.default_rng(51)
    x = rng.normal(size=50)
    data = pd.DataFrame({"input": x, "outcome": 0.6 * x + rng.normal(size=50)})
    spec = DatasetSpecification(
        identifier="run_spec", version="4", domain_identifier="run_test",
        variables=(
            VariableSpecification("input", "Input", ("observed", "actionable"), "continuous",
                                  discovery_eligible=True, estimation_eligible=True, intervention_eligible=True),
            VariableSpecification("outcome", "Outcome", ("observed", "outcome"), "continuous",
                                  discovery_eligible=True, estimation_eligible=True),
        ),
    )
    registry = SessionRegistry()
    dataset_id = registry.register_dataset(data, dataset_id="ds_run_test", specification=spec)
    graph = EngineerDeclaredDAG(
        graph_id="run_graph", version="3", dataset_id=dataset_id,
        variables=("input", "outcome"), edges=(EngineerDeclaredEdge("input", "outcome"),),
        dataset_fingerprint=compute_dataset_fingerprint(data), specification_identifier=spec.identifier,
        specification_version=spec.version, author="engineer", source_reference="design-review",
        declared_at=datetime(2026, 2, 1, tzinfo=timezone.utc), assumptions=("Input affects outcome.",),
    )
    investigations = InvestigationStore(tmp_path / "investigations.sqlite3")
    graphs = EngineerGraphStore(tmp_path / "graphs.sqlite3")
    runs = PredictionRunStore(tmp_path / "runs.sqlite3")
    graphs.register(graph)
    service = InvestigationOrchestrator(registry, investigations, graphs, prediction_run_store=runs)
    investigation = service.create(dataset_id, "Investigate the outcome", investigation_id="inv_run_test", actor="engineer", source="test")
    reference = EngineerDeclaredGraphReference(
        dataset_id=dataset_id, dataset_fingerprint=graph.dataset_fingerprint,
        specification_id=spec.identifier, specification_version=spec.version,
        graph_id=graph.graph_id, graph_version=graph.version, graph_fingerprint=graph.fingerprint,
    )
    investigation = service.attach_graph(investigation.investigation_id, reference, actor="engineer", source="test")
    return registry, service, investigations, graphs, runs, data, spec, graph, investigation


def _report(graph, status="CONDITIONALLY_PREDICTED", *, dataset_id="ds_run_test", dataset_fp=None):
    common = dict(
        status=status, dataset_id=dataset_id,
        dataset_fingerprint=dataset_fp or graph.dataset_fingerprint,
        specification_id=graph.specification_identifier,
        specification_version=graph.specification_version,
        engineer_graph_id=graph.graph_id,
        engineer_graph_version=graph.version,
        engineer_graph_fingerprint=graph.fingerprint,
        treatment="input", outcome="outcome", baseline_value=0.0, target_value=1.0,
        row_window=(0, 50) if status == "CONDITIONALLY_PREDICTED" else None,
        row_count=50 if status == "CONDITIONALLY_PREDICTED" else None,
        engineer_assumptions=graph.assumptions,
    )
    if status == "CONDITIONALLY_PREDICTED":
        return ConditionalPredictionReport(
            **common,
            baseline_outcome={"mean": 0.0}, target_outcome={"mean": 0.2}, paired_difference=0.2,
            limitations=("Not a verified real-world effect.",),
        )
    return ConditionalPredictionReport(
        **common,
        reasons=(PredictionReason("REGIME_GATE", "Explicit regime confirmation is required."),),
        limitations=("Predictions are conditional on the declared graph.",),
    )


@pytest.mark.parametrize("status", ["CONDITIONALLY_PREDICTED", "ABSTAINED", "UNSUPPORTED"])
def test_orchestrator_persists_all_statuses_and_complete_reports(tmp_path, status):
    _registry, service, _investigations, _graphs, runs, _data, _spec, graph, investigation = _setup(tmp_path)
    report = _report(graph, status)
    result = service.record_conditional_prediction_run(
        investigation.investigation_id, report, actor="system", source="simulation"
    )
    assert result.status == "RECORDED"
    assert result.run.report["status"] == status
    assert service.get_prediction_run(result.run.run_id).to_dict() == result.run.to_dict()
    assert service.list_prediction_runs(investigation.investigation_id)[0].report["status"] == status
    history_event = service.get_history(investigation.investigation_id)[-1]
    assert history_event.event_type == "CONDITIONAL_PREDICTION_RUN_RECORDED"
    assert history_event.payload["run_id"] == result.run.run_id
    assert history_event.payload["report_fingerprint"] == result.run.report_fingerprint
    assert history_event.payload["status"] == status
    assert history_event.revision == result.run.investigation_revision
    if status != "CONDITIONALLY_PREDICTED":
        assert result.run.report["paired_difference"] is None
        assert result.run.report["reasons"]
    assert runs.get(result.run.run_id) is not None


def test_report_provenance_and_investigation_graph_are_required(tmp_path):
    _registry, service, *_stores, _data, spec, graph, investigation = _setup(tmp_path)
    with pytest.raises(InvestigationNotFoundError):
        service.record_conditional_prediction_run("inv_missing", _report(graph), actor="s", source="test")
    with pytest.raises(InvestigationLineageError):
        service.record_conditional_prediction_run(
            investigation.investigation_id,
            _report(graph, dataset_fp="0" * 64), actor="s", source="test",
        )
    wrong_spec_report = ConditionalPredictionReport(
        status="ABSTAINED", dataset_id=graph.dataset_id,
        dataset_fingerprint=graph.dataset_fingerprint, specification_id="other_spec",
        specification_version=graph.specification_version, engineer_graph_id=graph.graph_id,
        engineer_graph_version=graph.version, engineer_graph_fingerprint=graph.fingerprint,
        treatment="input", outcome="outcome", baseline_value=0.0, target_value=1.0,
        row_window=None, row_count=None,
        reasons=(PredictionReason("SPEC", "Specification mismatch."),),
    )
    with pytest.raises(InvestigationLineageError):
        service.record_conditional_prediction_run(
            investigation.investigation_id, wrong_spec_report, actor="s", source="test"
        )
    wrong_graph = EngineerDeclaredDAG(
        graph_id="different_graph", version=graph.version, dataset_id=graph.dataset_id,
        variables=graph.variables, edges=graph.edges, dataset_fingerprint=graph.dataset_fingerprint,
        specification_identifier=spec.identifier, specification_version=spec.version,
        author=graph.author, source_reference="other", declared_at=graph.declared_at,
        assumptions=graph.assumptions,
    )
    with pytest.raises(InvestigationLineageError):
        service.record_conditional_prediction_run(
            investigation.investigation_id, _report(wrong_graph), actor="s", source="test"
        )


def test_stale_dataset_or_graph_lineage_is_rejected_before_run_persistence(tmp_path, monkeypatch):
    registry, service, _investigations, graph_store, runs, _data, _spec, graph, investigation = _setup(tmp_path)
    report = _report(graph)
    original = registry.get_dataset
    monkeypatch.setattr(registry, "get_dataset", lambda dataset_id: original(dataset_id).assign(outcome=lambda frame: frame.outcome + 1))
    with pytest.raises(InvestigationLineageError):
        service.record_conditional_prediction_run(investigation.investigation_id, report, actor="s", source="test")
    assert runs.list_by_investigation(investigation.investigation_id) == ()

    monkeypatch.undo()
    # Simulate an inconsistent graph store response without mutating its append-only row.
    changed_graph = EngineerDeclaredDAG(
        graph_id=graph.graph_id, version="another", dataset_id=graph.dataset_id,
        variables=graph.variables, edges=graph.edges, dataset_fingerprint=graph.dataset_fingerprint,
        specification_identifier=graph.specification_identifier,
        specification_version=graph.specification_version, author=graph.author,
        source_reference="changed", declared_at=graph.declared_at, assumptions=graph.assumptions,
    )
    monkeypatch.setattr(graph_store, "get", lambda graph_id: changed_graph)
    with pytest.raises(InvestigationLineageError):
        service.record_conditional_prediction_run(investigation.investigation_id, report, actor="s", source="test")
    assert runs.list_by_investigation(investigation.investigation_id) == ()


def test_partial_event_failure_returns_run_and_retry_reconciles_without_duplicates(tmp_path, monkeypatch):
    _registry, service, investigation_store, _graphs, runs, _data, _spec, graph, investigation = _setup(tmp_path)
    report = _report(graph, "ABSTAINED")
    original_append = investigation_store.append_event
    monkeypatch.setattr(investigation_store, "append_event", lambda event: (_ for _ in ()).throw(OSError("simulated event write failure")))
    partial = service.record_conditional_prediction_run(
        investigation.investigation_id, report, actor="system", source="simulation", run_id="retry_run"
    )
    assert partial.status == "PARTIAL_FAILURE"
    assert partial.reconciliation_required is True
    assert partial.run.run_id == "retry_run"
    assert runs.get("retry_run") is not None
    assert service.get_history(investigation.investigation_id)[-1].event_type == "GRAPH_SELECTED"

    monkeypatch.setattr(investigation_store, "append_event", original_append)
    reconciled = service.reconcile_prediction_run("retry_run", actor="system", source="retry")
    assert reconciled.status == "RECORDED"
    assert service.reconcile_prediction_run("retry_run", actor="system", source="retry").event.event_id == reconciled.event.event_id
    assert len(runs.list_by_investigation(investigation.investigation_id)) == 1
    assert sum(event.payload.get("run_id") == "retry_run" for event in service.get_history(investigation.investigation_id)) == 1


def test_same_run_id_retry_rejects_different_report(tmp_path):
    _registry, service, _investigations, _graphs, _runs, _data, _spec, graph, investigation = _setup(tmp_path)
    first = service.record_conditional_prediction_run(
        investigation.investigation_id, _report(graph, "ABSTAINED"), actor="s", source="test", run_id="stable_run"
    )
    assert first.status == "RECORDED"
    with pytest.raises(InvestigationReferenceError):
        service.record_conditional_prediction_run(
            investigation.investigation_id, _report(graph, "UNSUPPORTED"), actor="s", source="test", run_id="stable_run"
        )


def test_retry_handles_event_commit_with_lost_acknowledgement(tmp_path, monkeypatch):
    _registry, service, investigation_store, _graphs, runs, _data, _spec, graph, investigation = _setup(tmp_path)
    report = _report(graph, "ABSTAINED")
    original_append = investigation_store.append_event

    def append_then_raise(event):
        original_append(event)
        raise OSError("acknowledgement was lost after commit")

    monkeypatch.setattr(investigation_store, "append_event", append_then_raise)
    partial = service.record_conditional_prediction_run(
        investigation.investigation_id, report, actor="system", source="simulation", run_id="lost_ack_run"
    )
    assert partial.status == "PARTIAL_FAILURE"
    assert len(service.get_history(investigation.investigation_id)) == 3
    monkeypatch.setattr(investigation_store, "append_event", original_append)

    reconciled = service.reconcile_prediction_run("lost_ack_run", actor="system", source="retry")
    assert reconciled.status == "RECORDED"
    assert reconciled.event.event_id == "prediction_event_lost_ack_run"
    assert len(runs.list_by_investigation(investigation.investigation_id)) == 1
    assert sum(event.event_type == "CONDITIONAL_PREDICTION_RUN_RECORDED" for event in service.get_history(investigation.investigation_id)) == 1


def _persist_partial_run(service, investigation_store, graph, investigation, run_id: str) -> None:
    original_append = investigation_store.append_event
    investigation_store.append_event = lambda event: (_ for _ in ()).throw(InvestigationStoreError("temporary write failure"))
    try:
        result = service.record_conditional_prediction_run(
            investigation.investigation_id, _report(graph, "ABSTAINED"),
            actor="system", source="test", run_id=run_id,
        )
    finally:
        investigation_store.append_event = original_append
    assert result.status == "PARTIAL_FAILURE"
    assert result.run.run_id == run_id


def test_reconciliation_propagates_stale_dataset_and_graph_lineage(tmp_path, monkeypatch):
    registry, service, investigations, graphs, runs, _data, _spec, graph, investigation = _setup(tmp_path)
    _persist_partial_run(service, investigations, graph, investigation, "stale_dataset_run")
    original_dataset = registry.get_dataset
    monkeypatch.setattr(
        registry, "get_dataset",
        lambda dataset_id: original_dataset(dataset_id).assign(outcome=lambda frame: frame.outcome + 1),
    )
    with pytest.raises(InvestigationLineageError):
        service.reconcile_prediction_run(
            "stale_dataset_run", investigation_id=investigation.investigation_id,
            actor="system", source="retry",
        )
    assert runs.get("stale_dataset_run") is not None
    monkeypatch.setattr(registry, "get_dataset", original_dataset)

    _persist_partial_run(service, investigations, graph, investigation, "stale_graph_run")
    changed_graph = EngineerDeclaredDAG(
        graph_id=graph.graph_id, version="changed", dataset_id=graph.dataset_id,
        variables=graph.variables, edges=graph.edges, dataset_fingerprint=graph.dataset_fingerprint,
        specification_identifier=graph.specification_identifier,
        specification_version=graph.specification_version, author=graph.author,
        source_reference="changed-reference", declared_at=graph.declared_at,
        assumptions=graph.assumptions,
    )
    original_graph_get = graphs.get
    monkeypatch.setattr(graphs, "get", lambda graph_id: changed_graph)
    with pytest.raises(InvestigationLineageError):
        service.reconcile_prediction_run(
            "stale_graph_run", investigation_id=investigation.investigation_id,
            actor="system", source="retry",
        )
    assert runs.get("stale_graph_run") is not None
    monkeypatch.setattr(graphs, "get", original_graph_get)


def test_reconciliation_rejects_wrong_owner_and_missing_records(tmp_path):
    _registry, service, _investigations, graphs, _runs, _data, _spec, graph, investigation = _setup(tmp_path)
    result = service.record_conditional_prediction_run(
        investigation.investigation_id, _report(graph, "ABSTAINED"),
        actor="system", source="test", run_id="owner_run",
    )
    assert result.status == "RECORDED"
    with pytest.raises(InvestigationStateConflictError):
        service.reconcile_prediction_run(
            "owner_run", investigation_id="inv_other", actor="system", source="retry",
        )
    with pytest.raises(InvestigationNotFoundError):
        service.reconcile_prediction_run("missing_run", actor="system", source="retry")
