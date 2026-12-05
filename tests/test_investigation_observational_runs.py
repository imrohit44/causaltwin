from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.engineer_graph_store import EngineerGraphStore
from causaltwin.investigation import ObservationalGraphReference
from causaltwin.investigation_service import (
    InvestigationLineageError,
    InvestigationNotFoundError,
    InvestigationOrchestrator,
    InvestigationReferenceError,
    InvestigationServiceError,
    InvestigationStateConflictError,
)
from causaltwin.investigation_store import InvestigationStore, InvestigationStoreError
from causaltwin.mcp.session import SessionRegistry
from causaltwin.observational_run_store import (
    ObservationalSimulationRunStore,
    ObservationalSimulationRunStoreError,
    observational_graph_fingerprint,
)
from causaltwin.prediction_run_store import PredictionRunStore
from causaltwin.simulation.generic import ModelBasedSimulationReport
from causaltwin.snapshot_store import SQLiteGraphSnapshotStore
from causaltwin.specification import DatasetSpecification, VariableSpecification


def _setup(tmp_path, *, with_snapshot: bool = False):
    rng = np.random.default_rng(94)
    x = rng.normal(size=60)
    data = pd.DataFrame({"input": x, "outcome": 0.5 * x + rng.normal(size=60)})
    spec = DatasetSpecification(
        identifier="obs_spec", version="2", domain_identifier="service-test",
        variables=(
            VariableSpecification("input", "Input", ("observed", "actionable"), "continuous", discovery_eligible=True, estimation_eligible=True, intervention_eligible=True),
            VariableSpecification("outcome", "Outcome", ("observed", "outcome"), "continuous", discovery_eligible=True, estimation_eligible=True),
        ),
    )
    registry = SessionRegistry()
    dataset_id = registry.register_dataset(data, dataset_id="ds_obs", specification=spec)
    fp = compute_dataset_fingerprint(data)
    discovery = DiscoveryReport(
        status="SUCCESS", algorithm="pc", ci_test="fisherz", alpha=0.05,
        n_rows_input=len(data), n_rows_used=len(data), variables=("input", "outcome"), edges=(),
        sampling_strategy="all_rows", subsampled=False, regime_label=None,
        enforce_setpoint_tiers=False, assumptions=("Discovery assumptions.",), limitations=(),
        source_dataset_fingerprint=fp,
        dataset_specification_identifier=spec.identifier,
        dataset_specification_version=spec.version,
    )
    report_id = registry.register_report(discovery, dataset_id=dataset_id, report_id="discovery_obs")
    investigation_store = InvestigationStore(tmp_path / "investigations.sqlite3")
    graph_store = EngineerGraphStore(tmp_path / "engineer.sqlite3")
    snapshot_store = SQLiteGraphSnapshotStore(tmp_path / "snapshots.sqlite3") if with_snapshot else None
    conditional_store = PredictionRunStore(tmp_path / "runs.sqlite3")
    observation_store = ObservationalSimulationRunStore(tmp_path / "runs.sqlite3")
    service = InvestigationOrchestrator(
        registry, investigation_store, graph_store, snapshot_store=snapshot_store,
        prediction_run_store=conditional_store, observational_run_store=observation_store,
    )
    investigation = service.create(dataset_id, "Investigate outcome", investigation_id="inv_obs", actor="engineer", source="test")
    reference = ObservationalGraphReference(
        dataset_id=dataset_id, dataset_fingerprint=fp, specification_id=spec.identifier,
        specification_version=spec.version, report_id=report_id,
    )
    service.attach_graph(investigation.investigation_id, reference, actor="engineer", source="review")
    return registry, service, investigation_store, observation_store, snapshot_store, data, spec, discovery, report_id, reference, investigation


def _model_report(discovery: DiscoveryReport, status: str = "SIMULATED") -> ModelBasedSimulationReport:
    graph_provenance = {
        "algorithm": discovery.algorithm,
        "ci_test": discovery.ci_test,
        "background_knowledge_constraints_enabled": discovery.enforce_setpoint_tiers,
        "orientation_provenance": "returned graph endpoints from discovery; no background constraints used",
        "edge_count": len(discovery.edges),
    }
    if status == "SIMULATED":
        graph_provenance.update({
            "edges": [edge.to_dict() for edge in discovery.edges],
            "graph_representation": "fully directed acyclic graph required",
            "model_variables": ["input", "outcome"],
        })
        return ModelBasedSimulationReport(
            status=status, treatment="input", outcome="outcome", target_value=1.0, baseline_value=0.0,
            reasons=(), baseline_outcome={"mean": 0.1}, intervention_outcome={"mean": 0.2},
            estimated_difference=0.1, paired_difference_distribution={"mean": 0.1},
            uncertainty={"status": "NOT_ESTIMATED"}, mechanisms=({"variable": "outcome", "method": "ols"},),
            graph_provenance=graph_provenance, identification={"status": "IDENTIFIED"},
            support_gate={"status": "SUPPORTED"}, simulation_metadata={"seed": 42},
            assumptions=("Observational mechanism assumptions.",), limitations=("Model simulation only.",),
            actual_intervention_executed=False,
        )
    return ModelBasedSimulationReport(
        status=status, treatment="input", outcome="outcome", target_value=1.0, baseline_value=0.0,
        reasons=("The provider abstained before fitting.",), limitations=("No outcome prediction was produced.",),
        graph_provenance=graph_provenance, actual_intervention_executed=False,
    )


def _graph_fingerprint(discovery, reference, investigation):
    return observational_graph_fingerprint(
        discovery,
        discovery_report_id=reference.report_id,
        graph_snapshot_id=reference.snapshot_id,
        dataset_id=investigation.dataset_id,
        dataset_fingerprint=investigation.dataset_fingerprint,
        specification_id=investigation.specification_id,
        specification_version=investigation.specification_version,
    )


@pytest.mark.parametrize("status", ["SIMULATED", "ABSTAINED", "UNSUPPORTED"])
def test_persists_native_observational_run_and_distinct_event(tmp_path, status):
    _registry, service, _events, store, _snapshots, _data, _spec, discovery, report_id, reference, investigation = _setup(tmp_path)
    result = service.record_observational_simulation_run(
        investigation.investigation_id, _model_report(discovery, status), actor="engineer", source="provider",
        graph_fingerprint=_graph_fingerprint(discovery, reference, investigation),
    )
    assert result.status == "RECORDED"
    assert result.run.status == status
    assert result.run.discovery_report_id == report_id
    assert result.run.graph_snapshot_id is None
    assert result.run.graph_origin == "OBSERVATIONAL_DISCOVERY"
    assert result.run.graph_fingerprint == _graph_fingerprint(discovery, reference, investigation)
    assert result.run.report["status"] == status
    assert store.get(result.run.run_id).to_dict() == result.run.to_dict()
    assert service.get_observational_simulation_run(result.run.run_id).to_dict() == result.run.to_dict()
    event = service.get_history(investigation.investigation_id)[-1]
    assert event.event_type == "OBSERVATIONAL_SIMULATION_RUN_RECORDED"
    assert event.event_type != "CONDITIONAL_PREDICTION_RUN_RECORDED"
    assert event.payload["discovery_report_id"] == report_id
    assert event.payload["graph_origin"] == "OBSERVATIONAL_DISCOVERY"
    assert event.payload["graph_fingerprint"] == result.run.graph_fingerprint


def test_snapshot_id_is_preserved_separately_from_report_id(tmp_path):
    registry, service, _events, _runs, snapshots, data, spec, discovery, report_id, _reference, investigation = _setup(tmp_path, with_snapshot=True)
    registry.set_graph_snapshot_store(snapshots)
    snapshot = {
        "dataset_id": investigation.dataset_id,
        "dataset_fingerprint": investigation.dataset_fingerprint,
        "specification_identifier": spec.identifier,
        "specification_version": spec.version,
        "series_id": "test_series", "window_start_row": 0, "window_end_row": len(data),
        "created_at": datetime(2026, 4, 1, tzinfo=timezone.utc).isoformat(),
        "status": "SUCCESS", "report_reference": report_id,
        "graph": {"nodes": ["input", "outcome"], "edges": []},
        "discovery_report": discovery.to_dict(),
    }
    snapshot_id = registry.register_graph_snapshot(investigation.dataset_id, snapshot)
    snapshot_reference = ObservationalGraphReference(
        dataset_id=investigation.dataset_id, dataset_fingerprint=investigation.dataset_fingerprint,
        specification_id=spec.identifier, specification_version=spec.version,
        report_id=report_id, snapshot_id=snapshot_id,
    )
    service.attach_graph(investigation.investigation_id, snapshot_reference, actor="engineer", source="review")
    result = service.record_observational_simulation_run(
        investigation.investigation_id, _model_report(discovery), actor="engineer", source="provider",
        graph_fingerprint=_graph_fingerprint(discovery, snapshot_reference, investigation),
    )
    assert result.run.discovery_report_id == report_id
    assert result.run.graph_snapshot_id == snapshot_id
    assert result.run.graph_fingerprint == _graph_fingerprint(discovery, snapshot_reference, investigation)


def test_observational_graph_fingerprint_is_canonical_and_sensitive_to_graph_and_provenance(tmp_path):
    _registry, _service, _events, _runs, _snapshots, _data, _spec, discovery, _report_id, reference, investigation = _setup(tmp_path)
    edge_a = DiscoveredEdge("input", "outcome", "TAIL", "ARROW", "input --> outcome")
    edge_b = DiscoveredEdge("ambient", "input", "TAIL", "ARROW", "ambient --> input")
    base = replace(discovery, variables=("ambient", "input", "outcome"), edges=(edge_a, edge_b))
    reordered = replace(base, edges=(edge_b, edge_a))
    baseline_fingerprint = _graph_fingerprint(base, reference, investigation)
    assert _graph_fingerprint(reordered, reference, investigation) == baseline_fingerprint
    assert _graph_fingerprint(replace(base, variables=tuple(reversed(base.variables))), reference, investigation) != baseline_fingerprint
    changed_edge = replace(edge_a, target_endpoint="CIRCLE", notation="input --o outcome")
    assert _graph_fingerprint(replace(base, edges=(changed_edge, edge_b)), reference, investigation) != baseline_fingerprint
    assert _graph_fingerprint(replace(base, algorithm="fci"), reference, investigation) != baseline_fingerprint
    assert _graph_fingerprint(base, replace(reference, snapshot_id="snapshot_other"), investigation) != baseline_fingerprint


def test_execution_graph_fingerprint_mismatch_and_specification_lineage_are_rejected(tmp_path, monkeypatch):
    registry, service, _events, store, _snapshots, _data, _spec, discovery, _report_id, reference, investigation = _setup(tmp_path)
    execution_fingerprint = _graph_fingerprint(discovery, reference, investigation)
    with pytest.raises(InvestigationLineageError, match="graph changed"):
        service.record_observational_simulation_run(
            investigation.investigation_id, _model_report(discovery), actor="e", source="test",
            graph_fingerprint="0" * 64,
        )
    assert store.list_by_investigation(investigation.investigation_id) == ()

    original_get_report = registry.get_report
    changed = replace(discovery, variables=("outcome", "input"))
    monkeypatch.setattr(registry, "get_report", lambda report_id, **kwargs: changed if report_id == reference.report_id else original_get_report(report_id, **kwargs))
    with pytest.raises(InvestigationLineageError, match="graph changed"):
        service.record_observational_simulation_run(
            investigation.investigation_id, _model_report(discovery), actor="e", source="test",
            graph_fingerprint=execution_fingerprint,
        )
    assert store.list_by_investigation(investigation.investigation_id) == ()

    monkeypatch.setattr(registry, "get_report", original_get_report)
    original_spec = registry.get_dataset_specification
    monkeypatch.setattr(registry, "get_dataset_specification", lambda _dataset_id: replace(original_spec(investigation.dataset_id), version="changed"))
    with pytest.raises(InvestigationLineageError):
        service.record_observational_simulation_run(
            investigation.investigation_id, _model_report(discovery), actor="e", source="test",
            graph_fingerprint=execution_fingerprint,
        )
    assert store.list_by_investigation(investigation.investigation_id) == ()


def test_rejects_wrong_graph_origin_missing_selection_and_provenance_mismatch(tmp_path):
    _registry, service, _events, store, _snapshots, _data, _spec, discovery, _report_id, reference, investigation = _setup(tmp_path)
    wrong = ModelBasedSimulationReport(
        **{**_model_report(discovery).__dict__, "graph_provenance": {
            "algorithm": "fci", "ci_test": "kci",
            "background_knowledge_constraints_enabled": False,
            "orientation_provenance": "returned graph endpoints from discovery; no background constraints used",
            "edge_count": 0, "edges": [],
        }}
    )
    with pytest.raises(InvestigationLineageError):
        service.record_observational_simulation_run(investigation.investigation_id, wrong, actor="e", source="test", graph_fingerprint=_graph_fingerprint(discovery, reference, investigation))
    assert store.list_by_investigation(investigation.investigation_id) == ()

    service.create(investigation.dataset_id, "No graph attached", investigation_id="inv_no_graph", actor="e", source="test")
    with pytest.raises(InvestigationReferenceError):
        service.record_observational_simulation_run("inv_no_graph", _model_report(discovery), actor="e", source="test", graph_fingerprint="a" * 64)


def test_unknown_investigation_and_dataset_or_spec_lineage_mismatch_rejected(tmp_path, monkeypatch):
    registry, service, _events, store, _snapshots, _data, _spec, discovery, _report_id, _ref, investigation = _setup(tmp_path)
    with pytest.raises(InvestigationNotFoundError):
        service.record_observational_simulation_run("inv_missing", _model_report(discovery), actor="e", source="test", graph_fingerprint="a" * 64)

    original = registry.get_dataset
    monkeypatch.setattr(registry, "get_dataset", lambda dataset_id: original(dataset_id).assign(outcome=lambda d: d.outcome + 1))
    with pytest.raises(InvestigationLineageError):
        service.record_observational_simulation_run(investigation.investigation_id, _model_report(discovery), actor="e", source="test", graph_fingerprint=_graph_fingerprint(discovery, _ref, investigation))
    assert store.list_by_investigation(investigation.investigation_id) == ()


def test_event_link_failure_retries_without_second_run_and_after_store_reopen(tmp_path, monkeypatch):
    registry, service, events, runs, snapshots, _data, _spec, discovery, _report_id, _ref, investigation = _setup(tmp_path)
    original = events.append_event
    monkeypatch.setattr(events, "append_event", lambda event: (_ for _ in ()).throw(OSError("write unavailable")))
    partial = service.record_observational_simulation_run(
        investigation.investigation_id, _model_report(discovery, "ABSTAINED"),
        actor="engineer", source="provider", run_id="obs_retry_run",
        graph_fingerprint=_graph_fingerprint(discovery, _ref, investigation),
    )
    assert partial.status == "PARTIAL_FAILURE"
    assert partial.run.run_id == "obs_retry_run"
    assert runs.get("obs_retry_run") is not None
    assert [e.event_type for e in service.get_history(investigation.investigation_id)][-1] == "GRAPH_SELECTED"

    reopened_events = InvestigationStore(events.path)
    reopened_runs = ObservationalSimulationRunStore(runs.path)
    restarted = InvestigationOrchestrator(
        registry, reopened_events, EngineerGraphStore(tmp_path / "engineer.sqlite3"),
        snapshot_store=snapshots, observational_run_store=reopened_runs,
    )
    monkeypatch.setattr(events, "append_event", original)
    result = restarted.reconcile_observational_simulation_run(
        "obs_retry_run", investigation_id=investigation.investigation_id, actor="engineer", source="retry"
    )
    again = restarted.reconcile_observational_simulation_run(
        "obs_retry_run", investigation_id=investigation.investigation_id, actor="engineer", source="retry"
    )
    assert result.status == "RECORDED"
    original_graph_fingerprint = runs.get("obs_retry_run").graph_fingerprint
    assert result.run.graph_fingerprint == original_graph_fingerprint
    assert result.run.to_dict()["graph_fingerprint_status"] == "AVAILABLE"
    assert again.event.event_id == result.event.event_id
    assert len(reopened_runs.list_by_investigation(investigation.investigation_id)) == 1
    assert sum(e.event_type == "OBSERVATIONAL_SIMULATION_RUN_RECORDED" for e in restarted.get_history(investigation.investigation_id)) == 1


def test_permanent_revision_and_lineage_errors_are_not_partial(tmp_path, monkeypatch):
    registry, service, events, runs, _snapshots, _data, _spec, discovery, _report_id, _ref, investigation = _setup(tmp_path)
    original = events.append_event
    monkeypatch.setattr(events, "append_event", lambda event: (_ for _ in ()).throw(InvestigationStoreError("temporary")))
    partial = service.record_observational_simulation_run(
        investigation.investigation_id, _model_report(discovery), actor="e", source="test",
        run_id="obs_permanent_test", graph_fingerprint=_graph_fingerprint(discovery, _ref, investigation),
    )
    assert partial.status == "PARTIAL_FAILURE"
    monkeypatch.setattr(events, "append_event", original)
    monkeypatch.setattr(service, "_get_current", lambda _id: (_ for _ in ()).throw(InvestigationLineageError("stale")))
    with pytest.raises(InvestigationLineageError):
        service.reconcile_observational_simulation_run("obs_permanent_test", actor="e", source="retry")
    with pytest.raises(InvestigationStateConflictError):
        service.reconcile_observational_simulation_run("obs_permanent_test", investigation_id="other", actor="e", source="retry")
    assert runs.get("obs_permanent_test") is not None


def test_report_must_be_native_and_missing_report_reference_fails(tmp_path):
    registry, service, _events, _runs, _snapshots, _data, _spec, discovery, report_id, _ref, investigation = _setup(tmp_path)
    registry._reports.pop(report_id)
    with pytest.raises(InvestigationReferenceError):
        service.record_observational_simulation_run(investigation.investigation_id, _model_report(discovery), actor="e", source="test", graph_fingerprint=_graph_fingerprint(discovery, _ref, investigation))
    with pytest.raises(TypeError):
        service.record_observational_simulation_run(investigation.investigation_id, {"status": "SIMULATED"}, actor="e", source="test", graph_fingerprint="a" * 64)
