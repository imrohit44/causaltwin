"""API coverage for the durable investigation workflow routes."""

from __future__ import annotations

from contextlib import asynccontextmanager
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from api import server
from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.discovery.models import DiscoveryReport
from causaltwin.investigation_store import InvestigationStoreError
from causaltwin.mcp.session import SessionRegistry
from causaltwin.simulation.conditional_prediction import ConditionalPredictionReport, PredictionReason
from causaltwin.simulation.generic import ModelBasedSimulationReport
from causaltwin.specification import DatasetSpecification, VariableSpecification, VariableValidation


@pytest.fixture
def client(tmp_path, monkeypatch: pytest.MonkeyPatch):
    for env_name, filename in (
        ("CAUSALTWIN_DATASET_DB", "datasets.sqlite3"),
        ("CAUSALTWIN_GRAPH_SNAPSHOT_DB", "snapshots.sqlite3"),
        ("CAUSALTWIN_ENGINEER_GRAPH_DB", "engineer.sqlite3"),
        ("CAUSALTWIN_INVESTIGATION_DB", "investigations.sqlite3"),
        ("CAUSALTWIN_PREDICTION_RUN_DB", "runs.sqlite3"),
    ):
        monkeypatch.setenv(env_name, str(tmp_path / filename))
    app = server.app
    app.state.session_registry = SessionRegistry()
    with TestClient(app) as test_client:
        yield test_client
    app.state.session_registry = SessionRegistry()


def _spec() -> DatasetSpecification:
    return DatasetSpecification(
        identifier="workflow_api_spec", version="1", domain_identifier="test",
        variables=(
            VariableSpecification(
                "input", "Input", ("observed", "actionable"), "continuous",
                validation=VariableValidation(-5, 5), discovery_eligible=True,
                estimation_eligible=True, intervention_eligible=True,
            ),
            VariableSpecification(
                "outcome", "Outcome", ("observed", "outcome"), "binary",
                validation=VariableValidation(0, 1, (0, 1)), discovery_eligible=True,
                estimation_eligible=True,
            ),
        ),
    )


def _registered_dataset() -> tuple[str, pd.DataFrame, DatasetSpecification]:
    rng = np.random.default_rng(108)
    x = rng.normal(size=100)
    data = pd.DataFrame({"input": x, "outcome": (x + rng.normal(size=100) > 0).astype(int)})
    spec = _spec()
    dataset_id = server.app.state.session_registry.register_dataset(data, specification=spec)
    return dataset_id, data, spec


def _create(client: TestClient, dataset_id: str) -> str:
    response = client.post("/api/workflow-investigations", json={
        "dataset_id": dataset_id, "problem_statement": "Investigate rising failures", "actor": "reviewer",
        "assumptions": ["The problem statement is user supplied."],
    })
    assert response.status_code == 201, response.text
    return response.json()["investigation"]["investigation_id"]


def _register_graph(client: TestClient, dataset_id: str) -> dict:
    payload = {
        "graph_id": "workflow_declared_graph", "graph_version": "1",
        "variable_ids": ["input", "outcome"], "edges": [{"source": "input", "target": "outcome"}],
        "author": "engineer", "source": "review:workflow-test",
        "declared_at": "2026-12-05T10:00:00+00:00", "assumptions": ["Direction is an engineering assumption."],
    }
    response = client.post(f"/api/datasets/{dataset_id}/engineer-graphs", json=payload)
    assert response.status_code == 200, response.text
    return {**response.json()["declaration"], "graph_fingerprint": response.json()["graph_fingerprint"]}


def _attach_graph(client: TestClient, investigation_id: str, graph_id: str = "workflow_declared_graph") -> None:
    response = client.put(f"/api/workflow-investigations/{investigation_id}/graph", json={
        "actor": "reviewer", "reference": {"kind": "ENGINEER_DECLARED", "graph_id": graph_id},
    })
    assert response.status_code == 200, response.text


def _register_observational_report(dataset_id: str, data: pd.DataFrame, spec: DatasetSpecification) -> tuple[str, DiscoveryReport]:
    report = DiscoveryReport(
        status="SUCCESS", algorithm="pc", ci_test="fisherz", alpha=0.05,
        n_rows_input=len(data), n_rows_used=len(data), variables=("input", "outcome"), edges=(),
        sampling_strategy="all_rows", subsampled=False, regime_label=None,
        enforce_setpoint_tiers=False, assumptions=("Observational assumptions.",), limitations=(),
        source_dataset_fingerprint=compute_dataset_fingerprint(data),
        dataset_specification_identifier=spec.identifier, dataset_specification_version=spec.version,
    )
    report_id = server.app.state.session_registry.register_report(report, dataset_id=dataset_id)
    return report_id, report


def _observational_model_report(status: str, discovery: DiscoveryReport) -> ModelBasedSimulationReport:
    graph_provenance = {
        "algorithm": discovery.algorithm,
        "ci_test": discovery.ci_test,
        "background_knowledge_constraints_enabled": discovery.enforce_setpoint_tiers,
        "orientation_provenance": "observational discovery only",
        "edge_count": len(discovery.edges),
    }
    if status == "SIMULATED":
        graph_provenance.update({
            "orientation_provenance": "returned graph endpoints from discovery; no background constraints used",
            "edges": [edge.to_dict() for edge in discovery.edges],
            "graph_representation": "fully directed acyclic graph required",
            "model_variables": list(discovery.variables),
        })
        return ModelBasedSimulationReport(
            status=status, treatment="input", outcome="outcome", target_value=1.0, baseline_value=0.0,
            reasons=(), baseline_outcome={"mean": 0.2}, intervention_outcome={"mean": 0.3},
            estimated_difference=0.1, paired_difference_distribution={"mean": 0.1},
            uncertainty={"status": "NOT_ESTIMATED"}, mechanisms=({"variable": "outcome", "method": "ols"},),
            graph_provenance=graph_provenance, identification={"status": "IDENTIFIED"},
            support_gate={"status": "SUPPORTED"}, simulation_metadata={"seed": 42},
            assumptions=("Model assumption.",), limitations=("Not a real intervention.",),
            actual_intervention_executed=False,
        )
    return ModelBasedSimulationReport(
        status=status, treatment="input", outcome="outcome", target_value=1.0, baseline_value=0.0,
        reasons=("A model gate prevented prediction.",), graph_provenance=graph_provenance,
        limitations=("No simulated outcome is available.",), actual_intervention_executed=False,
    )


def _report(status: str, dataset_id: str, data: pd.DataFrame, spec: DatasetSpecification, graph: dict) -> ConditionalPredictionReport:
    kwargs = dict(
        status=status, dataset_id=dataset_id, dataset_fingerprint=compute_dataset_fingerprint(data),
        specification_id=spec.identifier, specification_version=spec.version,
        engineer_graph_id=graph["graph_id"], engineer_graph_version=graph["version"],
        engineer_graph_fingerprint=graph["graph_fingerprint"], treatment="input", outcome="outcome",
        baseline_value=0.0, target_value=1.0, row_window=(0, len(data)), row_count=len(data),
        engineer_assumptions=("Direction is an engineering assumption.",),
        model_assumptions=("Mechanisms are fitted from observational rows.",),
        limitations=("No real intervention was executed.",),
    )
    if status == "CONDITIONALLY_PREDICTED":
        kwargs.update(baseline_outcome={"mean": 0.4}, target_outcome={"mean": 0.6}, paired_difference=0.2)
    else:
        kwargs["reasons"] = (PredictionReason("test_abstention", "Provider did not produce a supported prediction."),)
    return ConditionalPredictionReport(**kwargs)


def test_lifespan_initializes_and_cleans_workflow_stores(client: TestClient) -> None:
    app = server.app
    assert app.state.investigation_store is not None
    assert app.state.prediction_run_store is not None
    assert app.state.observational_run_store is not None
    assert app.state.observational_run_store.path == app.state.prediction_run_store.path
    assert app.state.investigation_orchestrator is not None
    assert app.state.investigation_orchestrator.registry is app.state.session_registry


def test_lifespan_shutdown_resets_workflow_handles(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAUSALTWIN_DATASET_DB", str(tmp_path / "datasets.sqlite3"))
    monkeypatch.setenv("CAUSALTWIN_GRAPH_SNAPSHOT_DB", str(tmp_path / "snapshots.sqlite3"))
    monkeypatch.setenv("CAUSALTWIN_ENGINEER_GRAPH_DB", str(tmp_path / "engineer.sqlite3"))
    monkeypatch.setenv("CAUSALTWIN_INVESTIGATION_DB", str(tmp_path / "investigations.sqlite3"))
    monkeypatch.setenv("CAUSALTWIN_PREDICTION_RUN_DB", str(tmp_path / "runs.sqlite3"))
    app = server.app
    app.state.session_registry = SessionRegistry()
    with TestClient(app):
        assert app.state.prediction_run_store is not None
    assert app.state.investigation_store is None
    assert app.state.prediction_run_store is None
    assert app.state.observational_run_store is None
    assert app.state.investigation_orchestrator is None


def test_partial_startup_failure_closes_prior_stores(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAUSALTWIN_DATASET_DB", str(tmp_path / "datasets.sqlite3"))
    monkeypatch.setenv("CAUSALTWIN_GRAPH_SNAPSHOT_DB", str(tmp_path / "snapshots.sqlite3"))
    monkeypatch.setenv("CAUSALTWIN_ENGINEER_GRAPH_DB", str(tmp_path / "engineer.sqlite3"))
    monkeypatch.setenv("CAUSALTWIN_INVESTIGATION_DB", str(tmp_path / "investigations.sqlite3"))

    closed: list[bool] = []

    class TrackingInvestigationStore:
        def __init__(self):
            pass
        def close(self):
            closed.append(True)

    class FailingPredictionStore:
        def __init__(self):
            raise RuntimeError("private initialization detail")

    monkeypatch.setattr(server, "InvestigationStore", TrackingInvestigationStore)
    monkeypatch.setattr(server, "PredictionRunStore", FailingPredictionStore)
    test_app = FastAPI(lifespan=server.application_lifespan)
    test_app.state.session_registry = SessionRegistry()
    with pytest.raises(RuntimeError):
        with TestClient(test_app):
            pass
    assert closed == [True]
    assert test_app.state.investigation_store is None


def test_observational_run_store_lifespan_failure_closes_prediction_store(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CAUSALTWIN_DATASET_DB", str(tmp_path / "datasets.sqlite3"))
    monkeypatch.setenv("CAUSALTWIN_GRAPH_SNAPSHOT_DB", str(tmp_path / "snapshots.sqlite3"))
    monkeypatch.setenv("CAUSALTWIN_ENGINEER_GRAPH_DB", str(tmp_path / "engineer.sqlite3"))
    monkeypatch.setenv("CAUSALTWIN_INVESTIGATION_DB", str(tmp_path / "investigations.sqlite3"))
    monkeypatch.setenv("CAUSALTWIN_PREDICTION_RUN_DB", str(tmp_path / "runs.sqlite3"))

    from causaltwin.prediction_run_store import PredictionRunStore as RealPredictionRunStore

    closed: list[bool] = []

    class TrackingPredictionRunStore(RealPredictionRunStore):
        def close(self):
            closed.append(True)

    class FailingObservationalStore:
        def __init__(self):
            raise RuntimeError("observational store initialization failed")

    monkeypatch.setattr(server, "PredictionRunStore", TrackingPredictionRunStore)
    monkeypatch.setattr(server, "ObservationalSimulationRunStore", FailingObservationalStore)
    test_app = FastAPI(lifespan=server.application_lifespan)
    test_app.state.session_registry = SessionRegistry()
    with pytest.raises(RuntimeError):
        with TestClient(test_app):
            pass
    assert closed == [True]
    assert test_app.state.prediction_run_store is None


def test_create_retrieve_history_and_suggestion_confirmation_integrity(client: TestClient) -> None:
    dataset_id, _data, _specification = _registered_dataset()
    investigation_id = _create(client, dataset_id)
    assert client.get(f"/api/workflow-investigations/{investigation_id}").json()["revision"] == 1

    bad_confirm = client.post(f"/api/workflow-investigations/{investigation_id}/objective-confirmations", json={
        "objective": "reduce failures", "suggestion_event_id": "event_wrong", "actor": "reviewer",
        "confirmed_at": datetime.now(timezone.utc).isoformat(),
    })
    assert bad_confirm.status_code == 409

    suggestion = client.post(f"/api/workflow-investigations/{investigation_id}/objective-suggestions", json={
        "objective": "reduce failures", "actor": "assistant",
    })
    assert suggestion.status_code == 200
    event_id = suggestion.json()["event"]["event_id"]
    assert suggestion.json()["state_effect"] == "EVENT_ONLY"
    confirmed = client.post(f"/api/workflow-investigations/{investigation_id}/objective-confirmations", json={
        "objective": "reduce failures", "suggestion_event_id": event_id, "actor": "reviewer",
        "confirmed_at": datetime.now(timezone.utc).isoformat(),
    })
    assert confirmed.status_code == 200, confirmed.text
    assert confirmed.json()["investigation"]["confirmed_objective"] == "reduce failures"
    reused = client.post(f"/api/workflow-investigations/{investigation_id}/objective-confirmations", json={
        "objective": "reduce failures", "suggestion_event_id": event_id, "actor": "reviewer",
        "confirmed_at": datetime.now(timezone.utc).isoformat(),
    })
    assert reused.status_code == 409

    invalid_time = client.post(f"/api/workflow-investigations/{investigation_id}/outcome-confirmations", json={
        "outcome_variable": "outcome", "suggestion_event_id": "event_x", "actor": "reviewer",
        "confirmed_at": datetime.now(timezone.utc).replace(tzinfo=None).isoformat(),
    })
    assert invalid_time.status_code == 422
    outcome = client.post(f"/api/workflow-investigations/{investigation_id}/outcome-suggestions", json={
        "outcome_variable": "outcome", "actor": "assistant",
    })
    assert outcome.status_code == 200
    outcome_confirm = client.post(f"/api/workflow-investigations/{investigation_id}/outcome-confirmations", json={
        "outcome_variable": "outcome", "suggestion_event_id": outcome.json()["event"]["event_id"],
        "actor": "reviewer", "confirmed_at": datetime.now(timezone.utc).isoformat(),
    })
    assert outcome_confirm.status_code == 200, outcome_confirm.text
    mapping = client.post(f"/api/workflow-investigations/{investigation_id}/variable-mapping-suggestions", json={
        "source_column": "input", "variable_id": "input", "actor": "assistant",
    })
    assert mapping.status_code == 200, mapping.text
    map_event_id = mapping.json()["suggestion_event"]["event_id"]
    confirmed_map = client.post(f"/api/workflow-investigations/{investigation_id}/variable-mapping-confirmations", json={
        "source_column": "input", "variable_id": "input",
        "suggestion_event_id": map_event_id,
        "actor": "reviewer", "confirmed_at": datetime.now(timezone.utc).isoformat(),
    })
    assert confirmed_map.status_code == 200, confirmed_map.text
    history = client.get(f"/api/workflow-investigations/{investigation_id}/events").json()["events"]
    assert history[0]["event_type"] == "INVESTIGATION_CREATED"
    assert any(event["event_type"] == "OBJECTIVE_SUGGESTED" for event in history)
    assert any(event["event_type"] == "OUTCOME_SUGGESTED" for event in history)


def test_graph_attachment_and_conditional_runs_statuses_retrieval_ownership_and_reconcile(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_id, data, spec = _registered_dataset()
    graph = _register_graph(client, dataset_id)
    investigation_ids = [_create(client, dataset_id) for _ in range(3)]
    for investigation_id in investigation_ids:
        _attach_graph(client, investigation_id)

    statuses = iter(("CONDITIONALLY_PREDICTED", "ABSTAINED", "UNSUPPORTED"))
    engineer_provider_calls = []

    def fake_simulate(self, graph_arg, registry, **kwargs):
        engineer_provider_calls.append(graph_arg.graph_id)
        return _report(next(statuses, "CONDITIONALLY_PREDICTED"), dataset_id, data, spec, graph)

    monkeypatch.setattr(server.EngineerDeclaredDAGSimulationProvider, "simulate", fake_simulate)
    run_ids: list[str] = []
    for investigation_id, expected_status in zip(investigation_ids, ("CONDITIONALLY_PREDICTED", "ABSTAINED", "UNSUPPORTED")):
        response = client.post(f"/api/workflow-investigations/{investigation_id}/prediction-runs", json={
            "treatment": "input", "outcome": "outcome", "baseline_value": 0.0, "target_value": 1.0,
            "single_regime_confirmed": True, "temporal_continuity_confirmed": True,
        })
        assert response.status_code == 201, response.text
        body = response.json()
        assert body["report_status"] == expected_status
        assert body["run"]["report"]["status"] == expected_status
        run_ids.append(body["run_id"])
        listed = client.get(f"/api/workflow-investigations/{investigation_id}/prediction-runs")
        assert listed.status_code == 200 and len(listed.json()["runs"]) == 1
        assert listed.json()["runs"][0]["kind"] == "ENGINEER_DECLARED_CONDITIONAL"
        assert listed.json()["runs"][0]["run"]["run_id"] == body["run_id"]
        retrieved = client.get(f"/api/workflow-investigations/{investigation_id}/prediction-runs/{body['run_id']}")
        assert retrieved.status_code == 200
        assert retrieved.json()["kind"] == "ENGINEER_DECLARED_CONDITIONAL"
        if expected_status != "CONDITIONALLY_PREDICTED":
            assert retrieved.json()["run"]["report"]["paired_difference"] is None

    cross_owned = client.get(f"/api/workflow-investigations/{investigation_ids[1]}/prediction-runs/{run_ids[0]}")
    assert cross_owned.status_code == 409
    cross_reconcile = client.post(f"/api/workflow-investigations/{investigation_ids[1]}/prediction-runs/{run_ids[0]}/reconcile", json={"actor": "reviewer"})
    assert cross_reconcile.status_code == 409

    investigation_id = investigation_ids[0]
    store = server.app.state.investigation_store
    original_append = store.append_event

    def fail_prediction_event(event):
        if event.event_type == "CONDITIONAL_PREDICTION_RUN_RECORDED":
            raise InvestigationStoreError("injected event-store write failure")
        return original_append(event)

    monkeypatch.setattr(store, "append_event", fail_prediction_event)
    # Identical retry key generated by route is not available to client; use a fresh run request and reconcile returned ID.
    partial = client.post(f"/api/workflow-investigations/{investigation_id}/prediction-runs", json={
        "treatment": "input", "outcome": "outcome", "baseline_value": 0.0, "target_value": 1.0,
    })
    assert partial.status_code == 202
    partial_body = partial.json()
    calls_before_reconcile = len(engineer_provider_calls)
    assert partial_body["reconciliation_required"] is True
    monkeypatch.setattr(store, "append_event", original_append)

    registry = server.app.state.session_registry
    original_dataset_get = registry.get_dataset
    monkeypatch.setattr(
        registry, "get_dataset",
        lambda requested_id: original_dataset_get(requested_id).assign(outcome=lambda frame: frame.outcome + 1),
    )
    stale_dataset = client.post(
        f"/api/workflow-investigations/{investigation_id}/prediction-runs/{partial_body['run_id']}/reconcile",
        json={"actor": "reviewer"},
    )
    assert stale_dataset.status_code == 409
    monkeypatch.setattr(registry, "get_dataset", original_dataset_get)

    graph_store = server.app.state.engineer_graph_store
    original_graph_get = graph_store.get
    stored_graph = original_graph_get("workflow_declared_graph")
    monkeypatch.setattr(graph_store, "get", lambda graph_id: replace(stored_graph, version="mismatched"))
    stale_graph = client.post(
        f"/api/workflow-investigations/{investigation_id}/prediction-runs/{partial_body['run_id']}/reconcile",
        json={"actor": "reviewer"},
    )
    assert stale_graph.status_code == 409
    monkeypatch.setattr(graph_store, "get", original_graph_get)

    reconciled = client.post(
        f"/api/workflow-investigations/{investigation_id}/prediction-runs/{partial_body['run_id']}/reconcile",
        json={"actor": "reviewer"},
    )
    assert reconciled.status_code == 200, reconciled.text
    assert reconciled.json()["recording_status"] == "RECORDED"
    assert len(engineer_provider_calls) == calls_before_reconcile

    assert client.get(f"/api/workflow-investigations/{investigation_id}/prediction-runs/missing_run").status_code == 404
    assert client.post(f"/api/workflow-investigations/inv_missing/prediction-runs/missing_run/reconcile", json={"actor": "reviewer"}).status_code == 404

    # An unexpected programming/runtime error is not a retryable persistence
    # outage and must not be mislabeled as a 202 reconciliation response.
    unexpected_investigation = _create(client, dataset_id)
    _attach_graph(client, unexpected_investigation)

    def fail_unexpectedly(_event):
        raise RuntimeError("private implementation detail")

    monkeypatch.setattr(store, "append_event", fail_unexpectedly)
    unexpected = client.post(
        f"/api/workflow-investigations/{unexpected_investigation}/prediction-runs",
        json={"treatment": "input", "outcome": "outcome", "baseline_value": 0.0, "target_value": 1.0},
    )
    assert unexpected.status_code == 500
    assert "private implementation detail" not in unexpected.text


def test_unknown_records_and_invalid_graph_attachment_are_mapped(client: TestClient) -> None:
    assert client.get("/api/workflow-investigations/inv_missing").status_code == 404
    assert client.get("/api/workflow-investigations/inv_missing/events").status_code == 404
    dataset_id, _, _ = _registered_dataset()
    investigation_id = _create(client, dataset_id)
    unknown_graph = client.put(f"/api/workflow-investigations/{investigation_id}/graph", json={
        "reference": {"kind": "ENGINEER_DECLARED", "graph_id": "missing_graph"},
    })
    assert unknown_graph.status_code == 404
    malformed_kind = client.put(f"/api/workflow-investigations/{investigation_id}/graph", json={
        "reference": {"kind": "ENGINEER_DECLARED", "graph_id": "missing_graph", "dataset_fingerprint": "f" * 64},
    })
    assert malformed_kind.status_code == 422
    graph = _register_graph(client, dataset_id)
    other_dataset = server.app.state.session_registry.register_dataset(pd.DataFrame({
        "input": [0.1, 0.2], "outcome": [0, 1],
    }), specification=_spec())
    other_investigation = _create(client, other_dataset)
    mismatch = client.put(f"/api/workflow-investigations/{other_investigation}/graph", json={
        "reference": {"kind": "ENGINEER_DECLARED", "graph_id": graph["graph_id"]},
    })
    assert mismatch.status_code == 409


def test_missing_dataset_and_specification_are_reported(client: TestClient) -> None:
    unknown = client.post("/api/workflow-investigations", json={
        "dataset_id": "ds_not_registered", "problem_statement": "Test", "actor": "reviewer",
    })
    assert unknown.status_code == 404
    data = pd.DataFrame({"input": [1.0, 2.0], "outcome": [0, 1]})
    dataset_id = server.app.state.session_registry.register_dataset(data)
    missing_spec = client.post("/api/workflow-investigations", json={
        "dataset_id": dataset_id, "problem_statement": "Test", "actor": "reviewer",
    })
    assert missing_spec.status_code == 409


def test_observational_graph_reference_is_resolved_server_side(client: TestClient) -> None:
    dataset_id, data, spec = _registered_dataset()
    investigation_id = _create(client, dataset_id)
    report = DiscoveryReport(
        status="SUCCESS", algorithm="pc", ci_test="fisherz", alpha=0.05,
        n_rows_input=len(data), n_rows_used=len(data), variables=("input", "outcome"), edges=(),
        sampling_strategy="all_rows", subsampled=False, regime_label=None,
        enforce_setpoint_tiers=False, assumptions=("Observed association tests only.",), limitations=(),
        source_dataset_fingerprint=compute_dataset_fingerprint(data),
        dataset_specification_identifier=spec.identifier, dataset_specification_version=spec.version,
    )
    report_id = server.app.state.session_registry.register_report(report, dataset_id=dataset_id)
    attached = client.put(f"/api/workflow-investigations/{investigation_id}/graph", json={
        "reference": {"kind": "OBSERVATIONAL_DISCOVERY", "report_id": report_id},
    })
    assert attached.status_code == 200, attached.text
    reference = attached.json()["investigation"]["selected_graph"]
    assert reference["kind"] == "OBSERVATIONAL_DISCOVERY"
    assert reference["dataset_fingerprint"] == compute_dataset_fingerprint(data)
    assert reference["specification_id"] == spec.identifier


@pytest.mark.parametrize("status", ["SIMULATED", "ABSTAINED", "UNSUPPORTED"])
def test_observational_prediction_dispatch_persists_native_status_and_mixed_envelope(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, status: str,
) -> None:
    dataset_id, data, spec = _registered_dataset()
    investigation_id = _create(client, dataset_id)
    report_id, discovery = _register_observational_report(dataset_id, data, spec)
    attached = client.put(f"/api/workflow-investigations/{investigation_id}/graph", json={
        "actor": "user", "reference": {"kind": "OBSERVATIONAL_DISCOVERY", "report_id": report_id},
    })
    assert attached.status_code == 200, attached.text
    assert attached.json()["investigation"]["selected_graph"]["kind"] == "OBSERVATIONAL_DISCOVERY"

    calls: list[tuple[pd.DataFrame, DiscoveryReport, DatasetSpecification]] = []

    def fake_observational(self, observed, registered_report, registered_specification, **kwargs):
        calls.append((observed, registered_report, registered_specification))
        assert kwargs["treatment"] == "input" and kwargs["outcome"] == "outcome"
        return _observational_model_report(status, registered_report)

    def fail_engineer(*_args, **_kwargs):
        raise AssertionError("Observational graph must not dispatch to the engineer provider.")

    monkeypatch.setattr(server.FittedDAGSimulationProvider, "simulate", fake_observational)
    monkeypatch.setattr(server.EngineerDeclaredDAGSimulationProvider, "simulate", fail_engineer)
    response = client.post(f"/api/workflow-investigations/{investigation_id}/prediction-runs", json={
        "treatment": "input", "outcome": "outcome", "baseline_value": 0.0, "target_value": 1.0,
        "single_regime_confirmed": True, "temporal_continuity_confirmed": True,
    })
    assert response.status_code == 201, response.text
    body = response.json()
    assert body["kind"] == "OBSERVATIONAL_SIMULATION"
    assert body["report_status"] == status
    assert body["run"]["prediction_kind"] == "OBSERVATIONAL_MODEL_SIMULATION"
    assert body["run"]["graph_origin"] == "OBSERVATIONAL_DISCOVERY"
    assert body["run"]["discovery_report_id"] == report_id
    assert body["run"]["graph_fingerprint_status"] == "AVAILABLE"
    assert len(body["run"]["graph_fingerprint"]) == 64
    assert body["run"]["dataset_id"] == dataset_id
    assert body["run"]["dataset_fingerprint"] == compute_dataset_fingerprint(data)
    assert body["run"]["specification_id"] == spec.identifier
    assert body["run"]["specification_version"] == spec.version
    assert body["run"]["report"]["status"] == status
    assert body["run"]["report"] == _observational_model_report(status, discovery).to_dict()
    assert len(calls) == 1 and calls[0][0].equals(data) and calls[0][1] == discovery and calls[0][2] == spec
    listed = client.get(f"/api/workflow-investigations/{investigation_id}/prediction-runs").json()["runs"]
    assert listed == [{"kind": "OBSERVATIONAL_SIMULATION", "run": body["run"]}]
    detail = client.get(f"/api/workflow-investigations/{investigation_id}/prediction-runs/{body['run_id']}")
    assert detail.status_code == 200
    assert detail.json() == {"kind": "OBSERVATIONAL_SIMULATION", "run": body["run"]}
    if status != "SIMULATED":
        assert body["run"]["report"]["baseline_outcome"] is None
        assert body["run"]["report"]["estimated_difference"] is None


def test_prediction_request_cannot_override_provider_or_graph(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_id, data, spec = _registered_dataset()
    investigation_id = _create(client, dataset_id)
    report_id, _ = _register_observational_report(dataset_id, data, spec)
    attached = client.put(f"/api/workflow-investigations/{investigation_id}/graph", json={
        "actor": "user", "reference": {"kind": "OBSERVATIONAL_DISCOVERY", "report_id": report_id},
    })
    assert attached.status_code == 200
    calls = []
    monkeypatch.setattr(
        server.FittedDAGSimulationProvider, "simulate",
        lambda self, *args, **kwargs: (calls.append("observational") or _observational_model_report("ABSTAINED", args[1])),
    )
    malformed_provider = client.post(f"/api/workflow-investigations/{investigation_id}/prediction-runs", json={
        "provider": "ENGINEER_DECLARED", "treatment": "input", "outcome": "outcome",
        "baseline_value": 0.0, "target_value": 1.0,
    })
    assert malformed_provider.status_code == 422
    graph_override = client.post(f"/api/workflow-investigations/{investigation_id}/prediction-runs", json={
        "graph_id": "some_other_graph", "treatment": "input", "outcome": "outcome",
        "baseline_value": 0.0, "target_value": 1.0,
    })
    assert graph_override.status_code == 422
    assert calls == []


def test_mixed_run_listing_and_type_specific_reconciliation_do_not_rerun_prediction(
    client: TestClient, monkeypatch: pytest.MonkeyPatch,
) -> None:
    dataset_id, data, spec = _registered_dataset()
    investigation_id = _create(client, dataset_id)
    report_id, discovery = _register_observational_report(dataset_id, data, spec)
    assert client.put(f"/api/workflow-investigations/{investigation_id}/graph", json={
        "actor": "user", "reference": {"kind": "OBSERVATIONAL_DISCOVERY", "report_id": report_id},
    }).status_code == 200
    provider_calls = []
    monkeypatch.setattr(
        server.FittedDAGSimulationProvider, "simulate",
        lambda self, *args, **kwargs: (provider_calls.append("observational") or _observational_model_report("ABSTAINED", discovery)),
    )
    event_store = server.app.state.investigation_store
    original_append = event_store.append_event

    def fail_observational_event(event):
        if event.event_type == "OBSERVATIONAL_SIMULATION_RUN_RECORDED":
            raise InvestigationStoreError("temporary event write failure")
        return original_append(event)

    monkeypatch.setattr(event_store, "append_event", fail_observational_event)
    partial = client.post(f"/api/workflow-investigations/{investigation_id}/prediction-runs", json={
        "treatment": "input", "outcome": "outcome", "baseline_value": 0.0, "target_value": 1.0,
    })
    assert partial.status_code == 202, partial.text
    run_id = partial.json()["run_id"]
    monkeypatch.setattr(event_store, "append_event", original_append)
    monkeypatch.setattr(server.FittedDAGSimulationProvider, "simulate", lambda *_args, **_kwargs: (_ for _ in ()).throw(AssertionError("reconcile must not rerun")))
    reconciled = client.post(
        f"/api/workflow-investigations/{investigation_id}/prediction-runs/{run_id}/reconcile", json={"actor": "user"}
    )
    assert reconciled.status_code == 200 and reconciled.json()["kind"] == "OBSERVATIONAL_SIMULATION"
    assert provider_calls == ["observational"]

    # Replace the selected origin and add an engineer-declared run to exercise a mixed history.
    graph = _register_graph(client, dataset_id)
    assert client.put(f"/api/workflow-investigations/{investigation_id}/graph", json={
        "actor": "user", "reference": {"kind": "ENGINEER_DECLARED", "graph_id": graph["graph_id"]},
    }).status_code == 200
    monkeypatch.setattr(server.EngineerDeclaredDAGSimulationProvider, "simulate", lambda self, graph_arg, registry, **kwargs: _report("ABSTAINED", dataset_id, data, spec, graph))
    engineer = client.post(f"/api/workflow-investigations/{investigation_id}/prediction-runs", json={
        "treatment": "input", "outcome": "outcome", "baseline_value": 0.0, "target_value": 1.0,
    })
    assert engineer.status_code == 201 and engineer.json()["kind"] == "ENGINEER_DECLARED_CONDITIONAL"
    runs = client.get(f"/api/workflow-investigations/{investigation_id}/prediction-runs").json()["runs"]
    assert {item["kind"] for item in runs} == {"OBSERVATIONAL_SIMULATION", "ENGINEER_DECLARED_CONDITIONAL"}
    assert len(runs) == 2
    for item in runs:
        detail = client.get(f"/api/workflow-investigations/{investigation_id}/prediction-runs/{item['run']['run_id']}")
        assert detail.status_code == 200 and detail.json() == item
    other_investigation = _create(client, dataset_id)
    assert client.get(
        f"/api/workflow-investigations/{other_investigation}/prediction-runs/{run_id}"
    ).status_code == 409
    assert client.post(
        f"/api/workflow-investigations/{other_investigation}/prediction-runs/{run_id}/reconcile",
        json={"actor": "user"},
    ).status_code == 409


def test_graph_attachment_requires_reference_wrapper(client: TestClient) -> None:
    dataset_id, _, _ = _registered_dataset()
    investigation_id = _create(client, dataset_id)
    flattened = client.put(f"/api/workflow-investigations/{investigation_id}/graph", json={
        "actor": "user", "kind": "OBSERVATIONAL_DISCOVERY", "report_id": "unknown_report",
    })
    assert flattened.status_code == 422

