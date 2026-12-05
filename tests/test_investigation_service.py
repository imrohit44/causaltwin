from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.dataset_store import SQLiteDatasetStore
from causaltwin.discovery.models import DiscoveryReport
from causaltwin.engineer_graph import EngineerDeclaredDAG, EngineerDeclaredEdge
from causaltwin.engineer_graph_store import EngineerGraphStore
from causaltwin.investigation import (
    EngineerDeclaredGraphReference,
    ObservationalGraphReference,
)
from causaltwin.investigation_service import (
    InvestigationLineageError,
    InvestigationNotFoundError,
    InvestigationOrchestrator,
    InvestigationReferenceError,
    InvestigationSpecificationError,
)
from causaltwin.investigation_store import InvestigationStore
from causaltwin.mcp.session import SessionRegistry
from causaltwin.simulation.conditional_prediction import ConditionalPredictionReport, PredictionReason
from causaltwin.specification import DatasetSpecification, VariableSpecification


def _data() -> pd.DataFrame:
    rng = np.random.default_rng(431)
    x = rng.normal(size=80)
    return pd.DataFrame({"input": x, "outcome": 0.4 * x + rng.normal(size=80)})


def _spec() -> DatasetSpecification:
    return DatasetSpecification(
        identifier="service_spec", version="1", domain_identifier="test",
        variables=(
            VariableSpecification("input", "Input", ("observed", "actionable"), "continuous",
                                  discovery_eligible=True, estimation_eligible=True, intervention_eligible=True),
            VariableSpecification("outcome", "Outcome", ("observed", "outcome"), "continuous",
                                  discovery_eligible=True, estimation_eligible=True),
        ),
    )


def _system(tmp_path, *, persistent_dataset: bool = False):
    dataset_store = SQLiteDatasetStore(tmp_path / "datasets.sqlite3") if persistent_dataset else None
    registry = SessionRegistry(dataset_store=dataset_store)
    data, specification = _data(), _spec()
    dataset_id = registry.register_dataset(data, dataset_id="ds_service", specification=specification)
    investigation_store = InvestigationStore(tmp_path / "investigations.sqlite3")
    graph_store = EngineerGraphStore(tmp_path / "engineer-graphs.sqlite3")
    service = InvestigationOrchestrator(registry, investigation_store, graph_store)
    return registry, service, investigation_store, graph_store, dataset_id, data, specification


def _graph(dataset_id: str, data: pd.DataFrame, spec: DatasetSpecification) -> EngineerDeclaredDAG:
    return EngineerDeclaredDAG(
        graph_id="declared_service_graph", version="1", dataset_id=dataset_id,
        variables=("input", "outcome"), edges=(EngineerDeclaredEdge("input", "outcome"),),
        dataset_fingerprint=compute_dataset_fingerprint(data), specification_identifier=spec.identifier,
        specification_version=spec.version, author="test engineer", source_reference="review:test",
        declared_at=datetime(2026, 1, 1, tzinfo=timezone.utc), assumptions=("Direction is assumed.",),
    )


def test_create_unknown_dataset_missing_spec_and_fingerprint_mismatch(tmp_path, monkeypatch):
    registry, service, *_rest = _system(tmp_path)
    created = service.create("ds_service", "Outcome is rising", investigation_id="inv_service", actor="engineer", source="test")
    assert created.dataset_fingerprint == registry.get_dataset_fingerprint("ds_service")
    with pytest.raises(InvestigationNotFoundError):
        service.create("ds_missing", "problem", investigation_id="inv_missing", actor="e", source="test")

    registry_no_spec = SessionRegistry()
    registry_no_spec.register_dataset(_data(), dataset_id="ds_no_spec")
    no_spec_service = InvestigationOrchestrator(registry_no_spec, InvestigationStore(tmp_path / "no-spec.sqlite3"), EngineerGraphStore(tmp_path / "no-spec-graphs.sqlite3"))
    with pytest.raises(InvestigationSpecificationError):
        no_spec_service.create("ds_no_spec", "problem", investigation_id="inv_no_spec", actor="e", source="test")

    original = registry.get_dataset
    monkeypatch.setattr(registry, "get_dataset", lambda dataset_id: original(dataset_id).assign(outcome=lambda frame: frame.outcome + 1))
    with pytest.raises(InvestigationLineageError):
        service.create("ds_service", "problem", investigation_id="inv_bad_fp", actor="e", source="test")


def test_suggestions_remain_unconfirmed_and_confirmation_creates_revision(tmp_path):
    _registry, service, store, *_ = _system(tmp_path)
    service.create("ds_service", "Investigate outcome", investigation_id="inv_state", actor="engineer", source="test")
    suggestion = service.record_outcome("inv_state", "outcome", confirmed=False, actor="assistant", source="manual")
    assert suggestion.event_type == "OUTCOME_SUGGESTED"
    assert service.get("inv_state").confirmed_outcome_variable is None
    objective = service.record_objective("inv_state", "minimize", confirmed=False, actor="assistant", source="manual")
    assert objective.event_type == "OBJECTIVE_SUGGESTED"
    assert service.get("inv_state").confirmed_objective is None
    confirmed = service.record_outcome("inv_state", "outcome", confirmed=True, actor="engineer", source="manual")
    assert confirmed.revision == 2
    assert confirmed.confirmed_outcome_variable == "outcome"
    assert store.get_revision("inv_state", 1).confirmed_outcome_variable is None
    assert [event.event_type for event in service.get_history("inv_state")] == [
        "INVESTIGATION_CREATED", "OUTCOME_SUGGESTED", "OBJECTIVE_SUGGESTED", "OUTCOME_CONFIRMED"
    ]


def test_mapping_suggestion_and_confirmation_are_distinct(tmp_path):
    _registry, service, *_ = _system(tmp_path)
    service.create("ds_service", "problem", investigation_id="inv_mapping", actor="engineer", source="test")
    suggested = service.record_variable_mapping("inv_mapping", "input", "input", confirmed=False, actor="assistant", source="manual")
    assert suggested.variable_mappings[-1].status == "SUGGESTED"
    confirmed = service.record_variable_mapping("inv_mapping", "input", "input", confirmed=True, actor="engineer", source="manual")
    assert confirmed.variable_mappings[-1].status == "CONFIRMED"
    assert confirmed.revision == 3


def test_attach_engineer_and_observational_graph_references(tmp_path):
    registry, service, *_stores, dataset_id, data, specification = _system(tmp_path)
    investigation = service.create(dataset_id, "problem", investigation_id="inv_graphs", actor="engineer", source="test")
    graph = _graph(dataset_id, data, specification)
    service.engineer_graph_store.register(graph)
    engineer_ref = EngineerDeclaredGraphReference(
        dataset_id=dataset_id, dataset_fingerprint=graph.dataset_fingerprint,
        specification_id=specification.identifier, specification_version=specification.version,
        graph_id=graph.graph_id, graph_version=graph.version, graph_fingerprint=graph.fingerprint,
    )
    updated = service.attach_graph(investigation.investigation_id, engineer_ref, actor="engineer", source="review")
    assert updated.selected_graph == engineer_ref
    assert updated.status == "ACTIVE"

    report = DiscoveryReport(
        status="SUCCESS", algorithm="pc", ci_test="fisherz", alpha=0.05,
        n_rows_input=len(data), n_rows_used=len(data), variables=("input", "outcome"), edges=(),
        sampling_strategy="all_rows", subsampled=False, regime_label=None,
        enforce_setpoint_tiers=False, assumptions=("Observational discovery.",), limitations=(),
        source_dataset_fingerprint=graph.dataset_fingerprint,
        dataset_specification_identifier=specification.identifier,
        dataset_specification_version=specification.version,
    )
    report_id = registry.register_report(report, dataset_id=dataset_id)
    obs_ref = ObservationalGraphReference(
        dataset_id=dataset_id, dataset_fingerprint=graph.dataset_fingerprint,
        specification_id=specification.identifier, specification_version=specification.version,
        report_id=report_id,
    )
    updated = service.attach_graph("inv_graphs", obs_ref, actor="engineer", source="review")
    assert updated.selected_graph == obs_ref
    assert service.get_history("inv_graphs")[-1].payload["causal_truth_validated"] is False


def test_graph_attachment_rejects_unknown_and_wrong_lineage(tmp_path):
    _registry, service, *_stores, dataset_id, data, specification = _system(tmp_path)
    service.create(dataset_id, "problem", investigation_id="inv_invalid_graph", actor="e", source="test")
    graph = _graph(dataset_id, data, specification)
    wrong = EngineerDeclaredGraphReference(
        dataset_id=dataset_id, dataset_fingerprint="0" * 64,
        specification_id=specification.identifier, specification_version=specification.version,
        graph_id=graph.graph_id, graph_version=graph.version, graph_fingerprint=graph.fingerprint,
    )
    with pytest.raises(InvestigationLineageError):
        service.attach_graph("inv_invalid_graph", wrong, actor="e", source="test")
    valid_but_unknown = EngineerDeclaredGraphReference(
        dataset_id=dataset_id, dataset_fingerprint=graph.dataset_fingerprint,
        specification_id=specification.identifier, specification_version=specification.version,
        graph_id=graph.graph_id, graph_version=graph.version, graph_fingerprint=graph.fingerprint,
    )
    with pytest.raises(InvestigationReferenceError):
        service.attach_graph("inv_invalid_graph", valid_but_unknown, actor="e", source="test")


def test_analysis_attachment_revalidates_lineage_and_records_actual_status(tmp_path):
    registry, service, *_stores, dataset_id, data, specification = _system(tmp_path)
    service.create(dataset_id, "problem", investigation_id="inv_analysis", actor="e", source="test")
    graph = _graph(dataset_id, data, specification)
    service.engineer_graph_store.register(graph)
    reference = EngineerDeclaredGraphReference(
        dataset_id=dataset_id, dataset_fingerprint=graph.dataset_fingerprint,
        specification_id=specification.identifier, specification_version=specification.version,
        graph_id=graph.graph_id, graph_version=graph.version, graph_fingerprint=graph.fingerprint,
    )
    service.attach_graph("inv_analysis", reference, actor="e", source="test")
    report = ConditionalPredictionReport(
        status="ABSTAINED", dataset_id=dataset_id, dataset_fingerprint=graph.dataset_fingerprint,
        specification_id=specification.identifier, specification_version=specification.version,
        engineer_graph_id=graph.graph_id, engineer_graph_version=graph.version,
        engineer_graph_fingerprint=graph.fingerprint, treatment="input", outcome="outcome",
        baseline_value=None, target_value=None, row_window=None, row_count=None,
        reasons=(PredictionReason("GATE", "Prediction gate did not pass."),),
        engineer_assumptions=graph.assumptions,
    )
    event = service.attach_conditional_prediction("inv_analysis", report, actor="system", source="provider")
    assert event.payload["status"] == "ABSTAINED"
    assert event.payload["formal_identification_claimed"] is False
    assert event.payload["actual_intervention_executed"] is False

    stale = ConditionalPredictionReport(
        status="ABSTAINED", dataset_id=dataset_id, dataset_fingerprint="0" * 64,
        specification_id=specification.identifier, specification_version=specification.version,
        engineer_graph_id=graph.graph_id, engineer_graph_version=graph.version,
        engineer_graph_fingerprint=graph.fingerprint, treatment="input", outcome="outcome",
        baseline_value=None, target_value=None, row_window=None, row_count=None,
        reasons=(PredictionReason("GATE", "Prediction gate did not pass."),),
    )
    with pytest.raises(InvestigationLineageError):
        service.attach_conditional_prediction("inv_analysis", stale, actor="system", source="provider")


def test_persistent_recovery_after_registry_and_stores_reopen(tmp_path):
    registry, service, investigation_store, graph_store, dataset_id, data, specification = _system(tmp_path, persistent_dataset=True)
    investigation = service.create(dataset_id, "problem", investigation_id="inv_restart", actor="e", source="test")
    graph = _graph(dataset_id, data, specification)
    graph_store.register(graph)
    reference = EngineerDeclaredGraphReference(
        dataset_id=dataset_id, dataset_fingerprint=graph.dataset_fingerprint,
        specification_id=specification.identifier, specification_version=specification.version,
        graph_id=graph.graph_id, graph_version=graph.version, graph_fingerprint=graph.fingerprint,
    )
    service.attach_graph(investigation.investigation_id, reference, actor="e", source="test")
    service.record_problem_interpretation(investigation.investigation_id, "possible interpretation", actor="assistant", source="manual")
    investigation_store.close()
    graph_store.close()

    reopened_registry = SessionRegistry(dataset_store=SQLiteDatasetStore(tmp_path / "datasets.sqlite3"))
    reopened_store = InvestigationStore(tmp_path / "investigations.sqlite3")
    reopened_graphs = EngineerGraphStore(tmp_path / "engineer-graphs.sqlite3")
    reopened_service = InvestigationOrchestrator(reopened_registry, reopened_store, reopened_graphs)
    recovered = reopened_service.get("inv_restart")
    assert recovered is not None and recovered.selected_graph == reference
    assert reopened_service.get_history("inv_restart")[-1].event_type == "PROBLEM_INTERPRETATION_SUGGESTED"
    reopened_service.attach_graph("inv_restart", reference, actor="e", source="revalidation")


def test_confirm_graph_assumptions_records_the_engineer_declaration_only(tmp_path):
    _registry, service, *_stores, dataset_id, data, specification = _system(tmp_path)
    service.create(dataset_id, "problem", investigation_id="inv_assumptions", actor="e", source="test")
    graph = _graph(dataset_id, data, specification)
    service.engineer_graph_store.register(graph)
    reference = EngineerDeclaredGraphReference(
        dataset_id=dataset_id, dataset_fingerprint=graph.dataset_fingerprint,
        specification_id=specification.identifier, specification_version=specification.version,
        graph_id=graph.graph_id, graph_version=graph.version, graph_fingerprint=graph.fingerprint,
    )
    service.attach_graph("inv_assumptions", reference, actor="e", source="test")
    event = service.confirm_graph_assumptions("inv_assumptions", graph.assumptions, actor="e", source="review")
    assert event.event_type == "GRAPH_ASSUMPTIONS_CONFIRMED"
    assert tuple(event.payload["confirmed_assumptions"]) == graph.assumptions
    assert event.payload["causal_truth_validated"] is False
    with pytest.raises(InvestigationReferenceError):
        service.confirm_graph_assumptions("inv_assumptions", ("not declared",), actor="e", source="review")


def test_attach_discovery_run_keeps_observational_status_and_lineage(tmp_path):
    registry, service, *_stores, dataset_id, data, _specification = _system(tmp_path)
    service.create(dataset_id, "problem", investigation_id="inv_discovery", actor="e", source="test")
    fingerprint = registry.get_dataset_fingerprint(dataset_id)
    specification = registry.get_dataset_specification(dataset_id)
    report = DiscoveryReport(
        status="SUCCESS", algorithm="pc", ci_test="fisherz", alpha=0.05,
        n_rows_input=len(data), n_rows_used=len(data), variables=("input", "outcome"), edges=(),
        sampling_strategy="all_rows", subsampled=False, regime_label=None,
        enforce_setpoint_tiers=False, assumptions=("Observational discovery.",), limitations=(),
        source_dataset_fingerprint=fingerprint,
        dataset_specification_identifier=specification.identifier,
        dataset_specification_version=specification.version,
    )
    report_id = registry.register_report(report, dataset_id=dataset_id)
    reference = ObservationalGraphReference(
        dataset_id=dataset_id, dataset_fingerprint=fingerprint,
        specification_id=specification.identifier, specification_version=specification.version,
        report_id=report_id,
    )
    service.attach_graph("inv_discovery", reference, actor="e", source="review")
    event = service.attach_discovery_run("inv_discovery", report_id, actor="system", source="discovery")
    assert event.payload["analysis_type"] == "OBSERVATIONAL_DISCOVERY"
    assert event.payload["status"] == "SUCCESS"
    assert event.payload["evidence_classification"] == "observational_discovery_not_causal_identification"


def test_service_does_not_invoke_causal_algorithms(tmp_path, monkeypatch):
    from causaltwin.discovery.engine import CausalDiscoveryEngine
    from causaltwin.scm.identifier import InterventionIdentifier
    from causaltwin.simulation.engineer_declared import EngineerDeclaredDAGSimulationProvider

    def fail(*_args, **_kwargs):
        raise AssertionError("orchestration must not run causal algorithms")

    monkeypatch.setattr(CausalDiscoveryEngine, "discover", fail)
    monkeypatch.setattr(InterventionIdentifier, "identify", fail)
    monkeypatch.setattr(EngineerDeclaredDAGSimulationProvider, "simulate", fail)
    _registry, service, *_ = _system(tmp_path)
    service.create("ds_service", "problem", investigation_id="inv_no_algorithms", actor="e", source="test")
    service.record_problem_interpretation("inv_no_algorithms", "suggestion", actor="assistant", source="test")
