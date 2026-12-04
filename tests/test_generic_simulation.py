"""Tests of generic structural simulation mechanics independent of graph discovery accuracy."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.server import app
from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.mcp.session import SessionRegistry
from causaltwin.scm.builder import compute_dataset_fingerprint
from causaltwin.simulation import FittedDAGSimulationProvider
from causaltwin.generic_ingestion import dataset_specification_from_json
from causaltwin.specification import DatasetSpecification


@pytest.fixture
def client() -> TestClient:
    app.state.session_registry = SessionRegistry()
    return TestClient(app)


def _spec(*, binary_mediator: bool = False, categorical_mediator: bool = False, actionable: bool = True) -> DatasetSpecification:
    mediator_type = "categorical" if categorical_mediator else "binary" if binary_mediator else "continuous"
    mediator_validation = {"allowed_values": [0, 1]} if binary_mediator else {"allowed_values": ["a", "b"]} if categorical_mediator else None
    variables = [
        {
            "identifier": "context", "display_name": "Context", "roles": ["observed"],
            "data_type": "continuous", "discovery_eligible": True, "estimation_eligible": True,
        },
        {
            "identifier": "control", "display_name": "Control", "roles": ["observed", "actionable"] if actionable else ["observed"],
            "data_type": "continuous", "validation": {"minimum": -4, "maximum": 4},
            "discovery_eligible": True, "estimation_eligible": True, "intervention_eligible": actionable,
        },
        {
            "identifier": "mediator", "display_name": "Mediator", "roles": ["observed"],
            "data_type": mediator_type, "validation": mediator_validation,
            "discovery_eligible": True, "estimation_eligible": True,
        },
        {
            "identifier": "result", "display_name": "Result", "roles": ["observed", "outcome"],
            "data_type": "continuous", "unit": "unit-y", "discovery_eligible": True, "estimation_eligible": True,
        },
    ]
    return dataset_specification_from_json(json.dumps({
        "identifier": "generic_simulation", "version": "1", "domain_identifier": "process",
        "variables": variables, "time": {"use_index": True},
    }))


def _data(n: int = 500, *, binary_mediator: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(718)
    context = rng.normal(size=n)
    control = 0.35 * context + rng.normal(size=n)
    if binary_mediator:
        p = 1 / (1 + np.exp(-1.3 * control))
        mediator = (rng.random(n) < p).astype(int)
    else:
        mediator = 1.8 * control + rng.normal(scale=0.3, size=n)
    result = 2.4 * mediator + 0.25 * context + rng.normal(scale=0.4, size=n)
    return pd.DataFrame({"context": context, "control": control, "mediator": mediator, "result": result})


def _edges(*, mediator_type: str = "continuous", ambiguous: tuple[str, str] | None = None):
    del mediator_type
    rows = [
        ("context", "control", "TAIL", "ARROW", "context --> control"),
        ("control", "mediator", "TAIL", "ARROW", "control --> mediator"),
        ("mediator", "result", "TAIL", "ARROW", "mediator --> result"),
    ]
    if ambiguous:
        edge_index, state = ambiguous
        endpoints = {
            "circle": ("CIRCLE", "ARROW", "control o-> mediator"),
            "circle_circle": ("CIRCLE", "CIRCLE", "control o-o mediator"),
            "undirected": ("TAIL", "TAIL", "control --- mediator"),
            "bidirected": ("ARROW", "ARROW", "control <-> mediator"),
        }[state]
        rows[edge_index] = ("control", "mediator", endpoints[0], endpoints[1], endpoints[2])
    return tuple(DiscoveredEdge(*row) for row in rows)


def _report(data: pd.DataFrame, spec: DatasetSpecification, *, edges=None, algorithm: str = "fci", background: bool = False) -> DiscoveryReport:
    selected_edges = edges if edges is not None else _edges()
    return DiscoveryReport(
        status="SUCCESS", algorithm=algorithm, ci_test="kci" if algorithm == "fci" else "fisherz", alpha=0.05,
        n_rows_input=len(data), n_rows_used=len(data), n_rows_window=len(data), window_start_row=0,
        window_end_row=len(data), variables=("context", "control", "mediator", "result"), edges=selected_edges,
        sampling_strategy="uniform_random", subsampled=False, regime_label=None,
        enforce_setpoint_tiers=background, assumptions=("Synthetic test graph; not discovered.",), limitations=(),
        source_dataset_fingerprint=compute_dataset_fingerprint(data),
        dataset_specification_identifier=spec.identifier, dataset_specification_version=spec.version,
    )


def test_continuous_mechanisms_propagate_through_multiple_downstream_nodes() -> None:
    spec = _spec()
    data = _data()
    report = _report(data, spec)
    result = FittedDAGSimulationProvider(seed=12).simulate(
        data, report, spec, treatment="control", outcome="result", target_value=0.8,
        baseline_value=-0.5, single_regime_confirmed=True,
    )
    assert result.status == "SIMULATED", result.reasons
    assert result.estimated_difference == pytest.approx(2.4 * 1.8 * 1.3, abs=0.25)
    assert [mechanism["variable"] for mechanism in result.mechanisms] == ["context", "control", "mediator", "result"]
    assert result.actual_intervention_executed is False
    assert result.uncertainty["confidence_interval"] is None
    assert "not a confidence interval" in result.paired_difference_distribution["interpretation"]

    temporal = FittedDAGSimulationProvider(seed=12).simulate(
        data, report, spec, treatment="control", outcome="result", target_value=0.8,
        baseline_value=-0.5, single_regime_confirmed=True,
        temporal_continuity_confirmed=True,
    )
    assert temporal.status == "SIMULATED"
    assert temporal.simulation_metadata["temporal_continuity_confirmed"] is True


def test_binary_logistic_mechanism_is_used_when_declared() -> None:
    spec = _spec(binary_mediator=True)
    data = _data(binary_mediator=True)
    result = FittedDAGSimulationProvider(seed=14).simulate(
        data, _report(data, spec), spec, treatment="control", outcome="result",
        target_value=0.8, baseline_value=-0.5, single_regime_confirmed=True,
    )
    assert result.status == "SIMULATED", result.reasons
    mediator = next(item for item in result.mechanisms if item["variable"] == "mediator")
    assert mediator["data_type"] == "binary"
    assert mediator["method"] == "logistic_irls_bernoulli"


@pytest.mark.parametrize("state", ["circle", "circle_circle", "undirected", "bidirected"])
def test_pag_and_cpdag_endpoint_uncertainty_is_never_oriented_for_simulation(state: str) -> None:
    spec = _spec()
    data = _data()
    result = FittedDAGSimulationProvider().simulate(
        data, _report(data, spec, edges=_edges(ambiguous=(1, state))), spec,
        treatment="control", outcome="result", target_value=0.8, baseline_value=-0.5,
        single_regime_confirmed=True,
    )
    assert result.status == "UNSUPPORTED"
    assert result.baseline_outcome is None and result.intervention_outcome is None
    assert "not a directed tail-to-arrow" in result.reasons[0]


def test_cyclic_graph_background_edges_types_and_regime_checks_abstain() -> None:
    spec = _spec()
    data = _data()
    cyclic_edges = _edges() + (DiscoveredEdge("result", "control", "TAIL", "ARROW", "result --> control"),)
    cyclic = FittedDAGSimulationProvider().simulate(
        data, _report(data, spec, edges=cyclic_edges), spec, treatment="control", outcome="result",
        target_value=0.8, baseline_value=-0.5, single_regime_confirmed=True,
    )
    assert cyclic.status == "UNSUPPORTED" and "cycle" in cyclic.reasons[0]

    background = FittedDAGSimulationProvider().simulate(
        data, _report(data, spec, background=True), spec, treatment="control", outcome="result",
        target_value=0.8, baseline_value=-0.5, single_regime_confirmed=True,
    )
    assert background.status == "UNSUPPORTED" and "background-knowledge" in background.reasons[0]

    no_confirmation = FittedDAGSimulationProvider().simulate(
        data, _report(data, spec), spec, treatment="control", outcome="result",
        target_value=0.8, baseline_value=-0.5,
    )
    assert no_confirmation.status == "ABSTAINED"
    assert no_confirmation.baseline_outcome is None

    no_time_raw = spec.to_dict()
    no_time_raw["time"] = None
    no_time_spec = dataset_specification_from_json(json.dumps(no_time_raw))
    no_time = FittedDAGSimulationProvider().simulate(
        data, _report(data, no_time_spec), no_time_spec, treatment="control", outcome="result",
        target_value=0.8, baseline_value=-0.5, single_regime_confirmed=True,
        temporal_continuity_confirmed=True,
    )
    assert no_time.status == "ABSTAINED"
    assert "ordered time axis" in no_time.reasons[0]

    unsupported_type_spec = _spec(categorical_mediator=True)
    unsupported_type = FittedDAGSimulationProvider().simulate(
        data, _report(data, unsupported_type_spec), unsupported_type_spec,
        treatment="control", outcome="result", target_value=0.8, baseline_value=-0.5,
        single_regime_confirmed=True,
    )
    assert unsupported_type.status == "UNSUPPORTED" and "categorical" in unsupported_type.reasons[0]


def test_model_provider_rejects_invalid_actions_and_support_without_predictions() -> None:
    spec = _spec()
    data = _data()
    provider = FittedDAGSimulationProvider()
    ineligible_spec = _spec(actionable=False)
    ineligible = provider.simulate(
        data, _report(data, ineligible_spec), ineligible_spec, treatment="control", outcome="result",
        target_value=0.8, baseline_value=-0.5, single_regime_confirmed=True,
    )
    assert ineligible.status == "UNSUPPORTED"

    invalid_value = provider.simulate(
        data, _report(data, spec), spec, treatment="control", outcome="result",
        target_value=5.0, baseline_value=-0.5, single_regime_confirmed=True,
    )
    assert invalid_value.status == "UNSUPPORTED" and "maximum" in invalid_value.reasons[0]

    unsupported = provider.simulate(
        data, _report(data, spec), spec, treatment="control", outcome="result",
        target_value=3.9, baseline_value=-3.9, single_regime_confirmed=True,
    )
    assert unsupported.status == "ABSTAINED"
    assert unsupported.baseline_outcome is None and unsupported.estimated_difference is None


def test_failed_mechanism_fit_abstains_without_returning_predictions() -> None:
    base = _spec()
    raw = base.to_dict()
    raw["identifier"] = "rank_failure"
    raw["variables"].extend([
        {"identifier": "context_copy", "display_name": "Context copy", "roles": ["observed"], "data_type": "continuous", "discovery_eligible": True, "estimation_eligible": True},
        {"identifier": "side_response", "display_name": "Side response", "roles": ["observed"], "data_type": "continuous", "discovery_eligible": True, "estimation_eligible": True},
    ])
    spec = dataset_specification_from_json(json.dumps(raw))
    data = _data()
    data["context_copy"] = data["context"]
    data["side_response"] = 2.0 * data["context"] + np.random.default_rng(9).normal(size=len(data))
    report = _report(data, spec)
    report = DiscoveryReport(
        **{
            **report.__dict__,
            "variables": report.variables + ("context_copy", "side_response"),
            "edges": report.edges + (
                DiscoveredEdge("context", "side_response", "TAIL", "ARROW", "context --> side_response"),
                DiscoveredEdge("context_copy", "side_response", "TAIL", "ARROW", "context_copy --> side_response"),
            ),
        }
    )
    result = FittedDAGSimulationProvider().simulate(
        data, report, spec, treatment="control", outcome="result", target_value=0.8,
        baseline_value=-0.5, single_regime_confirmed=True,
    )
    assert result.status == "ABSTAINED"
    assert "rank-deficient" in result.reasons[0]
    assert result.baseline_outcome is None and result.intervention_outcome is None


def test_api_generic_model_simulation_retains_provenance_and_rejects_mismatches(client: TestClient) -> None:
    spec = _spec()
    data = _data()
    registry = app.state.session_registry
    dataset_id = registry.register_dataset(data, specification=spec)
    report = _report(data, spec)
    investigation_id = registry.register_report(report, dataset_id=dataset_id)
    body = {
        "investigation_id": investigation_id, "treatment": "control", "outcome": "result",
        "target_value": 0.8, "baseline_value": -0.5, "single_regime_confirmed": True,
    }
    response = client.post(f"/api/datasets/{dataset_id}/interventions/simulate", json=body)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "SIMULATED"
    assert result["dataset_fingerprint"] == registry.get_dataset_fingerprint(dataset_id)
    assert result["specification_version"] == spec.version
    assert result["model_id"] and result["identification_id"]
    assert result["evidence_classification"] == "model_based_observational_simulation_not_an_executed_intervention"

    mismatch = client.post(
        f"/api/datasets/{dataset_id}/interventions/simulate",
        json={**body, "start_row": 10, "end_row": len(data)},
    )
    assert mismatch.status_code == 409

    invalid = client.post(
        f"/api/datasets/{dataset_id}/interventions/simulate",
        json={**body, "target_value": 5.0},
    )
    assert invalid.status_code == 422

    other_dataset = registry.register_dataset(data.copy(), specification=spec)
    cross_dataset = client.post(
        f"/api/datasets/{other_dataset}/interventions/simulate", json=body
    )
    assert cross_dataset.status_code == 409

    old_report = _report(data, spec)
    from dataclasses import replace
    old_report = replace(old_report, dataset_specification_version="old")
    old_report_id = registry.register_report(old_report, dataset_id=dataset_id)
    spec_mismatch = client.post(
        f"/api/datasets/{dataset_id}/interventions/simulate",
        json={**body, "investigation_id": old_report_id},
    )
    assert spec_mismatch.status_code == 409


