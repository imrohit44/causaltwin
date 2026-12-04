"""Recommendation ranking tests separate from causal discovery accuracy."""

from __future__ import annotations

from dataclasses import replace
import json

import pytest
from fastapi.testclient import TestClient

from api.server import app
from causaltwin.mcp.session import SessionRegistry
from causaltwin.simulation.generic import ModelBasedSimulationReport
from causaltwin.simulation.recommendation import FittedDAGRecommendationProvider
from tests.test_generic_simulation import _data, _report, _spec


class _ValueSimulationProvider:
    def __init__(self, means: dict[float, float], *, failing: set[float] | None = None) -> None:
        self.means = means
        self.failing = failing or set()
        self.calls: list[dict] = []

    def simulate(self, data, discovery_report, specification, **kwargs):
        self.calls.append(kwargs)
        candidate = kwargs["target_value"]
        if candidate in self.failing:
            raise ValueError("fixture candidate simulation failure")
        mean = self.means[candidate]
        return ModelBasedSimulationReport(
            status="SIMULATED",
            treatment=kwargs["treatment"],
            outcome=kwargs["outcome"],
            target_value=candidate,
            baseline_value=kwargs["baseline_value"],
            reasons=(),
            baseline_outcome={"mean": 10.0, "n_simulations": 100},
            intervention_outcome={"mean": mean, "n_simulations": 100},
            estimated_difference=mean - 10.0,
            graph_provenance={"algorithm": "pc", "background_knowledge_constraints_enabled": False},
            mechanisms=({"variable": "result", "method": "test fixture"},),
            assumptions=("fixture",),
            limitations=("test fixture only",),
        )


def _recommendation(provider, candidates, *, goal="AT_MOST", threshold=7.0):
    data, spec = _data(), _spec()
    report = _report(data, spec)
    return FittedDAGRecommendationProvider(provider).recommend(
        data,
        report,
        spec,
        dataset_id="ds_test",
        investigation_id="rep_test",
        treatment="control",
        outcome="result",
        baseline_value=0.0,
        candidate_values=candidates,
        goal=goal,
        outcome_threshold=threshold,
        start_row=0,
        end_row=len(data),
        single_regime_confirmed=True,
        temporal_continuity_confirmed=False,
    )


def test_recommends_lowest_cost_feasible_candidate_and_keeps_candidate_provenance() -> None:
    provider = _ValueSimulationProvider({0.5: 8.0, 1.5: 6.0, 2.0: 3.0})
    result = _recommendation(provider, [2.0, 0.5, 1.5])
    assert result.status == "RECOMMENDED"
    assert result.selected_candidate["candidate_value"] == 1.5
    assert result.selected_candidate["cost"] == 1.5
    assert [item.cost_rank for item in result.candidate_results] == [3, 1, 2]
    assert all(item.simulation_report["graph_provenance"]["algorithm"] == "pc" for item in result.candidate_results)
    assert result.provenance["investigation_id"] == "rep_test"
    assert "not an executed intervention" in result.policy_statement


def test_equal_cost_candidates_use_ascending_numeric_tie_breaker() -> None:
    result = _recommendation(_ValueSimulationProvider({-2.0: 6.0, 2.0: 5.0}), [2.0, -2.0])
    assert result.status == "RECOMMENDED"
    assert result.selected_candidate["candidate_value"] == -2.0
    assert "ascending numeric" in result.tie_breaker


def test_no_feasible_candidate_reports_closest_shortfall() -> None:
    result = _recommendation(_ValueSimulationProvider({0.5: 9.0, 1.0: 8.0}), [0.5, 1.0], threshold=7.0)
    assert result.status == "NO_FEASIBLE_CANDIDATE"
    assert result.selected_candidate is None
    assert result.closest_candidate["candidate_value"] == 1.0
    assert result.closest_candidate["shortfall"] == 1.0


def test_at_least_goal_uses_the_requested_outcome_threshold() -> None:
    result = _recommendation(
        _ValueSimulationProvider({0.5: 6.0, 1.0: 8.0}),
        [0.5, 1.0], goal="AT_LEAST", threshold=7.0,
    )
    assert result.status == "RECOMMENDED"
    assert result.candidate_results[0].feasible is False
    assert result.selected_candidate["candidate_value"] == 1.0


def test_candidate_simulation_failure_is_reported_and_other_candidates_continue() -> None:
    provider = _ValueSimulationProvider({0.5: 5.0, 1.0: 4.0}, failing={0.5})
    result = _recommendation(provider, [0.5, 1.0])
    assert result.status == "RECOMMENDED"
    failed = result.candidate_results[0]
    assert failed.simulation_status == "ABSTAINED"
    assert failed.feasible is None
    assert "fixture candidate simulation failure" in failed.rejection_reasons[0]
    assert result.selected_candidate["candidate_value"] == 1.0


@pytest.fixture
def client() -> TestClient:
    app.state.session_registry = SessionRegistry()
    return TestClient(app)


def _register(client, *, ambiguous: bool = False):
    from tests.test_generic_simulation import _edges

    data, spec = _data(), _spec()
    registry = app.state.session_registry
    dataset_id = registry.register_dataset(data, specification=spec)
    report = _report(data, spec, edges=_edges(ambiguous=(1, "circle_circle")) if ambiguous else None)
    investigation_id = registry.register_report(report, dataset_id=dataset_id)
    return dataset_id, investigation_id, data, spec


def _request(client, dataset_id, investigation_id, **changes):
    body = {
        "investigation_id": investigation_id,
        "treatment": "control",
        "outcome": "result",
        "baseline_value": 0.0,
        "candidate_values": [0.0, 0.5],
        "goal": "AT_MOST",
        "outcome_threshold": 1000.0,
        "single_regime_confirmed": True,
        **changes,
    }
    return client.post(f"/api/datasets/{dataset_id}/interventions/recommend", json=body)


def test_api_returns_ranked_recommendation_with_real_provider_and_provenance(client: TestClient) -> None:
    dataset_id, investigation_id, _, spec = _register(client)
    response = _request(client, dataset_id, investigation_id)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "RECOMMENDED"
    assert result["selected_candidate"]["candidate_value"] in {0.0, 0.5}
    assert len(result["candidate_results"]) == 2
    assert all(item["simulation_report"]["actual_intervention_executed"] is False for item in result["candidate_results"])
    assert result["dataset_fingerprint"] == app.state.session_registry.get_dataset_fingerprint(dataset_id)
    assert result["specification_version"] == spec.version
    assert result["graph_provenance"]["edge_count"] == len(result["graph_provenance"]["edges"])
    assert result["mechanisms"]
    assert result["cost_definition"].startswith("Absolute numeric distance")


def test_api_validates_candidates_and_binary_values(client: TestClient) -> None:
    dataset_id, investigation_id, _, _ = _register(client)
    duplicate = _request(client, dataset_id, investigation_id, candidate_values=[0, 0.0])
    assert duplicate.status_code == 422
    out_of_bounds = _request(client, dataset_id, investigation_id, candidate_values=[5.0])
    assert out_of_bounds.status_code == 422
    too_many = _request(client, dataset_id, investigation_id, candidate_values=list(range(26)))
    assert too_many.status_code == 422

    from causaltwin.generic_ingestion import dataset_specification_from_json
    data, base_spec = _data(), _spec()
    raw_spec = base_spec.to_dict()
    control = next(item for item in raw_spec["variables"] if item["identifier"] == "control")
    control["data_type"] = "binary"
    control["validation"] = {"allowed_values": [0, 1]}
    binary_spec = dataset_specification_from_json(json.dumps(raw_spec))
    data["control"] = (data["control"] > 0).astype(int)
    registry = app.state.session_registry
    binary_dataset = registry.register_dataset(data, specification=binary_spec)
    binary_report = _report(data, binary_spec)
    binary_report_id = registry.register_report(binary_report, dataset_id=binary_dataset)
    fractional = _request(client, binary_dataset, binary_report_id, candidate_values=[0.5])
    assert fractional.status_code == 422


def test_api_abstains_for_unsupported_graph_and_unconfirmed_regime(client: TestClient) -> None:
    dataset_id, investigation_id, _, _ = _register(client, ambiguous=True)
    unsupported = _request(client, dataset_id, investigation_id)
    assert unsupported.status_code == 200
    result = unsupported.json()
    assert result["status"] == "ABSTAINED"
    assert result["selected_candidate"] is None
    assert all(item["simulation_status"] == "UNSUPPORTED" for item in result["candidate_results"])

    dataset_id, investigation_id, _, _ = _register(client)
    no_confirmation = _request(client, dataset_id, investigation_id, single_regime_confirmed=False)
    result = no_confirmation.json()
    assert result["status"] == "ABSTAINED"
    assert all(item["simulation_status"] == "ABSTAINED" for item in result["candidate_results"])

    from causaltwin.generic_ingestion import dataset_specification_from_json
    data, raw_base_spec = _data(), _spec()
    raw_spec = raw_base_spec.to_dict()
    raw_spec["time"] = None
    no_time_spec = dataset_specification_from_json(json.dumps(raw_spec))
    registry = app.state.session_registry
    no_time_dataset = registry.register_dataset(data, specification=no_time_spec)
    no_time_report = _report(data, no_time_spec)
    no_time_report_id = registry.register_report(no_time_report, dataset_id=no_time_dataset)
    no_time = _request(
        client, no_time_dataset, no_time_report_id,
        single_regime_confirmed=True, temporal_continuity_confirmed=True,
    ).json()
    assert no_time["status"] == "ABSTAINED"
    assert all(
        "ordered time axis" in item["rejection_reasons"][0]
        for item in no_time["candidate_results"]
    )

    from causaltwin.generic_ingestion import dataset_specification_from_json
    categorical_data = _data()
    base_spec = _spec()
    raw_spec = base_spec.to_dict()
    mediator = next(item for item in raw_spec["variables"] if item["identifier"] == "mediator")
    mediator["data_type"] = "categorical"
    mediator["validation"] = {"allowed_values": ["low", "high"]}
    categorical_data["mediator"] = categorical_data["mediator"].map(
        lambda value: "high" if value > 0 else "low"
    )
    categorical_spec = dataset_specification_from_json(json.dumps(raw_spec))
    registry = app.state.session_registry
    categorical_dataset = registry.register_dataset(categorical_data, specification=categorical_spec)
    categorical_report = _report(categorical_data, categorical_spec)
    categorical_report_id = registry.register_report(categorical_report, dataset_id=categorical_dataset)
    unsupported_mechanism = _request(
        client, categorical_dataset, categorical_report_id, single_regime_confirmed=True,
    ).json()
    assert unsupported_mechanism["status"] == "ABSTAINED"
    assert all(item["simulation_status"] == "UNSUPPORTED" for item in unsupported_mechanism["candidate_results"])
    assert any("categorical" in reason for reason in unsupported_mechanism["abstention_reasons"])


def test_api_rejects_dataset_report_and_window_mismatches(client: TestClient) -> None:
    dataset_id, investigation_id, data, spec = _register(client)
    other_dataset = app.state.session_registry.register_dataset(data.copy(), specification=spec)
    cross = _request(client, other_dataset, investigation_id)
    assert cross.status_code == 409
    window = _request(client, dataset_id, investigation_id, start_row=1, end_row=len(data))
    assert window.status_code == 409

    mismatched_report = replace(
        app.state.session_registry.get_report(investigation_id, dataset_id=dataset_id),
        dataset_specification_version="different-version",
    )
    wrong_version_id = app.state.session_registry.register_report(mismatched_report, dataset_id=dataset_id)
    version = _request(client, dataset_id, wrong_version_id)
    assert version.status_code == 409
    assert version.json()["detail"]["code"] == "investigation_specification_mismatch"
