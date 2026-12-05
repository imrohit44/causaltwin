from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api import server
from causaltwin.dataset_store import DatasetStoreError
from causaltwin.engineer_graph_store import EngineerGraphStoreError
from causaltwin.mcp.session import SessionRegistry
from causaltwin.specification import (
    DatasetSpecification,
    TimeSpecification,
    VariableSpecification,
    VariableValidation,
)


@pytest.fixture
def client(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CAUSALTWIN_ENGINEER_GRAPH_DB", str(tmp_path / "engineer-graphs.sqlite3"))
    server.app.state.session_registry = SessionRegistry()
    with TestClient(server.app) as test_client:
        yield test_client
    server.app.state.session_registry = SessionRegistry()


def _dataset() -> tuple[pd.DataFrame, DatasetSpecification]:
    rng = np.random.default_rng(126)
    n = 240
    control = rng.normal(size=n)
    mediator = 1.1 * control + rng.normal(scale=0.55, size=n)
    probability = 1 / (1 + np.exp(-1.2 * mediator))
    outcome = (rng.random(n) < probability).astype(int)
    data = pd.DataFrame({"control": control, "mediator": mediator, "outcome": outcome})
    specification = DatasetSpecification(
        identifier="conditional_api_spec",
        version="1",
        domain_identifier="api_test",
        variables=(
            VariableSpecification(
                "control", "Control", ("observed", "actionable"), "continuous",
                validation=VariableValidation(-5, 5), discovery_eligible=True,
                estimation_eligible=True, intervention_eligible=True,
            ),
            VariableSpecification(
                "mediator", "Mediator", ("observed",), "continuous",
                discovery_eligible=True, estimation_eligible=True,
            ),
            VariableSpecification(
                "outcome", "Outcome", ("observed", "outcome"), "binary",
                validation=VariableValidation(0, 1, (0, 1)), discovery_eligible=True,
                estimation_eligible=True,
            ),
        ),
        time=TimeSpecification(use_index=True),
    )
    return data, specification


def _register(client: TestClient, *, graph_id: str = "api_prediction_graph") -> str:
    data, specification = _dataset()
    dataset_id = server.app.state.session_registry.register_dataset(data, specification=specification)
    response = client.post(
        f"/api/datasets/{dataset_id}/engineer-graphs",
        json={
            "graph_id": graph_id,
            "graph_version": "1",
            "variable_ids": ["control", "mediator", "outcome"],
            "edges": [
                {"source": "control", "target": "mediator"},
                {"source": "mediator", "target": "outcome"},
            ],
            "author": "API test engineer",
            "source": "test fixture",
            "declared_at": "2026-12-05T10:30:00+05:30",
            "assumptions": ["The declared directions are engineering assumptions."],
        },
    )
    assert response.status_code == 200, response.text
    return dataset_id


def _request(client: TestClient, dataset_id: str, **changes):
    payload = {
        "treatment": "control",
        "outcome": "outcome",
        "baseline_value": -0.2,
        "target_value": 0.3,
        "single_regime_confirmed": True,
        "temporal_continuity_confirmed": True,
    }
    payload.update(changes)
    return client.post(
        f"/api/datasets/{dataset_id}/engineer-graphs/api_prediction_graph/conditional-predictions",
        json=payload,
    )


def test_conditional_prediction_calls_provider_and_returns_report(client, monkeypatch):
    dataset_id = _register(client)
    provider_type = server.EngineerDeclaredDAGSimulationProvider
    calls = []

    class ProviderSpy:
        def simulate(self, graph, registry, **kwargs):
            calls.append((graph.graph_id, registry, kwargs))
            return provider_type(seed=8).simulate(graph, registry, **kwargs)

    monkeypatch.setattr(server, "EngineerDeclaredDAGSimulationProvider", ProviderSpy)
    response = _request(client, dataset_id)
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["status"] == "CONDITIONALLY_PREDICTED"
    assert report["baseline_outcome"] is not None
    assert report["target_outcome"] is not None
    assert report["paired_difference"] is not None
    assert report["evidence_classification"] == "model_based_prediction_conditional_on_engineer_declared_graph_and_observationally_fitted_mechanisms"
    assert report["actual_intervention_executed"] is False
    assert report["provenance"]["dataset_id"] == dataset_id
    assert report["provenance"]["engineer_graph_id"] == "api_prediction_graph"
    assert len(calls) == 1
    assert calls[0][1] is server.app.state.session_registry


def test_unknown_graph_dataset_and_graph_dataset_mismatch(client):
    dataset_id = _register(client)
    unknown_graph = client.post(
        f"/api/datasets/{dataset_id}/engineer-graphs/not_registered/conditional-predictions",
        json={"treatment": "control", "outcome": "outcome", "baseline_value": 0, "target_value": 1},
    )
    assert unknown_graph.status_code == 404
    assert unknown_graph.json()["detail"]["code"] == "unknown_engineer_graph"

    other_data, other_specification = _dataset()
    other_dataset_id = server.app.state.session_registry.register_dataset(
        other_data, specification=other_specification
    )
    mismatch = _request(client, other_dataset_id)
    assert mismatch.status_code == 409
    assert mismatch.json()["detail"]["code"] == "engineer_graph_dataset_mismatch"


def test_unknown_registered_dataset_is_404(client):
    dataset_id = _register(client)
    graph = server.app.state.engineer_graph_store.get("api_prediction_graph")
    server.app.state.session_registry = SessionRegistry()
    # The graph still exists and is bound to this ID, but the current registry is empty.
    response = _request(client, dataset_id)
    assert graph.dataset_id == dataset_id
    assert response.status_code == 404
    assert response.json()["detail"]["code"] == "unknown_dataset"


def test_lineage_mismatch_and_missing_specification_are_conflicts(client, monkeypatch):
    dataset_id = _register(client)
    registry = server.app.state.session_registry
    changed_data, _ = _dataset()
    changed_data.loc[0, "control"] = 4.5
    monkeypatch.setattr(registry, "get_dataset", lambda _dataset_id: changed_data)
    mismatch = _request(client, dataset_id)
    assert mismatch.status_code == 409
    assert mismatch.json()["detail"]["code"] == "engineer_graph_lineage_conflict"

    monkeypatch.undo()
    registry = server.app.state.session_registry
    monkeypatch.setattr(registry, "get_dataset_specification", lambda _dataset_id: None)
    missing_spec = _request(client, dataset_id)
    assert missing_spec.status_code == 409
    assert missing_spec.json()["detail"]["code"] == "dataset_specification_required"


def test_provider_abstention_and_unsupported_are_http_200_without_outputs(client):
    dataset_id = _register(client)
    abstained = _request(client, dataset_id, single_regime_confirmed=False)
    assert abstained.status_code == 200
    assert abstained.json()["status"] == "ABSTAINED"
    assert abstained.json()["baseline_outcome"] is None
    assert abstained.json()["target_outcome"] is None
    assert abstained.json()["paired_difference"] is None

    unsupported = _request(client, dataset_id, treatment="not_declared")
    assert unsupported.status_code == 200
    assert unsupported.json()["status"] == "UNSUPPORTED"
    assert unsupported.json()["baseline_outcome"] is None
    assert unsupported.json()["target_outcome"] is None
    assert unsupported.json()["paired_difference"] is None

    invalid_value = _request(client, dataset_id, target_value=9.0)
    assert invalid_value.status_code == 200
    assert invalid_value.json()["status"] == "UNSUPPORTED"
    assert invalid_value.json()["baseline_outcome"] is None
    assert invalid_value.json()["target_outcome"] is None
    assert invalid_value.json()["paired_difference"] is None


@pytest.mark.parametrize(
    "payload, expected_status",
    [
        ({"treatment": ""}, 422),
        ({"treatment": "control", "outcome": "control"}, 422),
        ({"dataset_fingerprint": "f" * 64}, 422),
        ({"graph_fingerprint": "f" * 64}, 422),
        ({"specification_id": "client-value"}, 422),
        ({"variable_ids": ["control"]}, 422),
    ],
)
def test_malformed_or_provenance_override_requests_are_rejected(client, payload, expected_status):
    dataset_id = _register(client)
    response = _request(client, dataset_id, **payload)
    assert response.status_code == expected_status


def test_non_finite_json_number_is_a_validation_error(client):
    dataset_id = _register(client)
    content = (
        '{"treatment":"control","outcome":"outcome",'
        '"baseline_value":-0.2,"target_value":NaN}'
    )
    response = client.post(
        f"/api/datasets/{dataset_id}/engineer-graphs/api_prediction_graph/conditional-predictions",
        content=content,
        headers={"content-type": "application/json"},
    )
    assert response.status_code == 422


def test_corrupt_dataset_storage_is_sanitized(client, monkeypatch):
    dataset_id = _register(client)
    registry = server.app.state.session_registry

    def fail(_dataset_id):
        raise DatasetStoreError("private local storage path")

    monkeypatch.setattr(registry, "get_dataset", fail)
    response = _request(client, dataset_id)
    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "dataset_store_error"
    assert "private local storage path" not in response.text

    monkeypatch.undo()
    registry = server.app.state.session_registry
    monkeypatch.setattr(registry, "get_dataset_specification", fail)
    corrupt_specification = _request(client, dataset_id)
    assert corrupt_specification.status_code == 500
    assert corrupt_specification.json()["detail"]["code"] == "dataset_store_error"
    assert "private local storage path" not in corrupt_specification.text


def test_graph_store_failure_is_sanitized(client, monkeypatch):
    dataset_id = _register(client)
    store_type = type(server.app.state.engineer_graph_store)

    def fail(self, graph_id):
        raise EngineerGraphStoreError("private local storage path")

    monkeypatch.setattr(store_type, "get", fail)
    response = _request(client, dataset_id)
    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "engineer_graph_store_error"
    assert "private local storage path" not in response.text


def test_provider_exception_is_sanitized_and_no_identification_components_are_called(client, monkeypatch):
    dataset_id = _register(client)

    class ProviderFailure:
        def simulate(self, *args, **kwargs):
            raise RuntimeError("private model detail")

    def forbidden(*args, **kwargs):
        raise AssertionError("discovered graph identification must not be invoked")

    monkeypatch.setattr(server, "EngineerDeclaredDAGSimulationProvider", ProviderFailure)
    monkeypatch.setattr(server.InterventionIdentifier, "identify", forbidden)
    monkeypatch.setattr(server, "SCMBuilder", forbidden)
    response = _request(client, dataset_id)
    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "conditional_prediction_failed"
    assert "private model detail" not in response.text
