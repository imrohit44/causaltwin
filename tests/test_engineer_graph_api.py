"""API tests for registering provenance-bound engineer graph declarations."""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.server import app
from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.engineer_graph_store import EngineerGraphStoreError
from causaltwin.mcp.session import SessionRegistry
from causaltwin.specification import DatasetSpecification, VariableSpecification, VariableValidation


@pytest.fixture
def client(tmp_path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CAUSALTWIN_ENGINEER_GRAPH_DB", str(tmp_path / "engineer-graphs.sqlite3"))
    app.state.session_registry = SessionRegistry()
    with TestClient(app) as test_client:
        yield test_client
    app.state.session_registry = SessionRegistry()


def _specification() -> DatasetSpecification:
    return DatasetSpecification(
        identifier="api_graph_spec",
        version="2",
        domain_identifier="generic_test",
        variables=(
            VariableSpecification(
                "setpoint", "Setpoint", ("observed", "actionable"), "continuous",
                validation=VariableValidation(0, 10), discovery_eligible=True,
                estimation_eligible=True, intervention_eligible=True,
            ),
            VariableSpecification(
                "failure", "Failure", ("observed", "outcome"), "binary",
                validation=VariableValidation(0, 1, (0, 1)), discovery_eligible=True,
                estimation_eligible=True,
            ),
        ),
    )


def _register_dataset(*, with_specification: bool = True) -> tuple[str, pd.DataFrame, DatasetSpecification | None]:
    rng = np.random.default_rng(99)
    data = pd.DataFrame({"setpoint": rng.uniform(1, 9, 120), "failure": np.tile([0, 1], 60)})
    specification = _specification() if with_specification else None
    dataset_id = app.state.session_registry.register_dataset(data, specification=specification)
    return dataset_id, data, specification


def _payload(**updates) -> dict:
    value = {
        "graph_id": "api_declared_graph",
        "graph_version": "1",
        "variable_ids": ["setpoint", "failure"],
        "edges": [{"source": "setpoint", "target": "failure"}],
        "author": "API test engineer",
        "source": "review:api-test",
        "declared_at": "2026-12-05T10:30:00+05:30",
        "assumptions": ["The direction is an explicit engineering assumption."],
    }
    value.update(updates)
    return value


def test_registers_canonical_graph_with_server_resolved_provenance(client: TestClient) -> None:
    dataset_id, data, specification = _register_dataset()
    response = client.post(f"/api/datasets/{dataset_id}/engineer-graphs", json=_payload())
    assert response.status_code == 200, response.text
    body = response.json()
    stored = app.state.engineer_graph_store.get("api_declared_graph")
    assert body["status"] == "REGISTERED"
    assert body["declaration"] == stored.to_dict()
    assert body["graph_fingerprint"] == stored.fingerprint
    assert body["declaration"]["dataset_id"] == dataset_id
    assert body["declaration"]["dataset_fingerprint"] == compute_dataset_fingerprint(data)
    assert body["declaration"]["specification_identifier"] == specification.identifier
    assert body["declaration"]["specification_version"] == specification.version
    assert body["compatibility"]["compatible"] is True
    assert body["compatibility"]["checked_variables"] == ["setpoint", "failure"]
    assert body["declaration"]["declared_at"] == datetime(2026, 12, 5, 5, tzinfo=timezone.utc).isoformat()


def test_client_cannot_override_server_dataset_fingerprint(client: TestClient) -> None:
    dataset_id, data, _ = _register_dataset()
    response = client.post(
        f"/api/datasets/{dataset_id}/engineer-graphs",
        json={**_payload(), "dataset_fingerprint": "f" * 64},
    )
    assert response.status_code == 422
    assert app.state.engineer_graph_store.list_for_dataset(dataset_id) == ()

    accepted = client.post(f"/api/datasets/{dataset_id}/engineer-graphs", json=_payload())
    assert accepted.status_code == 200
    assert accepted.json()["declaration"]["dataset_fingerprint"] == compute_dataset_fingerprint(data)


def test_unknown_dataset_and_missing_specification_have_structured_errors(client: TestClient) -> None:
    unknown = client.post("/api/datasets/ds_unknown/engineer-graphs", json=_payload())
    assert unknown.status_code == 404
    assert unknown.json()["detail"]["code"] == "unknown_dataset"

    dataset_id, _, _ = _register_dataset(with_specification=False)
    missing_spec = client.post(f"/api/datasets/{dataset_id}/engineer-graphs", json=_payload())
    assert missing_spec.status_code == 409
    assert missing_spec.json()["detail"]["code"] == "dataset_specification_required"


@pytest.mark.parametrize(
    ("changes", "expected_code"),
    [
        ({"variable_ids": ["setpoint", "not_declared"], "edges": [{"source": "setpoint", "target": "not_declared"}]}, "engineer_graph_incompatible"),
        ({"edges": [{"source": "setpoint", "target": "outside_graph"}]}, "invalid_engineer_graph"),
        ({"edges": [{"source": "setpoint", "target": "setpoint"}]}, "invalid_engineer_graph"),
    ],
)
def test_incompatible_variables_or_edges_are_not_persisted(client: TestClient, changes, expected_code: str) -> None:
    dataset_id, _, _ = _register_dataset()
    response = client.post(f"/api/datasets/{dataset_id}/engineer-graphs", json=_payload(**changes))
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == expected_code
    assert app.state.engineer_graph_store.list_for_dataset(dataset_id) == ()


@pytest.mark.parametrize("declared_at", ["not-a-timestamp", "2026-12-05T10:30:00"])
def test_invalid_or_naive_declaration_timestamp_is_rejected(client: TestClient, declared_at: str) -> None:
    dataset_id, _, _ = _register_dataset()
    response = client.post(f"/api/datasets/{dataset_id}/engineer-graphs", json=_payload(declared_at=declared_at))
    assert response.status_code == 422
    assert app.state.engineer_graph_store.list_for_dataset(dataset_id) == ()


def test_duplicate_graph_id_returns_conflict_without_overwrite(client: TestClient) -> None:
    dataset_id, _, _ = _register_dataset()
    url = f"/api/datasets/{dataset_id}/engineer-graphs"
    first = client.post(url, json=_payload())
    second = client.post(url, json=_payload(graph_version="2", assumptions=["A different declaration."]))
    assert first.status_code == 200
    assert second.status_code == 409
    assert second.json()["detail"]["code"] == "duplicate_engineer_graph_id"
    assert app.state.engineer_graph_store.get("api_declared_graph").version == "1"


def test_storage_failure_returns_sanitized_server_error(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset_id, _, _ = _register_dataset()
    store_type = type(app.state.engineer_graph_store)

    def fail_register(self, graph):
        raise EngineerGraphStoreError("private database detail")

    monkeypatch.setattr(store_type, "register", fail_register)
    response = client.post(f"/api/datasets/{dataset_id}/engineer-graphs", json=_payload())
    assert response.status_code == 500
    assert response.json()["detail"]["code"] == "engineer_graph_store_error"
    assert "private database detail" not in response.text
    assert app.state.engineer_graph_store.get("api_declared_graph") is None

