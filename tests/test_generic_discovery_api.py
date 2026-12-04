"""Integration tests for specification-driven generic causal discovery."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.server import app
from causaltwin.mcp.session import SessionRegistry


@pytest.fixture
def client() -> TestClient:
    app.state.session_registry = SessionRegistry()
    return TestClient(app)


def _spec(*, include_binary: bool = False, categorical: bool = False, eligible: bool = True) -> dict:
    variables = [
        {
            "identifier": name,
            "display_name": label,
            "roles": ["observed", *( ["outcome"] if name == "signal_c" else [])],
            "data_type": "continuous",
            "unit": "unit",
            "required": True,
            "discovery_eligible": eligible,
        }
        for name, label in (("signal_a", "Signal A"), ("signal_b", "Signal B"), ("signal_c", "Signal C"))
    ]
    if include_binary:
        variables.append({
            "identifier": "alarm",
            "display_name": "Alarm",
            "roles": ["observed", "outcome"],
            "data_type": "binary",
            "validation": {"allowed_values": [0, 1]},
            "required": True,
            "discovery_eligible": True,
        })
    if categorical:
        variables.append({
            "identifier": "mode",
            "display_name": "Mode",
            "roles": ["observed"],
            "data_type": "categorical",
            "validation": {"allowed_values": ["low", "high"]},
            "required": True,
            "discovery_eligible": True,
        })
    return {
        "identifier": "generic_process",
        "version": "2.3",
        "domain_identifier": "process_test",
        "variables": variables,
        "time": {"use_index": True, "ordering_policy": "require_monotonic"},
        "events": None,
        "metadata": {"source": "deterministic test fixture"},
        "domain_config": {},
    }


def _csv(rows: int = 100, *, include_binary: bool = False, categorical: bool = False) -> str:
    rng = np.random.default_rng(24)
    a = rng.normal(size=rows)
    b = 0.7 * a + rng.normal(scale=0.5, size=rows)
    c = -0.3 * a + 0.4 * b + rng.normal(scale=0.6, size=rows)
    frame = pd.DataFrame({"signal_a": a, "signal_b": b, "signal_c": c})
    if include_binary:
        frame["alarm"] = (np.arange(rows) % 2).astype(int)
    if categorical:
        frame["mode"] = np.where(np.arange(rows) % 2, "high", "low")
    return frame.to_csv(index=False)


def _ingest(client: TestClient, spec: dict, csv_text: str) -> dict:
    response = client.post(
        "/api/datasets/ingest",
        files={"file": ("process.csv", csv_text.encode(), "text/csv")},
        data={"specification_json": json.dumps(spec), "requested_operations_json": "[\"discovery\"]"},
    )
    assert response.status_code == 200, response.text
    return response.json()


def test_generic_continuous_dataset_reaches_existing_discovery_and_keeps_provenance(client: TestClient) -> None:
    ingested = _ingest(client, _spec(), _csv())
    response = client.post(
        f"/api/datasets/{ingested['dataset_id']}/investigations",
        json={"method": "pc_fisherz", "max_samples": 80, "seed": 9, "start_row": 10, "end_row": 90},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] in {"SUCCESS", "INSUFFICIENT_DATA"}
    assert result["dataset_fingerprint"] == ingested["dataset_fingerprint"]
    assert result["specification_version"] == "2.3"
    assert [item["identifier"] for item in result["selected_variables"]] == ["signal_a", "signal_b", "signal_c"]
    assert result["window"]["start_row"] == 10
    assert result["window"]["end_row"] == 90
    assert result["discovery_configuration"]["algorithm"] == "pc"
    assert result["discovery_configuration"]["ci_test"] == "fisherz"
    assert result["graph"]["variables"] == ["signal_a", "signal_b", "signal_c"]
    stored = app.state.session_registry.get_report(result["investigation_id"], dataset_id=ingested["dataset_id"])
    assert stored.source_dataset_fingerprint == ingested["dataset_fingerprint"]
    assert stored.window_start_row == 10 and stored.window_end_row == 90
    assert stored.to_dict()["dataset_specification_identifier"] == "generic_process"
    assert stored.to_dict()["dataset_specification_version"] == "2.3"


def test_generic_binary_variable_uses_fci_kci_numeric_path(client: TestClient) -> None:
    ingested = _ingest(client, _spec(include_binary=True), _csv(include_binary=True))
    response = client.post(
        f"/api/datasets/{ingested['dataset_id']}/investigations",
        json={"method": "fci_kci", "max_samples": 60, "seed": 3},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["method"] == "fci_kci"
    assert result["status"] in {"SUCCESS", "INSUFFICIENT_DATA"}
    assert result["graph"] is not None
    assert any("Binary variables use numeric" in warning for warning in result["capability_warnings"])


def test_generic_categorical_type_returns_unsupported_without_a_graph(client: TestClient) -> None:
    ingested = _ingest(client, _spec(categorical=True), _csv(categorical=True))
    response = client.post(
        f"/api/datasets/{ingested['dataset_id']}/investigations",
        json={"method": "fci_kci"},
    )
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "UNSUPPORTED"
    assert result["graph"] is None
    assert {item["identifier"] for item in result["unsupported_types"]} == {"mode"}


def test_generic_discovery_invalid_ids_selections_and_no_eligible_variables(client: TestClient) -> None:
    missing = client.post("/api/datasets/ds_missing/investigations", json={})
    assert missing.status_code == 404
    invalid = client.post("/api/datasets/%20/investigations", json={})
    assert invalid.status_code == 422
    ingested = _ingest(client, _spec(), _csv())
    bad_variable = client.post(
        f"/api/datasets/{ingested['dataset_id']}/investigations",
        json={"selected_variables": ["signal_a", "not_declared"]},
    )
    assert bad_variable.status_code == 422
    no_eligible = _ingest(client, _spec(eligible=False), _csv())
    result = client.post(f"/api/datasets/{no_eligible['dataset_id']}/investigations", json={}).json()
    assert result["status"] == "UNSUPPORTED"
    assert result["graph"] is None


def test_generic_discovery_rejects_pc_binary_and_windows_without_time_axis(client: TestClient) -> None:
    ingested = _ingest(client, _spec(include_binary=True), _csv(include_binary=True))
    result = client.post(
        f"/api/datasets/{ingested['dataset_id']}/investigations",
        json={"method": "pc_fisherz"},
    ).json()
    assert result["status"] == "UNSUPPORTED"
    assert result["graph"] is None

    no_time = _spec()
    no_time["time"] = None
    second = _ingest(client, no_time, _csv())
    windowed = client.post(
        f"/api/datasets/{second['dataset_id']}/investigations",
        json={"start_row": 0, "end_row": 50},
    )
    assert windowed.status_code == 422


def test_generic_discovery_does_not_treat_factory_dataset_as_specified(client: TestClient) -> None:
    dataset_id = app.state.session_registry.register_dataset(
        pd.DataFrame({"signal_a": [0.0] * 30, "signal_b": [1.0] * 30})
    )
    response = client.post(f"/api/datasets/{dataset_id}/investigations", json={})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "dataset_specification_required"
