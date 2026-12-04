"""API and structural tests for immutable generic discovery snapshots."""

from __future__ import annotations

import pandas as pd
import numpy as np
import pytest
from fastapi.testclient import TestClient

import api.server as api_server
from api.server import app
from causaltwin.mcp.session import SessionRegistry
from causaltwin.specification import DatasetSpecification, TimeSpecification, VariableSpecification


@pytest.fixture
def client() -> TestClient:
    registry = SessionRegistry()
    specification = DatasetSpecification(
        identifier="snapshot_process", version="1.0", domain_identifier="generic",
        variables=tuple(VariableSpecification(name, name.upper(), ("observed",), "continuous", discovery_eligible=True)
                        for name in ("a", "b", "c", "d", "e")),
        time=TimeSpecification(use_index=True),
    )
    frame = pd.DataFrame({name: range(100) for name in ("a", "b", "c", "d", "e")})
    dataset_id = registry.register_dataset(frame, specification=specification)
    app.state.session_registry = registry
    app.state.snapshot_test_dataset_id = dataset_id
    return TestClient(app)


def _graph(edges: list[tuple[str, str, str, str]]) -> dict:
    def notation(source: str, target: str, left: str, right: str) -> str:
        symbol = {("CIRCLE", "CIRCLE"): "o-o", ("TAIL", "ARROW"): "-->", ("TAIL", "TAIL"): "---", ("ARROW", "ARROW"): "<->"}[(left, right)]
        return f"{source} {symbol} {target}"
    return {"status": "SUCCESS", "variables": ["a", "b", "c", "d", "e"], "edges": [
        {"source": s, "target": t, "source_endpoint": left, "target_endpoint": right, "notation": notation(s, t, left, right)}
        for s, t, left, right in edges
    ], "endpoint_semantics": {"CIRCLE": "unresolved endpoint"}}


def _mock_discovery(monkeypatch: pytest.MonkeyPatch, *, method_override: str | None = None) -> None:
    first = _graph([("a", "b", "CIRCLE", "CIRCLE"), ("b", "c", "TAIL", "ARROW"), ("c", "d", "TAIL", "TAIL"), ("d", "e", "ARROW", "ARROW")])
    later = _graph([("a", "b", "TAIL", "ARROW"), ("b", "c", "TAIL", "ARROW"), ("d", "e", "ARROW", "ARROW"), ("a", "e", "CIRCLE", "CIRCLE")])

    def fake(dataset_id, payload, request):
        graph = first if payload.start_row == 0 else later
        method = method_override or payload.method
        return {
            "status": "SUCCESS", "investigation_id": f"report_{payload.start_row}_{payload.end_row}_{method}",
            "dataset_id": dataset_id, "specification_version": "1.0", "dataset_fingerprint": app.state.session_registry.get_dataset_fingerprint(dataset_id),
            "selected_variables": [{"identifier": name, "display_name": name.upper(), "data_type": "continuous", "unit": None, "roles": ["observed"]} for name in graph["variables"]],
            "window": {"start_row": payload.start_row, "end_row": payload.end_row, "temporal_axis_declared": True},
            "method": method, "discovery_configuration": {"algorithm": "fci", "ci_test": "kci", "alpha": payload.alpha, "max_samples": payload.max_samples, "seed": payload.seed, "subsampling_strategy": "uniform_random", "background_constraints_enabled": False},
            "assumptions": ["observational"], "capability_warnings": [], "limitations": [], "graph": graph,
            "discovery_report": {"edges": graph["edges"]},
        }
    monkeypatch.setattr(api_server, "investigate_generic_dataset", fake)


def _create(client: TestClient, dataset_id: str, windows=None, *, series: str = "line-a", method: str = "fci_kci"):
    return client.post(f"/api/datasets/{dataset_id}/graph-snapshots", json={
        "windows": windows or [{"start_row": 0, "end_row": 30}, {"start_row": 30, "end_row": 60}],
        "method": method, "selected_variables": ["a", "b", "c", "d", "e"],
        "alpha": 0.05, "max_samples": 30, "seed": 42, "series_id": series,
    })


def test_snapshot_creation_persists_success_and_failure_windows_and_repeated_ids(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_discovery(monkeypatch)
    dataset_id = app.state.snapshot_test_dataset_id
    response = _create(client, dataset_id, [{"start_row": 30, "end_row": 60}, {"start_row": 0, "end_row": 30}, {"start_row": 90, "end_row": 100}])
    assert response.status_code == 200, response.text
    payload = response.json()
    assert [item["window_start_row"] for item in payload["snapshots"]] == [0, 30, 90]
    assert [item["status"] for item in payload["snapshots"]] == ["SUCCESS", "SUCCESS", "FAILED"]
    assert payload["snapshots"][0]["report_reference"] == "report_0_30_fci_kci"
    assert payload["snapshots"][0]["dataset_fingerprint"] == app.state.session_registry.get_dataset_fingerprint(dataset_id)
    assert payload["snapshots"][0]["specification_version"] == "1.0"
    assert payload["snapshots"][0]["graph"]["edges"][0]["source_endpoint"] == "CIRCLE"
    snapshot_id = payload["snapshots"][0]["snapshot_id"]
    retrieved = client.get(f"/api/datasets/{dataset_id}/graph-snapshots/{snapshot_id}")
    original = retrieved.json()
    original["graph"]["edges"].clear()
    assert client.get(f"/api/datasets/{dataset_id}/graph-snapshots/{snapshot_id}").json()["graph"]["edges"]
    repeated = _create(client, dataset_id).json()["snapshots"]
    assert snapshot_id != repeated[0]["snapshot_id"]
    listed = client.get(f"/api/datasets/{dataset_id}/graph-snapshots?series_id=line-a").json()["snapshots"]
    assert len(listed) == 5


def test_snapshot_comparison_reports_each_edge_change_and_marks(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_discovery(monkeypatch)
    dataset_id = app.state.snapshot_test_dataset_id
    snapshots = _create(client, dataset_id).json()["snapshots"]
    response = client.post(f"/api/datasets/{dataset_id}/graph-snapshots/compare", json={
        "earlier_snapshot_id": snapshots[0]["snapshot_id"], "later_snapshot_id": snapshots[1]["snapshot_id"],
    })
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["status"] == "COMPARABLE"
    assert result["edge_set_jaccard"] == pytest.approx(3 / 5)
    assert result["edge_change_counts"] == {"persistent": 2, "appeared": 1, "disappeared": 1, "orientation_changed": 1}
    changed = next(item for item in result["edge_changes"] if item["category"] == "ORIENTATION_CHANGED")
    assert changed["earlier"]["endpoint_marks"] == ["CIRCLE", "CIRCLE"]
    assert changed["later"]["endpoint_marks"] == ["TAIL", "ARROW"]
    assert "does not establish" in changed["interpretation"]
    assert result["background_knowledge_provenance"]["earlier_constraints_enabled"] is False


def test_snapshot_comparison_marks_incompatible_configuration_not_comparable(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _mock_discovery(monkeypatch)
    dataset_id = app.state.snapshot_test_dataset_id
    first = _create(client, dataset_id).json()["snapshots"][0]
    second = _create(client, dataset_id, method="pc_fisherz", series="other").json()["snapshots"][0]
    compared = client.post(f"/api/datasets/{dataset_id}/graph-snapshots/compare", json={
        "earlier_snapshot_id": first["snapshot_id"], "later_snapshot_id": second["snapshot_id"],
    }).json()
    assert compared["status"] == "NOT_COMPARABLE"
    assert any("methods differ" in reason for reason in compared["reasons"])
    assert compared["edge_changes"] == []


def test_comparison_helper_reports_dataset_spec_and_variable_incompatibility() -> None:
    from causaltwin.graph_snapshots import compare_graph_snapshots
    first = {"status": "SUCCESS", "dataset_fingerprint": "x", "specification_identifier": "s", "specification_version": "1", "method": "fci_kci", "selected_variables": ["a"], "discovery_configuration": {"algorithm": "fci"}, "graph": {"variables": ["a"], "edges": []}}
    second = {**first, "dataset_fingerprint": "y", "specification_version": "2", "selected_variables": ["b"], "graph": {"variables": ["b"], "edges": []}}
    result = compare_graph_snapshots(first, second)
    assert result["status"] == "NOT_COMPARABLE"
    assert result["variables_only_in_earlier"] == ["a"]
    assert result["variables_only_in_later"] == ["b"]
    assert result["edge_set_jaccard"] is None


def test_snapshot_endpoint_reuses_live_generic_discovery(client: TestClient) -> None:
    dataset_id = app.state.snapshot_test_dataset_id
    rng = np.random.default_rng(77)
    values = rng.normal(size=300)
    frame = pd.DataFrame({"a": values, "b": .4 * values + rng.normal(size=300), "c": rng.normal(size=300), "d": rng.normal(size=300), "e": rng.normal(size=300)})
    registry: SessionRegistry = app.state.session_registry
    specification = registry.get_dataset_specification(dataset_id)
    dataset_id = registry.register_dataset(frame, specification=specification)
    response = client.post(f"/api/datasets/{dataset_id}/graph-snapshots", json={
        "windows": [{"start_row": 0, "end_row": 150}, {"start_row": 150, "end_row": 300}],
        "method": "pc_fisherz", "max_samples": 100, "seed": 42, "alpha": 0.05,
    })
    assert response.status_code == 200, response.text
    snapshots = response.json()["snapshots"]
    assert len(snapshots) == 2
    assert all(snapshot["investigation_id"] for snapshot in snapshots)
    assert all(snapshot["graph"]["variables"] == ["a", "b", "c", "d", "e"] for snapshot in snapshots)
