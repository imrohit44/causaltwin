"""HTTP-level tests for the investigations API."""

from __future__ import annotations

from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from api.server import app
from causaltwin.mcp.session import SessionRegistry


@pytest.fixture
def client() -> TestClient:
    app.state.session_registry = SessionRegistry()
    return TestClient(app)


def _dataframe(rows: int = 80) -> pd.DataFrame:
    positions = np.arange(rows)
    return pd.DataFrame(
        {
            "machine_load_setpoint": 0.2 + (positions % 20) * 0.02,
            "machine_load": 0.25 + (positions % 25) * 0.025,
            "coolant_setpoint": 10.0 + (positions % 15),
            "coolant_flow": 12.0 + (positions % 17),
            "temperature": 40.0 + (positions % 25) * 1.5,
            "vibration": 1.0 + (positions % 10) * 0.2,
            "pressure": 30.0 + (positions % 30) * 3.0,
            "failure": positions % 2,
        }
    )


def _report_for(data: pd.DataFrame, *, edges, status: str = "SUCCESS"):
    from causaltwin._fingerprints import compute_dataset_fingerprint
    from causaltwin.discovery.models import DiscoveryReport

    return DiscoveryReport(
        status=status,
        algorithm="fci",
        ci_test="kci",
        alpha=0.05,
        n_rows_input=len(data),
        n_rows_used=len(data),
        variables=tuple(str(column) for column in data.columns),
        edges=tuple(edges),
        sampling_strategy="uniform_random",
        subsampled=False,
        regime_label=None,
        enforce_setpoint_tiers=False,
        assumptions=("Deterministic HTTP integration fixture.",),
        limitations=("Fixture graph is not a physical mechanism claim.",),
        n_rows_window=len(data),
        window_start_row=0,
        window_end_row=len(data),
        source_dataset_fingerprint=compute_dataset_fingerprint(data),
    )


def _patch_discovery(monkeypatch, *, edges, status: str = "SUCCESS") -> None:
    from causaltwin.discovery.models import DiscoveredEdge
    from causaltwin.mcp import investigation as investigation_module

    report_edges = edges or (
        DiscoveredEdge(
            "machine_load_setpoint",
            "machine_load",
            "TAIL",
            "ARROW",
            "machine_load_setpoint --> machine_load",
        ),
        DiscoveredEdge(
            "machine_load",
            "temperature",
            "TAIL",
            "ARROW",
            "machine_load --> temperature",
        ),
    )

    def discover(
        self,
        data,
        regime_label=None,
        *,
        start_row=None,
        end_row=None,
        known_boundary_positions=None,
    ):
        _ = self, regime_label, known_boundary_positions
        start = 0 if start_row is None else start_row
        end = len(data) if end_row is None else end_row
        return _report_for(
            data.iloc[start:end],
            edges=report_edges,
            status=status,
        )

    monkeypatch.setattr(
        investigation_module.CausalDiscoveryEngine, "discover", discover
    )


def test_post_investigations_returns_complete_successful_report(
    client: TestClient, monkeypatch
) -> None:
    _patch_discovery(monkeypatch, edges=None)
    dataset_id = app.state.session_registry.register_dataset(_dataframe())

    response = client.post(
        "/api/investigations",
        json={
            "dataset_id": dataset_id,
            "treatment": "machine_load",
            "outcome": "temperature",
            "target_value": 0.6,
            "single_regime_confirmed": True,
        },
    )

    assert response.status_code == 200
    report = response.json()
    assert report["dataset"]["dataset_id"] == dataset_id
    assert report["discovery"]["report"]["status"] == "SUCCESS"
    assert report["interventions"]["candidates"][0]["identification"]["status"] == (
        "IDENTIFIED"
    )
    assert report["effect_estimates"][0]["status"] == "ESTIMATED"
    assert report["limitations"]
    assert report["stage_status"] == {
        "telemetry": {"status": "COMPLETED"},
        "data_quality": {"status": "COMPLETED"},
        "regime_assessment": {
            "status": "UNAVAILABLE",
            "reason": (
                "Reference and current windows were not supplied; no "
                "observational regime comparison was performed."
            ),
        },
        "discovery_window": {"status": "COMPLETED"},
        "discovery": {"status": "COMPLETED"},
        "scm_construction": {"status": "COMPLETED"},
        "intervention_identification": {"status": "COMPLETED"},
        "effect_estimation": {"status": "COMPLETED"},
        "intervention_simulation": {
            "status": "NOT_REQUESTED",
            "reason": "No simulator interventions were requested.",
        },
    }


def test_post_investigations_preserves_identification_abstention(
    client: TestClient, monkeypatch
) -> None:
    from causaltwin.discovery.models import DiscoveredEdge

    _patch_discovery(
        monkeypatch,
        edges=(
            DiscoveredEdge(
                "machine_load_setpoint",
                "machine_load",
                "TAIL",
                "TAIL",
                "machine_load_setpoint --- machine_load",
            ),
        ),
    )
    dataset_id = app.state.session_registry.register_dataset(_dataframe())

    response = client.post(
        "/api/investigations",
        json={
            "dataset_id": dataset_id,
            "treatment": "machine_load",
            "outcome": "temperature",
            "target_value": 0.6,
            "single_regime_confirmed": True,
        },
    )

    assert response.status_code == 200
    report = response.json()
    assert report["stage_status"]["intervention_identification"]["status"] == (
        "ABSTAINED"
    )
    assert report["stage_status"]["effect_estimation"]["status"] == "SKIPPED"
    assert report["effect_estimates"][0]["status"] == "SKIPPED"
    assert report["limitations"]


def test_post_investigations_rejects_invalid_parameters(
    client: TestClient,
) -> None:
    dataset_id = app.state.session_registry.register_dataset(_dataframe())

    response = client.post(
        "/api/investigations",
        json={
            "dataset_id": dataset_id,
            "treatment": "machine_load",
            "outcome": "temperature",
            "alpha": 1.0,
        },
    )

    assert response.status_code == 422
    assert "alpha must be strictly between 0 and 1" in response.text

    missing_treatment = client.post(
        "/api/investigations",
        json={"dataset_id": dataset_id, "outcome": "temperature"},
    )
    missing_outcome = client.post(
        "/api/investigations",
        json={"dataset_id": dataset_id, "treatment": "machine_load"},
    )
    assert missing_treatment.status_code == 422
    assert missing_outcome.status_code == 422


def test_post_investigations_returns_not_found_for_unknown_dataset(
    client: TestClient,
) -> None:
    response = client.post(
        "/api/investigations",
        json={
            "dataset_id": "ds_missing",
            "treatment": "machine_load",
            "outcome": "temperature",
        },
    )

    assert response.status_code == 404
    assert "Unknown dataset_id" in response.json()["detail"]


def test_demo_dataset_returns_observable_synthetic_data_and_reproducibility_metadata(
    client: TestClient,
) -> None:
    response = client.get("/api/demo/dataset?sample_count=1000&seed=42")

    assert response.status_code == 200
    payload = response.json()
    assert payload["synthetic"] is True
    assert payload["row_count"] == 1000
    assert payload["seed"] == 42
    assert payload["regime_metadata"]["known_change_timestep"] == 500
    assert "internal_stress" not in payload["columns"]
    assert "internal_stress" not in payload["preview"][0]
    assert len(payload["preview"]) == 12
    assert app.state.session_registry.get_dataset(payload["dataset_id"]).shape[0] == 1000


def test_demo_dataset_rejects_invalid_count(client: TestClient) -> None:
    response = client.get("/api/demo/dataset?sample_count=10")
    assert response.status_code == 422


def test_simulate_intervention_uses_registered_simulator_context(
    client: TestClient,
) -> None:
    response = client.get("/api/demo/dataset?sample_count=1000&seed=42")
    dataset_id = response.json()["dataset_id"]

    result = client.post(
        "/api/interventions/simulate",
        json={
            "dataset_id": dataset_id,
            "control_variable": "machine_load_setpoint",
            "intervention_value": 0.3,
        },
    )

    assert result.status_code == 200
    payload = result.json()
    assert payload["simulation_only"] is True
    assert payload["seed"] == 42
    assert payload["n_observations"] == 1000
    assert payload["intervention_value"] == 0.3
    assert "ground_truth" not in payload
    assert payload["metric_deltas"]["failure_rate"]["relative_change"] is not None


def test_simulate_intervention_rejects_invalid_control_or_unknown_dataset(
    client: TestClient,
) -> None:
    invalid = client.post(
        "/api/interventions/simulate",
        json={
            "dataset_id": "ds_missing",
            "control_variable": "temperature",
            "intervention_value": 50.0,
        },
    )
    missing = client.post(
        "/api/interventions/simulate",
        json={
            "dataset_id": "ds_missing",
            "control_variable": "coolant_setpoint",
            "intervention_value": 35.0,
        },
    )
    assert invalid.status_code == 422
    assert missing.status_code == 404


def test_evidence_endpoint_returns_all_canonical_source_values(client: TestClient) -> None:
    from pathlib import Path
    import json

    response = client.get("/api/evidence")
    assert response.status_code == 200
    payload = response.json()
    assert set(payload["evidence"]) == {
        "red_herring_diagnostic", "dose_response_sweep",
        "constrained_fci_experiment", "diagnostic_report",
    }
    assert payload["evidence"]["red_herring_diagnostic"]["results"]["marginal"]["description"] == (
        json.loads(Path("results/diag_results.json").read_text(encoding="utf-8"))["results"]["marginal"]["description"]
    )
    assert len(payload["evidence"]["dose_response_sweep"]["sweep_results"]) == 10
    for metadata in payload["metadata"].values():
        assert metadata["evidence_type"] == "precomputed synthetic simulator evidence"
    assert payload["metadata"]["red_herring_diagnostic"]["seed"] == 42


def test_evidence_endpoint_reports_missing_and_invalid_source_files(
    client: TestClient, tmp_path, monkeypatch
) -> None:
    import api.server as api_server

    monkeypatch.setattr(api_server, "_RESULTS_DIR", tmp_path)
    missing = client.get("/api/evidence")
    assert missing.status_code == 503
    assert "missing" in missing.json()["detail"].lower()

    for filename in api_server._EVIDENCE_FILES.values():
        (tmp_path / filename).write_text("{}", encoding="utf-8")
    (tmp_path / api_server._EVIDENCE_FILES["red_herring_diagnostic"]).write_text(
        "{ invalid", encoding="utf-8"
    )
    invalid = client.get("/api/evidence")
    assert invalid.status_code == 503
    assert "invalid" in invalid.json()["detail"].lower()
