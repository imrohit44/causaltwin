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
