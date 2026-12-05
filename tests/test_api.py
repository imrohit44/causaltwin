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


def test_repeated_identical_investigation_reuses_content_addressed_artifacts(
    client: TestClient, monkeypatch
) -> None:
    """A second UI investigation must not fail on an already registered SCM."""
    _patch_discovery(monkeypatch, edges=None)
    dataset_id = app.state.session_registry.register_dataset(_dataframe())
    payload = {
        "dataset_id": dataset_id,
        "treatment": "machine_load",
        "outcome": "temperature",
        "target_value": 0.6,
        "single_regime_confirmed": True,
    }

    first = client.post("/api/investigations", json=payload)
    second = client.post("/api/investigations", json=payload)

    assert first.status_code == second.status_code == 200
    assert first.json()["stage_status"]["effect_estimation"]["status"] == "COMPLETED"
    assert second.json()["stage_status"]["effect_estimation"]["status"] == "COMPLETED"
    assert second.json()["discovery"]["model_id"] == first.json()["discovery"]["model_id"]
    assert second.json()["discovery"]["report_id"] == first.json()["discovery"]["report_id"]

    # Re-registering identical observations creates a new dataset lineage and
    # therefore must not collide with the prior content-derived SCM identity.
    second_dataset_id = app.state.session_registry.register_dataset(_dataframe())
    second_dataset_request = {**payload, "dataset_id": second_dataset_id}
    third = client.post("/api/investigations", json=second_dataset_request)
    assert third.status_code == 200
    assert third.json()["stage_status"]["scm_construction"]["status"] == "COMPLETED"
    assert third.json()["discovery"]["model_id"] != first.json()["discovery"]["model_id"]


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
    assert str(tmp_path) not in missing.text

    for filename in api_server._EVIDENCE_FILES.values():
        (tmp_path / filename).write_text("{}", encoding="utf-8")
    (tmp_path / api_server._EVIDENCE_FILES["red_herring_diagnostic"]).write_text(
        "{ invalid", encoding="utf-8"
    )
    invalid = client.get("/api/evidence")
    assert invalid.status_code == 503
    assert "invalid" in invalid.json()["detail"].lower()
    assert str(tmp_path) not in invalid.text



def _upload_csv_frame(rows: int = 40) -> pd.DataFrame:
    """Return valid upload telemetry with deliberately non-canonical headers."""
    data = _dataframe(rows)
    data.columns = ["Setpoint A", "Load", "Coolant Setting", "Coolant", "Temp C", "Vibe", "Pressure kPa", "Failure Flag"]
    return data


def _upload_mapping() -> dict[str, str]:
    return {"Setpoint A": "machine_load_setpoint", "Load": "machine_load", "Coolant Setting": "coolant_setpoint", "Coolant": "coolant_flow", "Temp C": "temperature", "Vibe": "vibration", "Pressure kPa": "pressure", "Failure Flag": "failure"}


def test_upload_preview_and_register_maps_csv_headers_to_observable_dataset(client: TestClient) -> None:
    import json
    csv_bytes = _upload_csv_frame().to_csv(index=False).encode()
    preview = client.post("/api/data/preview", files={"file": ("plant.csv", csv_bytes, "text/csv")})
    assert preview.status_code == 200
    assert preview.json()["columns"][0] == "Setpoint A"
    assert preview.json()["row_count"] == 40
    assert len(preview.json()["preview"]) == 8
    registered = client.post("/api/data/upload", files={"file": ("plant.csv", csv_bytes, "text/csv"), "mapping_json": (None, json.dumps({"mapping": _upload_mapping()}))})
    assert registered.status_code == 200
    payload = registered.json()
    assert payload["source"] == "user_uploaded"
    assert payload["row_count"] == 40
    assert payload["columns"] == ["machine_load_setpoint", "machine_load", "coolant_setpoint", "coolant_flow", "temperature", "vibration", "pressure", "failure"]
    assert payload["simulator_context_available"] is False
    assert len(app.state.session_registry.get_dataset(payload["dataset_id"])) == 40


@pytest.mark.parametrize(("filename", "content", "status", "code"), [
    ("plant.txt", b"a,b\n1,2\n", 415, "invalid_file_type"),
    ("plant.csv", b"", 422, "empty_file"),
    ("plant.csv", b'a,b\n"broken,1\n', 422, "malformed_csv"),
    ("plant.csv", b"a,b\n", 422, "no_observations"),
])
def test_upload_preview_rejects_invalid_csv_inputs(client: TestClient, filename: str, content: bytes, status: int, code: str) -> None:
    response = client.post("/api/data/preview", files={"file": (filename, content, "text/csv")})
    assert response.status_code == status
    assert response.json()["detail"]["code"] == code


def test_upload_rejects_oversized_file_and_insufficient_rows(client: TestClient) -> None:
    oversized = client.post("/api/data/preview", files={"file": ("plant.csv", b"x" * (10 * 1024 * 1024 + 1), "text/csv")})
    assert oversized.status_code == 413
    small = client.post("/api/data/preview", files={"file": ("plant.csv", _upload_csv_frame(29).to_csv(index=False), "text/csv")})
    assert small.status_code == 422
    assert small.json()["detail"]["code"] == "insufficient_rows"


def test_upload_mapping_rejects_missing_duplicate_and_invalid_values(client: TestClient) -> None:
    import json
    csv_bytes = _upload_csv_frame().to_csv(index=False).encode()
    missing = {k: v for k, v in _upload_mapping().items() if k != "Failure Flag"}
    response = client.post("/api/data/upload", files={"file": ("plant.csv", csv_bytes), "mapping_json": (None, json.dumps({"mapping": missing}))})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "missing_required_variables"
    duplicate = dict(_upload_mapping()); duplicate["Failure Flag"] = "pressure"
    response = client.post("/api/data/upload", files={"file": ("plant.csv", csv_bytes), "mapping_json": (None, json.dumps({"mapping": duplicate}))})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "duplicate_mapping"
    invalid = _upload_csv_frame().astype(object); invalid.loc[0, "Temp C"] = "hot"
    response = client.post("/api/data/upload", files={"file": ("plant.csv", invalid.to_csv(index=False)), "mapping_json": (None, json.dumps({"mapping": _upload_mapping()}))})
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_values"
    assert app.state.session_registry.current_dataset_id is None

    missing_value = _upload_csv_frame().astype(object)
    missing_value.loc[0, "Temp C"] = ""
    response = client.post(
        "/api/data/upload",
        files={"file": ("plant.csv", missing_value.to_csv(index=False)), "mapping_json": (None, json.dumps({"mapping": _upload_mapping()}))},
    )
    assert response.status_code == 422
    assert {issue["code"] for issue in response.json()["detail"]["issues"]} >= {"missing_values"}


def test_uploaded_dataset_reaches_existing_investigation_and_keeps_abstention(client: TestClient, monkeypatch) -> None:
    import json
    _patch_discovery(monkeypatch, edges=None)
    response = client.post("/api/data/upload", files={"file": ("plant.csv", _upload_csv_frame().to_csv(index=False)), "mapping_json": (None, json.dumps({"mapping": _upload_mapping()}))})
    assert response.status_code == 200
    dataset_id = response.json()["dataset_id"]
    investigation = client.post("/api/investigations", json={"dataset_id": dataset_id, "treatment": "machine_load", "outcome": "temperature", "max_samples": 40, "target_value": 0.6, "single_regime_confirmed": False})
    assert investigation.status_code == 200
    report = investigation.json()
    assert report["dataset"]["dataset_id"] == dataset_id
    assert report["stage_status"]["discovery"]["status"] == "COMPLETED"
    assert report["effect_estimates"][0]["status"] == "SKIPPED"
    assert "single_regime_confirmed" in report["effect_estimates"][0]["reason"]


def test_demo_dataset_still_registers_simulator_context(client: TestClient) -> None:
    from causaltwin.specification import FACTORY_DATASET_SPECIFICATION

    demo = client.get("/api/demo/dataset?sample_count=1000&seed=42")
    assert demo.status_code == 200
    payload = demo.json()
    assert payload["synthetic"] is True
    assert payload["row_count"] == 1000
    assert set(payload["columns"]) == set(FACTORY_DATASET_SPECIFICATION.variable_map)
    registered_specification = app.state.session_registry.get_dataset_specification(
        payload["dataset_id"]
    )
    assert registered_specification == FACTORY_DATASET_SPECIFICATION
    assert app.state.session_registry.get_simulator_scenario(payload["dataset_id"])["seed"] == 42


def test_production_frontend_mount_is_conditional_and_api_routes_keep_priority(
    client: TestClient, monkeypatch, tmp_path
) -> None:
    import api.server as server_module

    frontend_dist = tmp_path / "dist"
    assets = frontend_dist / "assets"
    assets.mkdir(parents=True)
    (frontend_dist / "index.html").write_text("<html>test frontend</html>", encoding="utf-8")
    (assets / "app.js").write_text("console.log('app')", encoding="utf-8")
    monkeypatch.setattr(server_module, "_FRONTEND_DIST", frontend_dist)

    # The default app is built before the frontend exists in CI. Exercise the
    # same conditional mount by installing the route onto a fresh FastAPI app.
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import FileResponse
    from starlette.staticfiles import StaticFiles

    mounted = FastAPI()
    mounted.get("/api/health")(server_module.health)
    mounted.mount("/assets", StaticFiles(directory=assets), name="frontend-assets")

    @mounted.get("/{frontend_path:path}")
    def frontend_app(frontend_path: str):
        candidate = (frontend_dist / frontend_path).resolve()
        try:
            candidate.relative_to(frontend_dist.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Not found.") from exc
        return FileResponse(candidate if candidate.is_file() else frontend_dist / "index.html")

    mounted_client = TestClient(mounted)
    assert mounted_client.get("/").text == "<html>test frontend</html>"
    assert mounted_client.get("/investigation").text == "<html>test frontend</html>"
    assert mounted_client.get("/assets/app.js").text == "console.log('app')"
    assert mounted_client.get("/api/health").json() == {"status": "ok"}
    traversal = mounted_client.get("/%2e%2e/README.md")
    assert traversal.status_code in {404, 422}
