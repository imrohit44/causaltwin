from __future__ import annotations

import json

from fastapi import HTTPException
from fastapi.testclient import TestClient
import numpy as np
import pandas as pd
import pytest

from api.server import _map_uploaded_telemetry, app
from causaltwin.dataset_store import SQLiteDatasetStore
from causaltwin.mcp.session import SessionRegistry
from causaltwin.scm.builder import compute_dataset_fingerprint


SAMPLE_COLUMNS = [
    "time_step", "machine_load", "ambient_temperature", "coolant_setpoint",
    "coolant_flow", "temperature", "vibration", "pressure", "failure", "regime",
]
SAMPLE_MAPPING = {
    name: name for name in (
        "machine_load", "coolant_setpoint", "coolant_flow", "temperature",
        "vibration", "pressure", "failure",
    )
}


def _sample_frame(rows: int = 48) -> pd.DataFrame:
    x = np.arange(rows)
    return pd.DataFrame({
        "time_step": x,
        "machine_load": 0.5 + (x % 10) * 0.02,
        "ambient_temperature": 84 + (x % 14),
        "coolant_setpoint": 22 + (x % 10) * 0.5,
        "coolant_flow": 5.5 + (x % 8) * 0.2,
        "temperature": 50 + (x % 12),
        "vibration": 0.7 + (x % 10) * 0.3,
        "pressure": 60 + (x % 9),
        "failure": x % 2,
        "regime": x >= rows // 2,
    }, columns=SAMPLE_COLUMNS)


def test_factory_upload_keeps_exact_name_mapping_and_missing_setpoint_is_rejected() -> None:
    raw = _sample_frame()
    with pytest.raises(HTTPException) as exc:
        _map_uploaded_telemetry(raw, SAMPLE_MAPPING, filename="causaltwin_industrial_dataset_v2.csv")
    assert exc.value.status_code == 422
    assert exc.value.detail["code"] == "missing_required_variables"
    assert "machine_load_setpoint" in exc.value.detail["missing_variables"]


def test_exact_name_mapping_preserves_canonical_measurement_values() -> None:
    raw = _sample_frame()
    raw.insert(1, "machine_load_setpoint", 0.2 + np.arange(len(raw)) % 20 * 0.02)
    mapping = {name: name for name in (
        "machine_load_setpoint", "machine_load", "coolant_setpoint", "coolant_flow",
        "temperature", "vibration", "pressure", "failure",
    )}
    mapped, metadata = _map_uploaded_telemetry(raw, mapping, filename="ordinary_factory.csv")
    assert list(mapped.columns) == [
        "machine_load_setpoint", "machine_load", "coolant_setpoint", "coolant_flow",
        "temperature", "vibration", "pressure", "failure",
    ]
    pd.testing.assert_series_equal(mapped["coolant_setpoint"], raw["coolant_setpoint"], check_names=False)
    assert metadata["synthetic_columns"] == []
    assert set(metadata["unmapped_source_columns"]) == {"time_step", "ambient_temperature", "regime"}


def test_factory_v2_rejects_time_step_or_misnamed_sources_for_canonical_columns() -> None:
    raw = _sample_frame()
    bad_setpoint = {**SAMPLE_MAPPING, "time_step": "machine_load_setpoint"}
    with pytest.raises(HTTPException) as exc:
        _map_uploaded_telemetry(raw, bad_setpoint, filename="causaltwin_industrial_dataset_v2.csv")
    assert exc.value.detail["code"] == "invalid_setpoint_source"

    swapped = {**SAMPLE_MAPPING, "coolant_flow": "coolant_setpoint", "coolant_setpoint": "coolant_flow"}
    with pytest.raises(HTTPException) as exc:
        _map_uploaded_telemetry(raw, swapped, filename="causaltwin_industrial_dataset_v2.csv")
    assert exc.value.detail["code"] == "factory_sample_mapping_mismatch"


def test_synthetic_setpoint_is_explicit_bounded_and_deterministic() -> None:
    raw = _sample_frame()
    first, metadata = _map_uploaded_telemetry(
        raw,
        SAMPLE_MAPPING,
        synthetic_machine_load_setpoint=True,
        filename="causaltwin_industrial_dataset_v2.csv",
    )
    second, _ = _map_uploaded_telemetry(
        raw,
        SAMPLE_MAPPING,
        synthetic_machine_load_setpoint=True,
        filename="causaltwin_industrial_dataset_v2.csv",
    )
    assert first["machine_load_setpoint"].equals(second["machine_load_setpoint"])
    assert first["machine_load_setpoint"].between(0.1, 1.0).all()
    assert metadata["synthetic_columns"] == ["machine_load_setpoint"]
    assert "not a measured" not in metadata["synthetic_setpoint_method"]
    assert set(metadata["unmapped_source_columns"]) == {"time_step", "ambient_temperature", "regime"}
    assert metadata["unmapped_source_data"]["time_step"] == raw["time_step"].tolist()


def test_synthetic_setpoint_cannot_be_enabled_for_an_ordinary_upload() -> None:
    raw = _sample_frame()
    with pytest.raises(HTTPException) as exc:
        _map_uploaded_telemetry(raw, SAMPLE_MAPPING, synthetic_machine_load_setpoint=True, filename="customer.csv")
    assert exc.value.detail["code"] == "synthetic_setpoint_not_allowed"


def test_mapping_rejects_duplicate_targets_and_nonexistent_sources() -> None:
    raw = _sample_frame()
    with pytest.raises(HTTPException) as exc:
        _map_uploaded_telemetry(raw, {"machine_load": "failure", "failure": "failure"})
    assert exc.value.detail["code"] == "duplicate_mapping"
    with pytest.raises(HTTPException) as exc:
        _map_uploaded_telemetry(raw, {**SAMPLE_MAPPING, "missing": "machine_load_setpoint"})
    assert exc.value.detail["code"] == "unknown_source_column"


def test_upload_dataset_survives_registry_recreation_and_supports_investigation(tmp_path) -> None:
    store = SQLiteDatasetStore(tmp_path / "datasets.sqlite3")
    original_registry = SessionRegistry(dataset_store=store)
    previous_registry = app.state.session_registry
    app.state.session_registry = original_registry
    try:
        with TestClient(app) as client:
            response = client.post(
                "/api/data/upload",
                files={"file": ("causaltwin_industrial_dataset_v2.csv", _sample_frame().to_csv(index=False), "text/csv")},
                data={"mapping_json": json.dumps({"mapping": SAMPLE_MAPPING, "synthetic_machine_load_setpoint": True})},
            )
            assert response.status_code == 200, response.text
            uploaded = response.json()
            dataset_id = uploaded["dataset_id"]
            assert uploaded["mapping_metadata"]["synthetic_columns"] == ["machine_load_setpoint"]
            assert uploaded["mapping_metadata"]["unmapped_source_columns"] == ["time_step", "ambient_temperature", "regime"]

            expected = original_registry.get_dataset(dataset_id)
            expected_fingerprint = uploaded["dataset_fingerprint"]
            restarted_registry = SessionRegistry(dataset_store=SQLiteDatasetStore(store.path))
            app.state.session_registry = restarted_registry
            restored = restarted_registry.get_dataset(dataset_id)
            assert compute_dataset_fingerprint(restored) == expected_fingerprint
            assert restored.equals(expected)

            investigation = client.post("/api/investigations", json={
                "dataset_id": dataset_id,
                "treatment": "temperature",
                "outcome": "failure",
                "algorithm": "pc",
                "ci_test": "fisherz",
                "max_samples": 40,
                "seed": 7,
                "single_regime_confirmed": True,
            })
            assert investigation.status_code == 200, investigation.text
            assert investigation.json()["dataset"]["dataset_id"] == dataset_id
            assert investigation.json()["dataset"]["dataset_fingerprint"] == expected_fingerprint
    finally:
        app.state.session_registry = previous_registry
