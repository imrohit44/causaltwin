"""HTTP tests for the specification-driven CSV ingestion endpoint."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.server import app
from causaltwin.mcp.session import SessionRegistry


@pytest.fixture
def client() -> TestClient:
    app.state.session_registry = SessionRegistry()
    return TestClient(app)


def _specification(*, state_type: str = "categorical", with_events: bool = True) -> dict:
    return {
        "identifier": "water_process",
        "version": "1.0",
        "domain_identifier": "water_treatment",
        "variables": [
            {
                "identifier": "flow_rate",
                "display_name": "Flow rate",
                "roles": ["observed", "actionable"],
                "data_type": "continuous",
                "unit": "L/min",
                "validation": {"minimum": 0, "maximum": 100},
                "required": True,
                "discovery_eligible": True,
                "estimation_eligible": True,
                "intervention_eligible": True,
            },
            {
                "identifier": "tank_level",
                "display_name": "Tank level",
                "roles": ["observed", "outcome"],
                "data_type": "continuous",
                "unit": "%",
                "validation": {"minimum": 0, "maximum": 100},
                "discovery_eligible": True,
                "estimation_eligible": True,
            },
            {
                "identifier": "operating_state",
                "display_name": "Operating state",
                "roles": ["observed"],
                "data_type": state_type,
                "validation": {"allowed_values": ["normal", "alarm"]},
                "discovery_eligible": True,
            },
        ],
        "time": {
            "timestamp_column": "recorded_at",
            "timezone": "UTC",
            "expected_cadence": 1,
            "cadence_unit": "second",
            "ordering_policy": "require_monotonic",
            "duplicate_timestamp_policy": "reject",
            "gap_handling_policy": "warn",
        },
        "events": (
            {
                "event_timestamp_field": "event_time",
                "event_type_field": "event_type",
                "schema": [
                    {"identifier": "event_time", "data_type": "timestamp"},
                    {"identifier": "event_type", "data_type": "categorical"},
                ],
            }
            if with_events
            else None
        ),
        "metadata": {"source": "test dataset"},
        "domain_config": {},
    }


def _csv(rows: int = 30) -> str:
    start = datetime(2026, 1, 1, tzinfo=timezone.utc)
    frame = pd.DataFrame(
        {
            "recorded_at": [(start + timedelta(seconds=i)).isoformat() for i in range(rows)],
            "flow_rate": [str(10 + i / 10) for i in range(rows)],
            "tank_level": [str(50 + i / 10) for i in range(rows)],
            "operating_state": ["normal" if i % 5 else "alarm" for i in range(rows)],
            "operator_note": [f"note {i}" for i in range(rows)],
        }
    )
    return frame.to_csv(index=False)


def _upload(client: TestClient, csv_text: str, spec: dict | None = None, **data):
    form = {"specification_json": json.dumps(spec or _specification()), **data}
    return client.post(
        "/api/datasets/ingest",
        files={"file": ("water.csv", csv_text.encode("utf-8"), "text/csv")},
        data=form,
    )


def test_generic_ingestion_preserves_types_timestamp_and_extra_columns(client: TestClient) -> None:
    response = _upload(
        client,
        _csv(),
        selected_outcome="tank_level",
        selected_treatment="flow_rate",
        requested_operations_json=json.dumps(["discovery", "estimation", "temporal_analysis"]),
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert payload["source"] == "user_uploaded_generic"
    assert payload["row_count"] == 30
    assert payload["column_count"] == 5
    assert payload["validation"]["status"] == "WARNING"
    assert payload["validation"]["unmapped_columns"] == ["operator_note"]
    assert payload["timestamp_availability"]["available"] is True
    assert payload["declared_variables"][0]["roles"] == ["observed", "actionable"]
    assert payload["declared_variables"][2]["data_type"] == "categorical"
    assert payload["capability_assessment"]["selected_outcome_status"] == "SUPPORTED"
    assert payload["capability_assessment"]["operations"]["estimation"]["status"] == "REQUIRES_EVIDENCE"
    registered = app.state.session_registry.get_dataset(payload["dataset_id"])
    assert list(registered.columns) == ["recorded_at", "flow_rate", "tank_level", "operating_state", "operator_note"]
    assert isinstance(registered["recorded_at"].dtype, pd.DatetimeTZDtype)
    assert pd.api.types.is_float_dtype(registered["flow_rate"].dtype)
    assert registered["operating_state"].iloc[0] == "alarm"
    assert registered["operator_note"].iloc[-1] == "note 29"
    assert payload["event_ingestion"]["status"] == "UNSUPPORTED"
    assert payload["simulator_context_available"] is False


def test_generic_ingestion_rejects_invalid_specification_and_duplicate_ids(client: TestClient) -> None:
    invalid_type = _specification(state_type="datetime")
    response = _upload(client, _csv(), invalid_type)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_specification"
    duplicate = _specification()
    duplicate["variables"][1]["identifier"] = "flow_rate"
    response = _upload(client, _csv(), duplicate)
    assert response.status_code == 422
    assert "unique" in response.json()["detail"]["message"]
    assert app.state.session_registry.current_dataset_id is None


def test_generic_ingestion_rejects_missing_columns_and_bad_values(client: TestClient) -> None:
    response = _upload(client, "recorded_at,flow_rate\n" + "2026-01-01T00:00:00Z,1\n" * 30)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "missing_required_columns"

    invalid = pd.read_csv(pd.io.common.StringIO(_csv()), dtype=str)
    invalid.loc[3, "flow_rate"] = "bad"
    invalid.loc[4, "tank_level"] = ""
    invalid.loc[5, "operating_state"] = "unknown"
    invalid.loc[6, "flow_rate"] = "200"
    response = _upload(client, invalid.to_csv(index=False))
    assert response.status_code == 422
    issues = response.json()["detail"]["issues"]
    assert {issue["code"] for issue in issues} >= {"invalid_numeric_value", "missing_value", "not_allowed", "above_maximum"}
    assert app.state.session_registry.current_dataset_id is None


def test_generic_ingestion_enforces_timestamp_order_and_duplicate_policy(client: TestClient) -> None:
    frame = pd.read_csv(pd.io.common.StringIO(_csv()), dtype=str)
    frame.loc[1, "recorded_at"] = frame.loc[0, "recorded_at"]
    response = _upload(client, frame.to_csv(index=False))
    assert response.status_code == 422
    assert any(issue["code"] == "duplicate_timestamps" for issue in response.json()["detail"]["issues"])

    frame = pd.read_csv(pd.io.common.StringIO(_csv()), dtype=str)
    frame.loc[1, "recorded_at"] = "not-a-time"
    response = _upload(client, frame.to_csv(index=False))
    assert response.status_code == 422
    assert any(issue["code"] == "invalid_timestamp" for issue in response.json()["detail"]["issues"])


def test_generic_ingestion_rejects_file_and_row_limits_and_non_csv(client: TestClient) -> None:
    response = client.post(
        "/api/datasets/ingest",
        files={"file": ("water.txt", _csv().encode(), "text/plain")},
        data={"specification_json": json.dumps(_specification())},
    )
    assert response.status_code == 415

    response = client.post(
        "/api/datasets/ingest",
        files={"file": ("water.csv", b"x" * (10 * 1024 * 1024 + 1), "text/csv")},
        data={"specification_json": json.dumps(_specification())},
    )
    assert response.status_code == 413

    too_many_rows = "recorded_at,flow_rate,tank_level,operating_state,operator_note\n" + (
        "2026-01-01T00:00:00Z,1,2,normal,x\n" * 100_001
    )
    response = _upload(client, too_many_rows)
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "too_many_rows"


def test_generic_ingestion_supports_binary_and_integer_count_types(client: TestClient) -> None:
    spec = _specification(with_events=False)
    spec["variables"].extend(
        [
            {
                "identifier": "alarm_flag",
                "display_name": "Alarm flag",
                "roles": ["observed"],
                "data_type": "binary",
                "validation": {"allowed_values": [0, 1]},
            },
            {
                "identifier": "maintenance_count",
                "display_name": "Maintenance count",
                "roles": ["observed"],
                "data_type": "integer_count",
                "validation": {"minimum": 0},
            },
        ]
    )
    frame = pd.read_csv(pd.io.common.StringIO(_csv()), dtype=str)
    frame["alarm_flag"] = [str(index % 2) for index in range(len(frame))]
    frame["maintenance_count"] = [str(index % 4) for index in range(len(frame))]
    response = _upload(client, frame.to_csv(index=False), spec)
    assert response.status_code == 200, response.text
    payload = response.json()
    registered = app.state.session_registry.get_dataset(payload["dataset_id"])
    assert pd.api.types.is_integer_dtype(registered["alarm_flag"].dtype)
    assert pd.api.types.is_integer_dtype(registered["maintenance_count"].dtype)

    frame.loc[0, "alarm_flag"] = "2"
    response = _upload(client, frame.to_csv(index=False), spec)
    assert response.status_code == 422
    assert any(issue["code"] == "invalid_binary_value" for issue in response.json()["detail"]["issues"])


def test_generic_ingestion_rejects_duplicate_csv_headers_and_reports_invalid_type(client: TestClient) -> None:
    duplicate_header = "recorded_at,flow_rate,flow_rate,tank_level,operating_state\n" + (
        "2026-01-01T00:00:00Z,1,1,2,normal\n" * 30
    )
    response = _upload(client, duplicate_header)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "duplicate_headers"

    invalid_spec = _specification()
    invalid_spec["variables"][0]["validation"] = {"allowed_values": ["low", "high"]}
    response = _upload(client, _csv(), invalid_spec)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "invalid_specification"


def test_generic_ingestion_keeps_events_separate_and_factory_route_compatible(client: TestClient) -> None:
    event_csv = _csv().replace("operator_note", "event_type")
    response = _upload(client, event_csv)
    assert response.status_code == 422
    assert response.json()["detail"]["code"] == "event_records_not_supported"

    # The pre-existing mapped factory upload remains unchanged and still requires
    # the canonical factory mapping.
    factory_frame = pd.DataFrame(
        {
            "Setpoint A": [0.5] * 30,
            "Load": [0.6] * 30,
            "Coolant Setting": [20.0] * 30,
            "Coolant": [21.0] * 30,
            "Temp C": [70.0] * 30,
            "Vibe": [2.0] * 30,
            "Pressure kPa": [90.0] * 30,
            "Failure Flag": [0] * 30,
        }
    )
    factory_mapping = {
        "Setpoint A": "machine_load_setpoint",
        "Load": "machine_load",
        "Coolant Setting": "coolant_setpoint",
        "Coolant": "coolant_flow",
        "Temp C": "temperature",
        "Vibe": "vibration",
        "Pressure kPa": "pressure",
        "Failure Flag": "failure",
    }
    factory = client.post(
        "/api/data/upload",
        files={
            "file": ("factory.csv", factory_frame.to_csv(index=False)),
            "mapping_json": (None, json.dumps({"mapping": factory_mapping})),
        },
    )
    assert factory.status_code == 200
    assert factory.json()["columns"][-1] == "failure"
