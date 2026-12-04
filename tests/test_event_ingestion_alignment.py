"""Separate event-stream validation and timestamp-alignment integration tests."""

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


def _spec(*, timezone: str = "UTC") -> dict:
    return {
        "identifier": "event_demo", "version": "1.2", "domain_identifier": "generic",
        "variables": [{"identifier": "reading", "display_name": "Reading", "roles": ["observed"], "data_type": "continuous", "required": True, "discovery_eligible": True}],
        "time": {"timestamp_column": "observed_at", "timezone": "UTC", "ordering_policy": "require_monotonic", "duplicate_timestamp_policy": "allow"},
        "events": {
            "event_timestamp_field": "time", "event_type_field": "kind", "timezone": timezone,
            "ordering_policy": "preserve", "entity_field": "asset", "event_id_field": "event_id", "attributes_field": "attributes",
            "schema": [
                {"identifier": "time", "data_type": "timestamp"},
                {"identifier": "kind", "data_type": "categorical"},
                {"identifier": "asset", "data_type": "string", "required": False},
                {"identifier": "event_id", "data_type": "string", "required": False},
                {"identifier": "attributes", "data_type": "json", "required": False},
            ],
        }, "metadata": {}, "domain_config": {},
    }


def _measurements() -> str:
    times = pd.date_range("2025-01-01T00:00:00Z", periods=40, freq="s")
    return pd.DataFrame({"reading": np.arange(40, dtype=float), "observed_at": times.astype(str)}).to_csv(index=False)


def _ingest(client: TestClient, spec: dict | None = None) -> dict:
    specification = spec or _spec()
    response = client.post("/api/datasets/ingest", files={"file": ("measurements.csv", _measurements(), "text/csv")}, data={"specification_json": json.dumps(specification)})
    assert response.status_code == 200, response.text
    assert response.json()["capability_assessment"]["operations"]["event_ingestion"]["status"] == "SUPPORTED"
    return response.json()


def _event_upload(client: TestClient, dataset: dict, spec: dict, text: str):
    return client.post(f"/api/datasets/{dataset['dataset_id']}/events/ingest", files={"file": ("events.csv", text.encode(), "text/csv")}, data={"event_schema_json": json.dumps(spec["events"])})


def test_event_ingestion_preserves_duplicates_order_raw_fields_and_provenance(client: TestClient) -> None:
    spec = _spec()
    dataset = _ingest(client, spec)
    events_csv = "time,kind,asset,event_id,attributes,extra\n2025-01-01T00:00:05Z,alarm,A,1,\"{\"\"severity\"\":2}\",raw\n2025-01-01T00:00:05Z,alarm,A,1,\"{\"\"severity\"\":2}\",raw\n"
    response = _event_upload(client, dataset, spec, events_csv)
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["record_count"] == 2
    assert result["duplicate_policy"] == "preserve_all_records"
    assert result["dataset_fingerprint"] == dataset["dataset_fingerprint"]
    assert result["specification_version"] == "1.2"
    assert [item["source_row"] for item in result["preview"]] == [2, 3]
    assert result["preview"][0]["record"]["extra"] == "raw"
    assert result["measurement_data_modified"] is False
    assert "observed_at" not in result["columns"]


@pytest.mark.parametrize(("events_csv", "code"), [
    ("time,kind,asset,event_id,attributes\nnot-a-time,alarm,,,\n", "invalid_timestamp"),
    ("time,kind,asset,event_id,attributes\n,alarm,A,1,\n", "invalid_timestamp"),
    ("time,kind,asset,event_id,attributes\n2025-01-01T00:00:01Z,,A,1,\n", "missing_event_type"),
    ("time,kind,asset,event_id,attributes\n2025-01-01T00:00:01Z,alarm,A\n", "malformed_record"),
])
def test_event_ingestion_rejects_invalid_timestamp_and_missing_type(client: TestClient, events_csv: str, code: str) -> None:
    spec = _spec(); dataset = _ingest(client, spec)
    response = _event_upload(client, dataset, spec, events_csv)
    assert response.status_code == 422
    assert code in str(response.json())


def test_alignment_counts_types_and_reports_outside_range_without_creating_variables(client: TestClient) -> None:
    spec = _spec(); dataset = _ingest(client, spec)
    text = "time,kind,asset,event_id,attributes\n2024-12-31T23:59:59Z,early,A,0,\n2025-01-01T00:00:02Z,alarm,A,1,\n2025-01-01T00:00:04Z,alarm,A,2,\n2025-01-01T00:00:40Z,late,A,3,\n"
    uploaded = _event_upload(client, dataset, spec, text)
    assert uploaded.status_code == 200, uploaded.text
    result = client.post(f"/api/datasets/{dataset['dataset_id']}/events/align", json={"event_stream_id": uploaded.json()["event_stream_id"], "window_seconds": 10.0})
    assert result.status_code == 200, result.text
    body = result.json()
    assert body["input_event_count"] == 4
    assert body["aligned_event_count"] == 2
    assert body["outside_measurement_range_count"] == 2
    assert body["windows"][0]["event_counts_by_type"] == {"alarm": 2}
    assert body["causal_features_created"] is False


def test_event_schema_mismatch_rejected_and_measurement_table_unchanged(client: TestClient) -> None:
    spec = _spec(); dataset = _ingest(client, spec)
    other = _spec(); other["events"]["timezone"] = "America/New_York"
    response = _event_upload(client, dataset, other, "time,kind\n2025-01-01T00:00:01Z,alarm\n")
    assert response.status_code == 409
    frame = app.state.session_registry.get_dataset(dataset["dataset_id"])
    assert list(frame.columns) == ["reading", "observed_at"]


def test_event_timezone_and_sort_policy_are_explicit() -> None:
    from causaltwin.event_data import ingest_event_csv
    from causaltwin.generic_ingestion import dataset_specification_from_json
    raw = _spec(timezone="America/New_York")
    raw["events"]["ordering_policy"] = "sort"
    parsed = dataset_specification_from_json(json.dumps(raw))
    stream = ingest_event_csv(b"time,kind,asset,event_id,attributes\n2025-01-01T00:00:02,late,,,\n2025-01-01T00:00:01,early,,,\n", parsed.events)
    assert [row["event_type"] for row in stream.records] == ["early", "late"]
    assert all(row["event_timestamp"].endswith("+00:00") for row in stream.records)


def test_event_records_do_not_change_discovery_variables(client: TestClient) -> None:
    spec = _spec(); dataset = _ingest(client, spec)
    response = _event_upload(client, dataset, spec, "time,kind,asset,event_id,attributes\n2025-01-01T00:00:02Z,alarm,A,1,\n")
    assert response.status_code == 200
    registered_spec = app.state.session_registry.get_dataset_specification(dataset["dataset_id"])
    assert [variable.identifier for variable in registered_spec.variables] == ["reading"]
    assert registered_spec.events.event_type_field == "kind"


def test_event_record_count_limit_is_enforced(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    import causaltwin.event_data as event_data
    monkeypatch.setattr(event_data, "MAX_EVENT_RECORDS", 1)
    spec = _spec(); dataset = _ingest(client, spec)
    response = _event_upload(client, dataset, spec, "time,kind,asset,event_id,attributes\n2025-01-01T00:00:01Z,a,,,\n2025-01-01T00:00:02Z,b,,,\n")
    assert response.status_code == 413
    assert response.json()["detail"]["code"] == "too_many_event_records"
