"""Durability and integrity tests for the local graph snapshot database."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
import sqlite3

import pandas as pd
import pytest
from fastapi.testclient import TestClient

from api.server import app
from causaltwin.mcp.session import SessionRegistry
from causaltwin.snapshot_store import (
    DuplicateSnapshotIdError,
    SQLiteGraphSnapshotStore,
    SnapshotStoreError,
    default_snapshot_database_path,
)
from causaltwin.scm.builder import compute_dataset_fingerprint
from causaltwin.specification import DatasetSpecification, VariableSpecification


def _snapshot(dataset_id: str = "ds-persist", *, start: int = 0, end: int = 20, status: str = "SUCCESS") -> dict:
    edges = [{"source": "a", "target": "b", "source_endpoint": "CIRCLE", "target_endpoint": "ARROW", "notation": "a o-> b"}] if status == "SUCCESS" else []
    graph = {"status": "SUCCESS", "variables": ["a", "b"], "edges": edges}
    return {
        "status": status, "series_id": "series", "dataset_id": dataset_id,
        "dataset_fingerprint": compute_dataset_fingerprint(pd.DataFrame({"a": range(30), "b": range(30)})), "specification_identifier": "test_spec",
        "specification_version": "3", "window_start_row": start, "window_end_row": end,
        "window": {"start_row": start, "end_row": end}, "method": "fci_kci",
        "selected_variables": ["a", "b"], "variable_metadata": [],
        "discovery_configuration": {"algorithm": "fci", "ci_test": "kci", "background_constraints_enabled": False},
        "assumptions": ["observational"], "warnings": [], "limitations": [],
        "failure_reasons": [] if status == "SUCCESS" else ["Window was too short."],
        "investigation_id": "report-original", "report_reference": "report-original",
        "graph": graph if status == "SUCCESS" else None,
        "discovery_report": {"graph": graph} if status == "SUCCESS" else None,
        "created_at": "2026-01-01T00:00:00+00:00",
    }


def _registered_registry(store: SQLiteGraphSnapshotStore | None = None) -> SessionRegistry:
    registry = SessionRegistry(graph_snapshot_store=store)
    specification = DatasetSpecification("test_spec", "3", "generic", (
        VariableSpecification("a", "A", ("observed",), "continuous", discovery_eligible=True),
        VariableSpecification("b", "B", ("observed",), "continuous", discovery_eligible=True),
    ))
    registry.register_dataset(pd.DataFrame({"a": range(30), "b": range(30)}), dataset_id="ds-persist", specification=specification)
    return registry


def test_success_and_failed_records_survive_new_store_and_registry(tmp_path) -> None:
    path = tmp_path / "graph-snapshots.sqlite3"
    registry = _registered_registry(SQLiteGraphSnapshotStore(path))
    success_id = registry.register_graph_snapshot("ds-persist", _snapshot(start=20, end=30))
    failure_id = registry.register_graph_snapshot("ds-persist", _snapshot(start=0, end=10, status="FAILED"))
    # The new process has no dataset and no original report in its SessionRegistry.
    restarted = SessionRegistry(graph_snapshot_store=SQLiteGraphSnapshotStore(path))
    listed = restarted.list_graph_snapshots("ds-persist")
    assert [item["snapshot_id"] for item in listed] == [failure_id, success_id]
    assert listed[0]["status"] == "FAILED"
    assert listed[1]["graph"]["edges"][0]["source_endpoint"] == "CIRCLE"
    assert listed[1]["investigation_id"] == "report-original"
    assert listed[1]["dataset_fingerprint"] == compute_dataset_fingerprint(pd.DataFrame({"a": range(30), "b": range(30)}))
    assert listed[1]["specification_version"] == "3"
    assert restarted.get_graph_snapshot("ds-persist", success_id) == listed[1]


def test_persisted_api_retrieval_and_comparison_do_not_require_memory_report_or_dataset(tmp_path) -> None:
    path = tmp_path / "snapshots.sqlite3"
    registry = _registered_registry(SQLiteGraphSnapshotStore(path))
    first = registry.register_graph_snapshot("ds-persist", _snapshot(start=0, end=20))
    second_data = _snapshot(start=20, end=30)
    second_data["graph"]["edges"][0]["source_endpoint"] = "TAIL"
    second_data["graph"]["edges"][0]["notation"] = "a --> b"
    second_data["discovery_report"] = {"graph": second_data["graph"]}
    second = registry.register_graph_snapshot("ds-persist", second_data)
    app.state.session_registry = SessionRegistry(graph_snapshot_store=SQLiteGraphSnapshotStore(path))
    client = TestClient(app)
    assert client.get(f"/api/datasets/ds-persist/graph-snapshots/{first}").json()["snapshot_id"] == first
    assert client.get("/api/datasets/ds-persist/graph-snapshots").json()["snapshot_count"] == 2
    empty_series = client.get("/api/datasets/ds-persist/graph-snapshots?series_id=not-present")
    assert empty_series.status_code == 200 and empty_series.json()["snapshot_count"] == 0
    compared = client.post("/api/datasets/ds-persist/graph-snapshots/compare", json={"earlier_snapshot_id": first, "later_snapshot_id": second})
    assert compared.status_code == 200
    assert compared.json()["edge_change_counts"]["orientation_changed"] == 1
    app.state.session_registry = SessionRegistry()


def test_database_initializes_on_application_startup_at_configured_path(tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "startup" / "nested" / "snapshots.db"
    monkeypatch.setenv("CAUSALTWIN_GRAPH_SNAPSHOT_DB", str(path))
    app.state.session_registry = SessionRegistry()
    with TestClient(app):
        assert path.exists()
        assert app.state.graph_snapshot_store.path == path.resolve()
    app.state.session_registry = SessionRegistry()


def test_in_memory_snapshots_are_migrated_when_store_is_attached(tmp_path) -> None:
    registry = _registered_registry()
    snapshot_id = registry.register_graph_snapshot("ds-persist", _snapshot())
    store = SQLiteGraphSnapshotStore(tmp_path / "migration.sqlite3")
    registry.set_graph_snapshot_store(store)
    restarted = SessionRegistry(graph_snapshot_store=SQLiteGraphSnapshotStore(store.path))
    assert restarted.get_graph_snapshot("ds-persist", snapshot_id)["status"] == "SUCCESS"


def test_duplicate_ids_and_sql_mutations_are_rejected(tmp_path) -> None:
    store = SQLiteGraphSnapshotStore(tmp_path / "immutable.sqlite3")
    store.insert("snapshot-fixed", _snapshot())
    with pytest.raises(DuplicateSnapshotIdError):
        store.insert("snapshot-fixed", _snapshot())
    with sqlite3.connect(store.path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("UPDATE graph_snapshots SET payload_json = '{}' WHERE snapshot_id = 'snapshot-fixed'")
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("DELETE FROM graph_snapshots WHERE snapshot_id = 'snapshot-fixed'")


def test_concurrent_writes_are_transactional_and_all_records_remain_readable(tmp_path) -> None:
    store = SQLiteGraphSnapshotStore(tmp_path / "concurrent.sqlite3")
    def write(index: int) -> str:
        snapshot_id = f"snap-{index:03d}"
        store.insert(snapshot_id, _snapshot(start=index * 20, end=(index + 1) * 20))
        return snapshot_id
    with ThreadPoolExecutor(max_workers=8) as pool:
        ids = list(pool.map(write, range(40)))
    rows = store.list("ds-persist")
    assert len(rows) == 40
    assert {row["snapshot_id"] for row in rows} == set(ids)
    assert [row["window_start_row"] for row in rows] == sorted(row["window_start_row"] for row in rows)


def test_corrupt_json_and_provenance_are_reported_not_dropped(tmp_path) -> None:
    store = SQLiteGraphSnapshotStore(tmp_path / "corrupt.sqlite3")
    store.insert("snap-bad", _snapshot())
    with sqlite3.connect(store.path) as connection:
        connection.execute("DROP TRIGGER graph_snapshots_no_update")
        connection.execute("UPDATE graph_snapshots SET payload_json = ? WHERE snapshot_id = ?", ("{broken", "snap-bad"))
    with pytest.raises(SnapshotStoreError, match="invalid JSON"):
        store.get("ds-persist", "snap-bad")
    with pytest.raises(SnapshotStoreError, match="invalid JSON"):
        store.list("ds-persist")

    provenance_store = SQLiteGraphSnapshotStore(tmp_path / "bad-provenance.sqlite3")
    provenance_store.insert("snap-provenance", _snapshot())
    with sqlite3.connect(provenance_store.path) as connection:
        connection.execute("DROP TRIGGER graph_snapshots_no_update")
        payload = json.loads(connection.execute("SELECT payload_json FROM graph_snapshots WHERE snapshot_id = 'snap-provenance'").fetchone()[0])
        payload["specification_version"] = "tampered"
        connection.execute("UPDATE graph_snapshots SET payload_json = ? WHERE snapshot_id = ?", (json.dumps(payload), "snap-provenance"))
    with pytest.raises(SnapshotStoreError, match="integrity check"):
        provenance_store.get("ds-persist", "snap-provenance")


def test_registration_rejects_incompatible_dataset_provenance(tmp_path) -> None:
    registry = _registered_registry(SQLiteGraphSnapshotStore(tmp_path / "provenance.sqlite3"))
    wrong = _snapshot()
    wrong["dataset_fingerprint"] = "different"
    with pytest.raises(ValueError, match="fingerprint"):
        registry.register_graph_snapshot("ds-persist", wrong)


def test_database_path_is_configurable_and_not_a_temporary_default(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    configured = tmp_path / "configured.sqlite3"
    monkeypatch.setenv("CAUSALTWIN_GRAPH_SNAPSHOT_DB", str(configured))
    assert default_snapshot_database_path() == configured.resolve()
    monkeypatch.delenv("CAUSALTWIN_GRAPH_SNAPSHOT_DB")
    assert "temp" not in str(default_snapshot_database_path()).lower()


def test_non_strict_json_constants_are_rejected(tmp_path) -> None:
    store = SQLiteGraphSnapshotStore(tmp_path / "strict.sqlite3")
    invalid = _snapshot(); invalid["assumptions"] = [float("nan")]
    with pytest.raises(ValueError, match="strict JSON"):
        store.insert("snap-nan", invalid)
