from __future__ import annotations

from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone
import sqlite3
import json

import pytest

from causaltwin.investigation import (
    EngineerDeclaredGraphReference,
    Investigation,
    InvestigationEvent,
    ObservationalGraphReference,
    VariableMapping,
    investigation_from_dict,
)
from causaltwin.investigation_store import (
    DuplicateInvestigationError,
    DuplicateInvestigationEventError,
    InvestigationRevisionError,
    InvestigationStore,
    InvestigationStoreError,
)

NOW = datetime(2026, 12, 5, 10, 30, tzinfo=timezone.utc)
DATASET_FP = "a" * 64
GRAPH_FP = "b" * 64


def _investigation(*, revision: int = 1, selected_graph=None, status="DRAFT", updated_at=None) -> Investigation:
    mappings = [
        VariableMapping("machine_temp", "temperature", "SUGGESTED", {"source": "user"}),
        VariableMapping("failure_flag", "failure", "CONFIRMED", {"source": "user"}, "engineer", NOW),
    ]
    return Investigation(
        investigation_id="inv_test_001",
        revision=revision,
        problem_statement="The machine has started failing more often.",
        dataset_id="ds_test_001",
        dataset_fingerprint=DATASET_FP,
        specification_id="factory_spec",
        specification_version="2",
        confirmed_outcome_variable="failure",
        confirmed_objective="Reduce failure risk while maintaining production.",
        variable_mappings=mappings,
        selected_graph=selected_graph,
        status=status,
        created_at=NOW,
        updated_at=updated_at or NOW,
        provenance={"created_by": "engineer", "details": {"source": "demo"}},
        assumptions=["The uploaded dataset represents the period under review."],
    )


def _event(*, event_id="event_analysis_1", revision=1, event_type="ANALYSIS_RUN_ATTACHED", timestamp=NOW):
    return InvestigationEvent(
        event_id=event_id,
        investigation_id="inv_test_001",
        revision=revision,
        event_type=event_type,
        timestamp=timestamp,
        actor="engineer",
        source="api",
        payload={"analysis_id": "analysis_1", "nested": {"method": "fci_kci"}},
        provenance={"request_id": "req_1"},
    )


def test_investigation_model_is_immutable_and_serializes_deterministically():
    mapping_source = [VariableMapping("temp", "temperature", "SUGGESTED")]
    assumptions = ["Assumption one."]
    provenance = {"nested": {"origin": "user"}}
    item = replace(_investigation(), variable_mappings=mapping_source, assumptions=assumptions, provenance=provenance)
    mapping_source.clear()
    assumptions.append("Later mutation.")
    provenance["nested"]["origin"] = "changed"

    assert len(item.variable_mappings) == 1
    assert item.assumptions == ("Assumption one.",)
    assert item.provenance["nested"]["origin"] == "user"
    with pytest.raises(FrozenInstanceError):
        item.status = "CLOSED"
    with pytest.raises(TypeError):
        item.provenance["nested"]["origin"] = "changed"
    assert item.to_dict() == investigation_from_dict(item.to_dict()).to_dict()
    assert item.fingerprint == investigation_from_dict(item.to_dict()).fingerprint


def test_graph_reference_types_remain_discriminated_and_lineage_bound():
    observational = ObservationalGraphReference(
        "ds_test_001", DATASET_FP, "factory_spec", "2", "rep_1", "snap_1"
    )
    declared = EngineerDeclaredGraphReference(
        "ds_test_001", DATASET_FP, "factory_spec", "2", "graph_1", "1", GRAPH_FP
    )
    assert observational.to_dict()["kind"] == "OBSERVATIONAL_DISCOVERY"
    assert "report_id" in observational.to_dict() and "graph_id" not in observational.to_dict()
    assert declared.to_dict()["kind"] == "ENGINEER_DECLARED"
    assert "graph_id" in declared.to_dict() and "report_id" not in declared.to_dict()
    assert isinstance(_investigation(selected_graph=observational).selected_graph, ObservationalGraphReference)
    assert isinstance(_investigation(selected_graph=declared).selected_graph, EngineerDeclaredGraphReference)
    with pytest.raises(ValueError, match="lineage"):
        replace(_investigation(), selected_graph=EngineerDeclaredGraphReference(
            "ds_other", DATASET_FP, "factory_spec", "2", "graph_1", "1", GRAPH_FP
        ))


def test_investigation_validates_revision_timestamps_and_confirmed_mappings():
    with pytest.raises(ValueError, match="positive integer"):
        replace(_investigation(), revision=0)
    with pytest.raises(ValueError, match="updated_at"):
        replace(_investigation(), updated_at=NOW - timedelta(seconds=1))
    with pytest.raises(ValueError, match="confirmed_by"):
        VariableMapping("temp", "temperature", "CONFIRMED")
    with pytest.raises(ValueError, match="confirmed_at"):
        VariableMapping("temp", "temperature", "CONFIRMED", confirmed_by="engineer")
    with pytest.raises(ValueError, match="timezone"):
        VariableMapping("temp", "temperature", "CONFIRMED", confirmed_by="engineer", confirmed_at=datetime(2026, 1, 1))


def test_create_retrieve_and_close_reopen_round_trip(tmp_path):
    path = tmp_path / "investigations.sqlite3"
    store = InvestigationStore(path)
    initial = _investigation()
    assert store.create(initial, actor="reviewer", source="test") == initial.investigation_id
    assert store.get(initial.investigation_id).to_dict() == initial.to_dict()
    assert store.get_history(initial.investigation_id)[0].event_type == "INVESTIGATION_CREATED"
    store.close()

    reopened = InvestigationStore(path)
    assert reopened.get(initial.investigation_id).fingerprint == initial.fingerprint
    assert reopened.get_revision(initial.investigation_id, 1).to_dict() == initial.to_dict()


def test_revision_update_is_sequential_atomic_and_history_is_deterministic(tmp_path):
    store = InvestigationStore(tmp_path / "revision.sqlite3")
    store.create(_investigation())
    revised = replace(_investigation(), revision=2, status="ACTIVE", updated_at=NOW + timedelta(minutes=1))
    update_event = _event(event_id="event_outcome_2", revision=2, event_type="OUTCOME_CHANGED", timestamp=NOW + timedelta(minutes=1))
    assert store.update(revised, update_event) == 2
    first_event = _event(event_id="event_analysis_b", revision=2, timestamp=NOW + timedelta(minutes=3))
    second_event = _event(event_id="event_analysis_a", revision=2, timestamp=NOW + timedelta(minutes=2))
    store.append_event(first_event)
    store.append_event(second_event)
    assert store.get("inv_test_001").revision == 2
    assert store.get_revision("inv_test_001", 1).revision == 1
    history = store.get_history("inv_test_001")
    assert [event.revision for event in history] == [1, 2, 2, 2]
    assert history[0].event_type == "INVESTIGATION_CREATED"
    assert [event.event_id for event in history[1:]] == [
        "event_outcome_2", "event_analysis_a", "event_analysis_b"
    ]
    assert history == store.get_history("inv_test_001")


def test_duplicate_investigation_event_and_invalid_revisions_are_rejected(tmp_path):
    store = InvestigationStore(tmp_path / "revision-errors.sqlite3")
    store.create(_investigation())
    with pytest.raises(DuplicateInvestigationError):
        store.create(_investigation())
    event = _event()
    store.append_event(event)
    with pytest.raises(DuplicateInvestigationEventError):
        store.append_event(event)
    with pytest.raises(InvestigationRevisionError):
        store.append_event(_event(event_id="event_future", revision=2))
    with pytest.raises(InvestigationRevisionError):
        store.update(replace(_investigation(), revision=3, updated_at=NOW + timedelta(minutes=3)),
                     _event(event_id="event_skip", revision=3, event_type="OUTCOME_CHANGED"))
    assert store.get("inv_test_001").revision == 1


def test_configured_database_path_and_schema_is_separate(tmp_path, monkeypatch):
    configured = tmp_path / "configured.sqlite3"
    monkeypatch.setenv("CAUSALTWIN_INVESTIGATION_DB", str(configured))
    store = InvestigationStore()
    assert store.path == configured.resolve()
    with sqlite3.connect(configured) as connection:
        tables = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert {"investigations", "investigation_revisions", "investigation_events"} <= tables
    assert "engineer_declared_graphs" not in tables
    assert "graph_snapshots" not in tables


def test_corrupted_revision_payload_and_schema_version_fail_safely(tmp_path):
    path = tmp_path / "corrupt.sqlite3"
    store = InvestigationStore(path)
    store.create(_investigation())
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TRIGGER investigation_revisions_no_update")
        connection.execute(
            "UPDATE investigation_revisions SET payload_json = ? WHERE investigation_id = ? AND revision = 1",
            ("{broken", "inv_test_001"),
        )
    with pytest.raises(InvestigationStoreError, match="corrupt or inconsistent"):
        store.get("inv_test_001")

    valid_json_path = tmp_path / "valid-json-corrupt-content.sqlite3"
    valid_json_store = InvestigationStore(valid_json_path)
    valid_json_store.create(_investigation())
    with sqlite3.connect(valid_json_path) as connection:
        connection.execute("DROP TRIGGER investigation_revisions_no_update")
        stored = connection.execute(
            "SELECT payload_json FROM investigation_revisions WHERE investigation_id = ? AND revision = 1",
            ("inv_test_001",),
        ).fetchone()[0]
        tampered = json.loads(stored)
        tampered["assumptions"] = ["valid JSON, altered content"]
        connection.execute(
            "UPDATE investigation_revisions SET payload_json = ? WHERE investigation_id = ? AND revision = 1",
            (json.dumps(tampered, separators=(",", ":")), "inv_test_001"),
        )
    with pytest.raises(InvestigationStoreError, match="corrupt or inconsistent"):
        valid_json_store.get("inv_test_001")

    version_path = tmp_path / "bad-version.sqlite3"
    InvestigationStore(version_path)
    with sqlite3.connect(version_path) as connection:
        connection.execute("UPDATE investigation_store_meta SET schema_version = 'invalid' WHERE singleton = 1")
    with pytest.raises(InvestigationStoreError, match="schema version is invalid"):
        InvestigationStore(version_path)


def test_failed_create_and_update_roll_back_all_rows(tmp_path):
    path = tmp_path / "atomic.sqlite3"
    store = InvestigationStore(path)
    with sqlite3.connect(path) as connection:
        connection.execute("""CREATE TRIGGER fail_event_insert BEFORE INSERT ON investigation_events
            BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
    with pytest.raises(InvestigationStoreError):
        store.create(_investigation())
    assert store.get("inv_test_001") is None
    with sqlite3.connect(path) as connection:
        connection.execute("DROP TRIGGER fail_event_insert")
    store.create(_investigation())
    with sqlite3.connect(path) as connection:
        connection.execute("""CREATE TRIGGER fail_event_insert BEFORE INSERT ON investigation_events
            WHEN NEW.revision = 2 BEGIN SELECT RAISE(ABORT, 'injected failure'); END""")
    revised = replace(_investigation(), revision=2, status="ACTIVE", updated_at=NOW + timedelta(minutes=1))
    with pytest.raises(InvestigationStoreError):
        store.update(revised, _event(event_id="event_fail", revision=2, event_type="OUTCOME_CHANGED"))
    assert store.get("inv_test_001").revision == 1
    assert len(store.get_history("inv_test_001")) == 1


def test_duplicate_event_payload_and_unknown_retrieval_behavior(tmp_path):
    store = InvestigationStore(tmp_path / "unknown.sqlite3")
    store.create(_investigation())
    assert store.get("inv_missing") is None
    assert store.get_revision("inv_test_001", 99) is None
    with pytest.raises(KeyError):
        store.get_history("inv_missing")
    with pytest.raises(ValueError, match="positive integer"):
        store.get_revision("inv_test_001", 0)

