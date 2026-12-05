"""Persistence and integrity checks for engineer-declared graph values."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
import sqlite3

import pytest

from causaltwin.engineer_graph import EngineerDeclaredDAG, EngineerDeclaredEdge
from causaltwin.engineer_graph_store import (
    DuplicateEngineerGraphError,
    EngineerGraphStore,
    EngineerGraphStoreError,
    default_engineer_graph_database_path,
)


def _graph(graph_id: str = "declared_path", *, version: str = "1", dataset_id: str = "ds_store_test") -> EngineerDeclaredDAG:
    return EngineerDeclaredDAG(
        graph_id=graph_id,
        version=version,
        dataset_id=dataset_id,
        variables=("setpoint", "load", "failure"),
        edges=(EngineerDeclaredEdge("setpoint", "load"), EngineerDeclaredEdge("load", "failure")),
        dataset_fingerprint="a" * 64,
        specification_identifier="factory_spec",
        specification_version="3",
        author="Engineering review",
        source_reference="review:load-path",
        declared_at=datetime(2026, 12, 5, 17, 30, tzinfo=timezone(timedelta(hours=5, minutes=30))),
        assumptions=("The process ordering was declared by an engineer.", "This is not a discovered graph."),
    )


def test_registration_retrieval_and_deterministic_round_trip(tmp_path) -> None:
    store = EngineerGraphStore(tmp_path / "engineer-graphs.sqlite3")
    graph = _graph()
    assert store.register(graph) == graph.graph_id
    loaded = store.get(graph.graph_id)
    assert loaded == graph
    assert loaded.to_dict() == graph.to_dict()
    assert loaded.fingerprint == graph.fingerprint
    assert store.get(graph.graph_id).to_dict() == store.get(graph.graph_id).to_dict()


def test_declarations_survive_close_and_reopen(tmp_path) -> None:
    path = tmp_path / "engineer-graphs.sqlite3"
    store = EngineerGraphStore(path)
    graph = _graph()
    store.register(graph)
    store.close()
    reopened = EngineerGraphStore(path)
    assert reopened.get(graph.graph_id) == graph


def test_multiple_graphs_for_dataset_are_listed_deterministically(tmp_path) -> None:
    store = EngineerGraphStore(tmp_path / "graphs.sqlite3")
    first = _graph("declared_b")
    second = _graph("declared_a", version="2")
    store.register(first)
    store.register(second)
    store.register(_graph("other_dataset_graph", dataset_id="ds_other"))
    assert [graph.graph_id for graph in store.list_for_dataset("ds_store_test")] == ["declared_a", "declared_b"]
    assert store.list_for_dataset("ds_missing") == ()


def test_unknown_graph_returns_none(tmp_path) -> None:
    assert EngineerGraphStore(tmp_path / "graphs.sqlite3").get("missing") is None


def test_graph_id_is_immutable_across_versions_and_sql_mutations_are_blocked(tmp_path) -> None:
    store = EngineerGraphStore(tmp_path / "immutable.sqlite3")
    graph = _graph()
    store.register(graph)
    with pytest.raises(DuplicateEngineerGraphError, match="never overwritten"):
        store.register(_graph(version="2"))
    assert store.get(graph.graph_id) == graph
    with sqlite3.connect(store.path) as connection:
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("UPDATE engineer_declared_graphs SET version = '2' WHERE graph_id = ?", (graph.graph_id,))
        with pytest.raises(sqlite3.IntegrityError, match="immutable"):
            connection.execute("DELETE FROM engineer_declared_graphs WHERE graph_id = ?", (graph.graph_id,))


@pytest.mark.parametrize("corruption", ["json", "fingerprint", "payload"])
def test_corrupted_or_inconsistent_declarations_are_rejected(tmp_path, corruption: str) -> None:
    store = EngineerGraphStore(tmp_path / f"{corruption}.sqlite3")
    graph = _graph()
    store.register(graph)
    with sqlite3.connect(store.path) as connection:
        connection.execute("DROP TRIGGER engineer_graphs_no_update")
        if corruption == "json":
            connection.execute("UPDATE engineer_declared_graphs SET declaration_json = '{broken' WHERE graph_id = ?", (graph.graph_id,))
        elif corruption == "fingerprint":
            connection.execute("UPDATE engineer_declared_graphs SET graph_fingerprint = ? WHERE graph_id = ?", ("b" * 64, graph.graph_id))
        else:
            payload = json.loads(connection.execute("SELECT declaration_json FROM engineer_declared_graphs WHERE graph_id = ?", (graph.graph_id,)).fetchone()[0])
            payload["dataset_id"] = "ds_tampered"
            connection.execute("UPDATE engineer_declared_graphs SET declaration_json = ? WHERE graph_id = ?", (json.dumps(payload), graph.graph_id))
    with pytest.raises(EngineerGraphStoreError, match="corrupt or inconsistent"):
        store.get(graph.graph_id)
    with pytest.raises(EngineerGraphStoreError):
        store.list_for_dataset(graph.dataset_id)


def test_failed_insert_is_atomic(tmp_path) -> None:
    store = EngineerGraphStore(tmp_path / "atomic.sqlite3")
    with sqlite3.connect(store.path) as connection:
        connection.execute("""CREATE TRIGGER reject_engineer_graph BEFORE INSERT ON engineer_declared_graphs
            BEGIN SELECT RAISE(ABORT, 'test insert failure'); END""")
    with pytest.raises(EngineerGraphStoreError):
        store.register(_graph())
    assert store.list_for_dataset("ds_store_test") == ()


def test_default_path_is_configurable_and_not_temporary(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    path = tmp_path / "configured.sqlite3"
    monkeypatch.setenv("CAUSALTWIN_ENGINEER_GRAPH_DB", str(path))
    assert default_engineer_graph_database_path() == path.resolve()
    monkeypatch.delenv("CAUSALTWIN_ENGINEER_GRAPH_DB")
    assert "temp" not in str(default_engineer_graph_database_path()).lower()


def test_nonnumeric_schema_version_is_reported_as_store_error(tmp_path) -> None:
    path = tmp_path / "bad-schema-version.sqlite3"
    EngineerGraphStore(path)
    with sqlite3.connect(path) as connection:
        connection.execute(
            "UPDATE engineer_graph_store_meta SET schema_version = ? WHERE singleton = 1",
            ("not-a-version",),
        )

    with pytest.raises(EngineerGraphStoreError, match="schema version is invalid") as captured:
        EngineerGraphStore(path)
    assert isinstance(captured.value.__cause__, ValueError)

