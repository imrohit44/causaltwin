from __future__ import annotations

from dataclasses import FrozenInstanceError
from datetime import datetime, timezone
import json

import pytest

from causaltwin.engineer_graph import EngineerDeclaredDAG, EngineerDeclaredEdge
from causaltwin.discovery.models import DiscoveredEdge


FINGERPRINT = "a" * 64


def _graph(
    *,
    variables: tuple[str, ...] = ("load_setpoint", "load", "failure"),
    edges: tuple[EngineerDeclaredEdge, ...] | None = None,
    declared_at: datetime | None = None,
    assumptions: tuple[str, ...] = ("The declared ordering reflects reviewed process knowledge.",),
) -> EngineerDeclaredDAG:
    return EngineerDeclaredDAG(
        graph_id="factory_load_path",
        version="1",
        variables=variables,
        edges=edges if edges is not None else (
            EngineerDeclaredEdge("load_setpoint", "load"),
            EngineerDeclaredEdge("load", "failure"),
        ),
        dataset_fingerprint=FINGERPRINT,
        specification_identifier="factory_telemetry",
        specification_version="1",
        author="CausalTwin engineering review",
        source_reference="engineering-review:factory-load-path",
        declared_at=declared_at or datetime(2026, 12, 5, 12, tzinfo=timezone.utc),
        assumptions=assumptions,
    )


def test_engineer_declared_dag_is_immutable_and_keeps_directed_edges() -> None:
    graph = _graph()
    assert graph.origin == "ENGINEER_DECLARED"
    assert graph.variables == ("load_setpoint", "load", "failure")
    assert graph.edges[0].to_dict() == {"source": "load", "target": "failure"}
    with pytest.raises(FrozenInstanceError):
        graph.version = "2"  # type: ignore[misc]
    with pytest.raises(FrozenInstanceError):
        graph.edges[0].source = "failure"  # type: ignore[misc]


def test_serialization_and_fingerprint_are_stable_and_include_provenance() -> None:
    left = _graph()
    right = _graph(edges=tuple(reversed(left.edges)))
    serialized = json.dumps(left.to_dict(), sort_keys=True, separators=(",", ":"))
    assert json.loads(serialized)["origin"] == "ENGINEER_DECLARED"
    assert left.to_dict() == right.to_dict()
    assert left.fingerprint == right.fingerprint
    assert left.fingerprint == left.fingerprint
    assert _graph(assumptions=("A different explicit assumption.",)).fingerprint != left.fingerprint
    assert _graph(declared_at=datetime(2026, 12, 5, 7, tzinfo=timezone.utc)).fingerprint != left.fingerprint


def test_duplicate_variables_are_rejected() -> None:
    with pytest.raises(ValueError, match="duplicate"):
        _graph(variables=("load", "load"), edges=())


def test_duplicate_edges_are_rejected() -> None:
    edge = EngineerDeclaredEdge("load_setpoint", "load")
    with pytest.raises(ValueError, match="duplicate"):
        _graph(edges=(edge, edge))


def test_self_loops_and_invalid_edge_endpoints_are_rejected() -> None:
    with pytest.raises(ValueError, match="Self-loops"):
        _graph(edges=(EngineerDeclaredEdge("load", "load"),))
    with pytest.raises(ValueError, match="undeclared"):
        _graph(edges=(EngineerDeclaredEdge("load", "unlisted"),))


def test_cycles_and_endpoint_mark_edges_are_rejected() -> None:
    with pytest.raises(ValueError, match="acyclic"):
        _graph(edges=(
            EngineerDeclaredEdge("load_setpoint", "load"),
            EngineerDeclaredEdge("load", "load_setpoint"),
        ))
    discovered = DiscoveredEdge("load_setpoint", "load", "TAIL", "ARROW", "load_setpoint --> load")
    with pytest.raises(TypeError, match="PAG/CPDAG"):
        _graph(edges=(discovered,))  # type: ignore[arg-type]


def test_declaration_timestamp_must_be_timezone_aware_and_is_normalized_to_utc() -> None:
    with pytest.raises(ValueError, match="timezone"):
        _graph(declared_at=datetime(2026, 12, 5, 12))
    graph = _graph(declared_at=datetime.fromisoformat("2026-12-05T17:30:00+05:30"))
    assert graph.declared_at.tzinfo is timezone.utc
    assert graph.to_dict()["declared_at"] == "2026-12-05T12:00:00+00:00"
