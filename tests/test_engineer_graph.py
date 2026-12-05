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


def test_ordered_list_and_tuple_inputs_are_accepted_and_copied() -> None:
    variables = ["load_setpoint", "load", "failure"]
    edges = [EngineerDeclaredEdge("load_setpoint", "load"), EngineerDeclaredEdge("load", "failure")]
    assumptions = ["The declared ordering reflects reviewed process knowledge."]
    graph = _graph(variables=variables, edges=edges, assumptions=assumptions)  # type: ignore[arg-type]
    variables.append("extra")
    edges.append(EngineerDeclaredEdge("failure", "extra"))
    assumptions.append("Added after construction.")
    assert graph.variables == ("load_setpoint", "load", "failure")
    assert len(graph.edges) == 2
    assert graph.assumptions == ("The declared ordering reflects reviewed process knowledge.",)

    tuple_graph = _graph(
        variables=("load_setpoint", "load", "failure"),
        assumptions=("The declaration is explicit.",),
    )
    assert tuple_graph.variables == ("load_setpoint", "load", "failure")
    assert tuple_graph.assumptions == ("The declaration is explicit.",)


@pytest.mark.parametrize(
    "invalid",
    [
        "load",
        b"load",
        bytearray(b"load"),
        {"load_setpoint", "load", "failure"},
        frozenset({"load_setpoint", "load", "failure"}),
        {"load": "assumption"},
    ],
    ids=("string", "bytes", "bytearray", "set", "frozenset", "mapping"),
)
@pytest.mark.parametrize("field_name", ["variables", "assumptions"])
def test_unordered_or_scalar_inputs_are_rejected(invalid, field_name: str) -> None:
    with pytest.raises(TypeError, match=rf"{field_name} must be an ordered sequence"):
        _graph(**{field_name: invalid})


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
