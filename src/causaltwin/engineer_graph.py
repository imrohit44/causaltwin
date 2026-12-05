"""Explicitly engineer-declared DAGs, kept separate from discovered graphs.

Declarations record assumptions and provenance. They are not discovery reports
and do not themselves establish causal identification or prediction validity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import re
from typing import Any, Literal

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
EngineerGraphOrigin = Literal["ENGINEER_DECLARED"]


def _require_identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError(
            f"{label} must be a stable identifier using letters, digits, '_', '.', or '-'."
        )
    return value


def _require_text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a non-empty string without surrounding whitespace.")
    return value


def _require_dataset_id(value: object) -> str:
    """Match SessionRegistry's opaque handle convention."""
    if (
        not isinstance(value, str)
        or not value
        or value.strip() != value
        or any(ch.isspace() for ch in value)
    ):
        raise ValueError("dataset_id must be a non-empty string without whitespace.")
    return value


def _ordered_tuple(value: object, label: str) -> tuple[Any, ...]:
    """Copy an ordered sequence, rejecting scalar and unordered containers."""
    if (
        isinstance(value, (str, bytes, bytearray, Mapping))
        or not isinstance(value, Sequence)
    ):
        raise TypeError(f"{label} must be an ordered sequence (for example, a list or tuple).")
    return tuple(value)


@dataclass(frozen=True)
class EngineerDeclaredEdge:
    """One explicit directed edge; endpoint-mark graphs are not accepted here."""

    source: str
    target: str

    def __post_init__(self) -> None:
        _require_identifier(self.source, "edge source")
        _require_identifier(self.target, "edge target")

    def to_dict(self) -> dict[str, str]:
        return {"source": self.source, "target": self.target}


@dataclass(frozen=True)
class EngineerDeclaredDAG:
    """Immutable, provenance-bearing engineering assumption about a directed DAG."""

    graph_id: str
    version: str
    dataset_id: str
    variables: tuple[str, ...]
    edges: tuple[EngineerDeclaredEdge, ...]
    dataset_fingerprint: str
    specification_identifier: str
    specification_version: str
    author: str
    source_reference: str
    declared_at: datetime
    assumptions: tuple[str, ...]
    origin: EngineerGraphOrigin = field(default="ENGINEER_DECLARED", init=False)

    def __post_init__(self) -> None:
        _require_identifier(self.graph_id, "graph_id")
        _require_text(self.version, "version")
        _require_dataset_id(self.dataset_id)
        _require_identifier(self.specification_identifier, "specification_identifier")
        _require_text(self.specification_version, "specification_version")
        _require_text(self.author, "author")
        _require_text(self.source_reference, "source_reference")
        if (
            not isinstance(self.dataset_fingerprint, str)
            or re.fullmatch(r"[0-9a-f]{64}", self.dataset_fingerprint) is None
        ):
            raise ValueError("dataset_fingerprint must be a lowercase SHA-256 hex digest.")

        variables = _ordered_tuple(self.variables, "variables")
        if not variables:
            raise ValueError("variables must contain at least one variable identifier.")
        for variable in variables:
            _require_identifier(variable, "variable identifier")
        if len(set(variables)) != len(variables):
            raise ValueError("variables must not contain duplicate identifiers.")

        edges = tuple(self.edges)
        if any(not isinstance(edge, EngineerDeclaredEdge) for edge in edges):
            raise TypeError(
                "edges must contain EngineerDeclaredEdge values; PAG/CPDAG edges are unsupported."
            )
        edge_pairs = [(edge.source, edge.target) for edge in edges]
        if len(set(edge_pairs)) != len(edge_pairs):
            raise ValueError("edges must not contain duplicates.")
        variable_set = set(variables)
        for edge in edges:
            if edge.source == edge.target:
                raise ValueError(f"Self-loops are not allowed ({edge.source!r}).")
            if edge.source not in variable_set or edge.target not in variable_set:
                raise ValueError(
                    f"Edge {edge.source!r} -> {edge.target!r} references an undeclared variable."
                )
        self._validate_acyclic(variables, edges)

        assumptions = _ordered_tuple(self.assumptions, "assumptions")
        if not assumptions:
            raise ValueError("assumptions must explicitly list at least one assumption.")
        for assumption in assumptions:
            _require_text(assumption, "assumption")

        if not isinstance(self.declared_at, datetime):
            raise TypeError("declared_at must be a timezone-aware datetime.")
        if self.declared_at.utcoffset() is None:
            raise ValueError("declared_at must include timezone information.")

        object.__setattr__(self, "variables", variables)
        # Edge order has no graph meaning; normalize it so equivalent edge sets
        # serialize and fingerprint identically while preserving variable order.
        object.__setattr__(self, "edges", tuple(sorted(edges, key=lambda e: (e.source, e.target))))
        object.__setattr__(self, "assumptions", assumptions)
        object.__setattr__(self, "declared_at", self.declared_at.astimezone(timezone.utc))

    @staticmethod
    def _validate_acyclic(
        variables: tuple[str, ...], edges: tuple[EngineerDeclaredEdge, ...]
    ) -> None:
        indegree = {variable: 0 for variable in variables}
        children = {variable: [] for variable in variables}
        for edge in edges:
            children[edge.source].append(edge.target)
            indegree[edge.target] += 1
        ready = [variable for variable in variables if indegree[variable] == 0]
        visited = 0
        while ready:
            node = ready.pop()
            visited += 1
            for child in children[node]:
                indegree[child] -= 1
                if indegree[child] == 0:
                    ready.append(child)
        if visited != len(variables):
            raise ValueError("edges must form an acyclic directed graph.")

    def to_dict(self) -> dict[str, Any]:
        """Return deterministic JSON-compatible declaration data."""
        return {
            "graph_id": self.graph_id,
            "version": self.version,
            "origin": self.origin,
            "dataset_id": self.dataset_id,
            "variables": list(self.variables),
            "edges": [edge.to_dict() for edge in self.edges],
            "dataset_fingerprint": self.dataset_fingerprint,
            "specification_identifier": self.specification_identifier,
            "specification_version": self.specification_version,
            "author": self.author,
            "source_reference": self.source_reference,
            "declared_at": self.declared_at.isoformat(),
            "assumptions": list(self.assumptions),
        }

    @property
    def fingerprint(self) -> str:
        """SHA-256 fingerprint of the complete canonical declaration."""
        encoded = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()
