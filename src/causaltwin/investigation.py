"""Immutable domain records for a persisted operational investigation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
import re
from types import MappingProxyType
from typing import Any, Literal, TypeAlias

InvestigationStatus = Literal["DRAFT", "ACTIVE", "COMPLETE", "CLOSED"]
MappingStatus = Literal["SUGGESTED", "CONFIRMED", "REJECTED"]
InvestigationEventType = Literal[
    "INVESTIGATION_CREATED",
    "PROBLEM_INTERPRETATION_SUGGESTED",
    "OUTCOME_SUGGESTED",
    "OUTCOME_CONFIRMED",
    "OUTCOME_CHANGED",
    "OBJECTIVE_SUGGESTED",
    "OBJECTIVE_CONFIRMED",
    "OBJECTIVE_CHANGED",
    "VARIABLE_MAPPING_SUGGESTED",
    "VARIABLE_MAPPING_CONFIRMED",
    "GRAPH_SELECTED",
    "GRAPH_REPLACED",
    "GRAPH_ASSUMPTIONS_CONFIRMED",
    "ANALYSIS_RUN_ATTACHED",
    "CONDITIONAL_PREDICTION_RUN_RECORDED",
    "OBSERVATIONAL_SIMULATION_RUN_RECORDED",
    "RECOMMENDATION_EVALUATED",
    "VERIFICATION_MEASUREMENT_RECORDED",
]

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")


def _identifier(value: object, label: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"{label} must be a stable identifier using letters, digits, '_', '.', or '-'.")
    return value


def _text(value: object, label: str) -> str:
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f"{label} must be a non-empty string without surrounding whitespace.")
    return value


def _dataset_id(value: object) -> str:
    if not isinstance(value, str) or not value or value.strip() != value or any(char.isspace() for char in value):
        raise ValueError("dataset_id must be a non-empty string without whitespace.")
    return value


def _fingerprint(value: object, label: str) -> str:
    if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
        raise ValueError(f"{label} must be a lowercase SHA-256 hex digest.")
    return value


def _ordered_tuple(value: object, label: str) -> tuple[Any, ...]:
    if isinstance(value, (str, bytes, bytearray, Mapping)) or not isinstance(value, Sequence):
        raise TypeError(f"{label} must be an ordered sequence (for example, a list or tuple).")
    return tuple(value)


def _aware_utc(value: object, label: str) -> datetime:
    if not isinstance(value, datetime):
        raise TypeError(f"{label} must be a timezone-aware datetime.")
    if value.utcoffset() is None:
        raise ValueError(f"{label} must include timezone information.")
    return value.astimezone(timezone.utc)


def _freeze_json(value: Any, label: str) -> Any:
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{label} must contain only finite numbers.")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{label} keys must be strings.")
            frozen[key] = _freeze_json(item, f"{label}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, f"{label}[]") for item in value)
    raise TypeError(f"{label} contains unsupported value type {type(value).__name__}.")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


@dataclass(frozen=True)
class VariableMapping:
    """A source-column mapping; suggestions remain distinct from confirmations."""

    source_column: str
    variable_id: str
    status: MappingStatus
    provenance: Mapping[str, Any] = field(default_factory=dict)
    confirmed_by: str | None = None
    confirmed_at: datetime | None = None

    def __post_init__(self) -> None:
        _text(self.source_column, "source_column")
        _identifier(self.variable_id, "variable_id")
        if self.status not in {"SUGGESTED", "CONFIRMED", "REJECTED"}:
            raise ValueError("status must be SUGGESTED, CONFIRMED, or REJECTED.")
        if not isinstance(self.provenance, Mapping):
            raise TypeError("mapping provenance must be a mapping.")
        object.__setattr__(self, "provenance", _freeze_json(self.provenance, "mapping provenance"))
        if self.status == "CONFIRMED":
            _text(self.confirmed_by, "confirmed_by")
            if self.confirmed_at is None:
                raise ValueError("confirmed mappings require confirmed_at.")
            object.__setattr__(self, "confirmed_at", _aware_utc(self.confirmed_at, "confirmed_at"))
        elif self.confirmed_by is not None or self.confirmed_at is not None:
            raise ValueError("only confirmed mappings may include confirmation metadata.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "source_column": self.source_column,
            "variable_id": self.variable_id,
            "status": self.status,
            "provenance": _thaw_json(self.provenance),
            "confirmed_by": self.confirmed_by,
            "confirmed_at": self.confirmed_at.isoformat() if self.confirmed_at else None,
        }


@dataclass(frozen=True)
class ObservationalGraphReference:
    """Reference to an observational discovery report and optional snapshot."""

    dataset_id: str
    dataset_fingerprint: str
    specification_id: str
    specification_version: str
    report_id: str
    snapshot_id: str | None = None
    kind: Literal["OBSERVATIONAL_DISCOVERY"] = field(default="OBSERVATIONAL_DISCOVERY", init=False)

    def __post_init__(self) -> None:
        _dataset_id(self.dataset_id)
        _fingerprint(self.dataset_fingerprint, "dataset_fingerprint")
        _identifier(self.specification_id, "specification_id")
        _text(self.specification_version, "specification_version")
        _identifier(self.report_id, "report_id")
        if self.snapshot_id is not None:
            _identifier(self.snapshot_id, "snapshot_id")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "dataset_id": self.dataset_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "specification_id": self.specification_id,
            "specification_version": self.specification_version,
            "report_id": self.report_id,
            "snapshot_id": self.snapshot_id,
        }


@dataclass(frozen=True)
class EngineerDeclaredGraphReference:
    """Reference to an immutable engineer-declared graph, never a discovery report."""

    dataset_id: str
    dataset_fingerprint: str
    specification_id: str
    specification_version: str
    graph_id: str
    graph_version: str
    graph_fingerprint: str
    kind: Literal["ENGINEER_DECLARED"] = field(default="ENGINEER_DECLARED", init=False)

    def __post_init__(self) -> None:
        _dataset_id(self.dataset_id)
        _fingerprint(self.dataset_fingerprint, "dataset_fingerprint")
        _identifier(self.specification_id, "specification_id")
        _text(self.specification_version, "specification_version")
        _identifier(self.graph_id, "graph_id")
        _text(self.graph_version, "graph_version")
        _fingerprint(self.graph_fingerprint, "graph_fingerprint")

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "dataset_id": self.dataset_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "specification_id": self.specification_id,
            "specification_version": self.specification_version,
            "graph_id": self.graph_id,
            "graph_version": self.graph_version,
            "graph_fingerprint": self.graph_fingerprint,
        }


GraphReference: TypeAlias = ObservationalGraphReference | EngineerDeclaredGraphReference


@dataclass(frozen=True)
class Investigation:
    """A versioned immutable snapshot of one operational problem workflow."""

    investigation_id: str
    revision: int
    problem_statement: str
    dataset_id: str
    dataset_fingerprint: str
    specification_id: str
    specification_version: str
    confirmed_outcome_variable: str | None
    confirmed_objective: str | None
    variable_mappings: tuple[VariableMapping, ...]
    selected_graph: GraphReference | None
    status: InvestigationStatus
    created_at: datetime
    updated_at: datetime
    provenance: Mapping[str, Any]
    assumptions: tuple[str, ...]

    def __post_init__(self) -> None:
        _identifier(self.investigation_id, "investigation_id")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 1:
            raise ValueError("revision must be a positive integer.")
        _text(self.problem_statement, "problem_statement")
        _dataset_id(self.dataset_id)
        _fingerprint(self.dataset_fingerprint, "dataset_fingerprint")
        _identifier(self.specification_id, "specification_id")
        _text(self.specification_version, "specification_version")
        if self.confirmed_outcome_variable is not None:
            _identifier(self.confirmed_outcome_variable, "confirmed_outcome_variable")
        if self.confirmed_objective is not None:
            _text(self.confirmed_objective, "confirmed_objective")
        if self.status not in {"DRAFT", "ACTIVE", "COMPLETE", "CLOSED"}:
            raise ValueError("status must be DRAFT, ACTIVE, COMPLETE, or CLOSED.")
        mappings = _ordered_tuple(self.variable_mappings, "variable_mappings")
        if any(not isinstance(item, VariableMapping) for item in mappings):
            raise TypeError("variable_mappings must contain VariableMapping values.")
        confirmed_sources = [item.source_column for item in mappings if item.status == "CONFIRMED"]
        confirmed_variables = [item.variable_id for item in mappings if item.status == "CONFIRMED"]
        if len(set(confirmed_sources)) != len(confirmed_sources):
            raise ValueError("a source column may have at most one confirmed variable mapping.")
        if len(set(confirmed_variables)) != len(confirmed_variables):
            raise ValueError("a variable may have at most one confirmed source-column mapping.")
        object.__setattr__(self, "variable_mappings", mappings)
        if self.selected_graph is not None:
            if not isinstance(self.selected_graph, (ObservationalGraphReference, EngineerDeclaredGraphReference)):
                raise TypeError("selected_graph must be an explicit observational or engineer-declared graph reference.")
            if (
                self.selected_graph.dataset_id != self.dataset_id
                or self.selected_graph.dataset_fingerprint != self.dataset_fingerprint
                or self.selected_graph.specification_id != self.specification_id
                or self.selected_graph.specification_version != self.specification_version
            ):
                raise ValueError("selected_graph lineage must match the investigation dataset and specification.")
        created_at = _aware_utc(self.created_at, "created_at")
        updated_at = _aware_utc(self.updated_at, "updated_at")
        if updated_at < created_at:
            raise ValueError("updated_at must not precede created_at.")
        object.__setattr__(self, "created_at", created_at)
        object.__setattr__(self, "updated_at", updated_at)
        if not isinstance(self.provenance, Mapping):
            raise TypeError("provenance must be a mapping.")
        object.__setattr__(self, "provenance", _freeze_json(self.provenance, "provenance"))
        assumptions = _ordered_tuple(self.assumptions, "assumptions")
        if any(not isinstance(item, str) or not item.strip() for item in assumptions):
            raise ValueError("assumptions must contain non-empty strings.")
        object.__setattr__(self, "assumptions", assumptions)

    def to_dict(self) -> dict[str, Any]:
        return {
            "investigation_id": self.investigation_id,
            "revision": self.revision,
            "problem_statement": self.problem_statement,
            "dataset_id": self.dataset_id,
            "dataset_fingerprint": self.dataset_fingerprint,
            "specification_id": self.specification_id,
            "specification_version": self.specification_version,
            "confirmed_outcome_variable": self.confirmed_outcome_variable,
            "confirmed_objective": self.confirmed_objective,
            "variable_mappings": [item.to_dict() for item in self.variable_mappings],
            "selected_graph": self.selected_graph.to_dict() if self.selected_graph else None,
            "status": self.status,
            "created_at": self.created_at.isoformat(),
            "updated_at": self.updated_at.isoformat(),
            "provenance": _thaw_json(self.provenance),
            "assumptions": list(self.assumptions),
        }

    @property
    def fingerprint(self) -> str:
        encoded = json.dumps(self.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class InvestigationEvent:
    """Append-only, provenance-bearing event attached to an investigation revision."""

    event_id: str
    investigation_id: str
    revision: int
    event_type: InvestigationEventType
    timestamp: datetime
    actor: str
    source: str
    payload: Mapping[str, Any]
    provenance: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _identifier(self.event_id, "event_id")
        _identifier(self.investigation_id, "investigation_id")
        if isinstance(self.revision, bool) or not isinstance(self.revision, int) or self.revision < 1:
            raise ValueError("revision must be a positive integer.")
        allowed = {
            "INVESTIGATION_CREATED", "PROBLEM_INTERPRETATION_SUGGESTED", "OUTCOME_SUGGESTED",
            "OUTCOME_CONFIRMED", "OUTCOME_CHANGED", "OBJECTIVE_SUGGESTED",
            "OBJECTIVE_CONFIRMED", "OBJECTIVE_CHANGED",
            "VARIABLE_MAPPING_SUGGESTED", "VARIABLE_MAPPING_CONFIRMED",
            "GRAPH_SELECTED", "GRAPH_REPLACED", "GRAPH_ASSUMPTIONS_CONFIRMED",
            "ANALYSIS_RUN_ATTACHED", "CONDITIONAL_PREDICTION_RUN_RECORDED",
            "OBSERVATIONAL_SIMULATION_RUN_RECORDED",
            "RECOMMENDATION_EVALUATED", "VERIFICATION_MEASUREMENT_RECORDED",
        }
        if self.event_type not in allowed:
            raise ValueError("event_type is not a supported investigation event type.")
        object.__setattr__(self, "timestamp", _aware_utc(self.timestamp, "timestamp"))
        _text(self.actor, "actor")
        _text(self.source, "source")
        if not isinstance(self.payload, Mapping) or not isinstance(self.provenance, Mapping):
            raise TypeError("event payload and provenance must be mappings.")
        object.__setattr__(self, "payload", _freeze_json(self.payload, "event payload"))
        object.__setattr__(self, "provenance", _freeze_json(self.provenance, "event provenance"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "event_id": self.event_id,
            "investigation_id": self.investigation_id,
            "revision": self.revision,
            "event_type": self.event_type,
            "timestamp": self.timestamp.isoformat(),
            "actor": self.actor,
            "source": self.source,
            "payload": _thaw_json(self.payload),
            "provenance": _thaw_json(self.provenance),
        }


def investigation_from_dict(payload: Mapping[str, Any]) -> Investigation:
    """Reconstruct and validate a canonical investigation payload."""
    raw_graph = payload["selected_graph"]
    graph: GraphReference | None = None
    if raw_graph is not None:
        if not isinstance(raw_graph, Mapping):
            raise ValueError("selected_graph must be an object or null.")
        kind = raw_graph.get("kind")
        if kind == "OBSERVATIONAL_DISCOVERY":
            graph = ObservationalGraphReference(
                dataset_id=raw_graph["dataset_id"], dataset_fingerprint=raw_graph["dataset_fingerprint"],
                specification_id=raw_graph["specification_id"], specification_version=raw_graph["specification_version"],
                report_id=raw_graph["report_id"], snapshot_id=raw_graph["snapshot_id"],
            )
        elif kind == "ENGINEER_DECLARED":
            graph = EngineerDeclaredGraphReference(
                dataset_id=raw_graph["dataset_id"], dataset_fingerprint=raw_graph["dataset_fingerprint"],
                specification_id=raw_graph["specification_id"], specification_version=raw_graph["specification_version"],
                graph_id=raw_graph["graph_id"], graph_version=raw_graph["graph_version"],
                graph_fingerprint=raw_graph["graph_fingerprint"],
            )
        else:
            raise ValueError("selected_graph kind is unsupported.")
    mappings = tuple(
        VariableMapping(
            source_column=item["source_column"], variable_id=item["variable_id"], status=item["status"],
            provenance=item["provenance"], confirmed_by=item["confirmed_by"],
            confirmed_at=datetime.fromisoformat(item["confirmed_at"]) if item["confirmed_at"] else None,
        )
        for item in payload["variable_mappings"]
    )
    result = Investigation(
        investigation_id=payload["investigation_id"], revision=payload["revision"],
        problem_statement=payload["problem_statement"], dataset_id=payload["dataset_id"],
        dataset_fingerprint=payload["dataset_fingerprint"], specification_id=payload["specification_id"],
        specification_version=payload["specification_version"],
        confirmed_outcome_variable=payload["confirmed_outcome_variable"],
        confirmed_objective=payload["confirmed_objective"], variable_mappings=mappings,
        selected_graph=graph, status=payload["status"],
        created_at=datetime.fromisoformat(payload["created_at"]),
        updated_at=datetime.fromisoformat(payload["updated_at"]), provenance=payload["provenance"],
        assumptions=payload["assumptions"],
    )
    if result.to_dict() != dict(payload):
        raise ValueError("Investigation payload is not in canonical form.")
    return result


def event_from_dict(payload: Mapping[str, Any]) -> InvestigationEvent:
    result = InvestigationEvent(
        event_id=payload["event_id"], investigation_id=payload["investigation_id"],
        revision=payload["revision"], event_type=payload["event_type"],
        timestamp=datetime.fromisoformat(payload["timestamp"]), actor=payload["actor"],
        source=payload["source"], payload=payload["payload"], provenance=payload["provenance"],
    )
    if result.to_dict() != dict(payload):
        raise ValueError("Investigation event payload is not in canonical form.")
    return result
