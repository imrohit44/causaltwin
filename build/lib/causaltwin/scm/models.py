"""Deeply immutable data models for the CausalTwin PartialSCM representation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import math
from types import MappingProxyType
from typing import Any, Literal

import numpy as np

from causaltwin._windows import RowWindowBoundaryEvidence, normalize_row_window

MechanismStatus = Literal[
    "ANCESTRAL_ONLY",
    "AMBIGUOUS",
    "CONFOUNDED",
    "ASSUMED_EXOGENOUS_ROOT",
    "INSUFFICIENT_DATA",
]
SCMStatus = Literal["ANCESTRAL_ONLY", "PARTIAL_ASSUMED", "INSUFFICIENT_DATA"]


def _freeze_value(value: Any) -> Any:
    """Recursively freeze mappings, sequences, and arrays; reject arbitrary mutable objects."""
    if isinstance(value, Mapping):
        return MappingProxyType(
            {str(k): _freeze_value(v) for k, v in value.items()}
        )
    if isinstance(value, np.ndarray):
        return tuple(_freeze_value(item) for item in value.tolist())
    if isinstance(value, np.generic):
        return _freeze_value(value.item())
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_value(item) for item in value)
    if isinstance(value, (set, frozenset)):
        return tuple(sorted((_freeze_value(item) for item in value), key=str))
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(
                f"Non-finite float value {value!r} is not permitted in SCM models."
            )
        return value
    if isinstance(
        value,
        (
            bool,
            int,
            str,
            type(None),
            DataProvenance,
            DiscoveryEdgeMetadata,
            DiscoveryMetadata,
            RowWindowBoundaryEvidence,
            AncestralSpec,
            ObservationalSummary,
            VariableModel,
            PartialSCM,
        ),
    ):
        return value
    raise TypeError(
        f"Unsupported mutable or non-serializable value of type {type(value).__name__!r} in SCM model."
    )


def _unfreeze_to_json(value: Any) -> Any:
    """Recursively convert frozen structures into fresh JSON-safe Python objects."""
    if hasattr(value, "to_dict"):
        return value.to_dict()
    if isinstance(value, Mapping):
        return {str(k): _unfreeze_to_json(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [_unfreeze_to_json(item) for item in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    return value


@dataclass(frozen=True)
class DataProvenance:
    """Dataset identity and provenance metadata without storing raw telemetry."""

    n_rows: int
    columns: tuple[str, ...]
    dtypes: Mapping[str, str]
    dataset_fingerprint: str
    dataset_version: str | None = None
    subsampled: bool = False
    sampling_strategy: str = "none"

    def __post_init__(self) -> None:
        object.__setattr__(self, "columns", tuple(str(c) for c in self.columns))
        object.__setattr__(self, "dtypes", _freeze_value(dict(self.dtypes)))

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh JSON-safe dictionary representation."""
        return {
            "n_rows": self.n_rows,
            "columns": list(self.columns),
            "dtypes": _unfreeze_to_json(self.dtypes),
            "dataset_fingerprint": self.dataset_fingerprint,
            "dataset_version": self.dataset_version,
            "subsampled": self.subsampled,
            "sampling_strategy": self.sampling_strategy,
        }


def _resolve_discovery_window(
    *,
    row_count: int,
    n_rows_input: int,
    n_rows_used: int,
    n_rows_window: int | None,
    window_start_row: int | None,
    window_end_row: int | None,
) -> tuple[int, int]:
    """Validate window metadata, allowing all-missing fields only as a full legacy window."""
    if (
        isinstance(n_rows_input, bool)
        or not isinstance(n_rows_input, int)
        or n_rows_input != row_count
    ):
        raise ValueError(
            "DiscoveryReport.n_rows_input must match the full source dataset row count."
        )

    metadata = (n_rows_window, window_start_row, window_end_row)
    if all(value is None for value in metadata):
        start, end = normalize_row_window(row_count)
    elif any(value is None for value in metadata):
        raise ValueError(
            "Discovery window metadata must include the selected row count and both row bounds."
        )
    else:
        start, end = normalize_row_window(
            row_count,
            start_row=window_start_row,
            end_row=window_end_row,
        )
        if (
            isinstance(n_rows_window, bool)
            or not isinstance(n_rows_window, int)
            or n_rows_window != end - start
        ):
            raise ValueError(
                "DiscoveryReport.n_rows_window must equal window_end_row - window_start_row."
            )

    if (
        isinstance(n_rows_used, bool)
        or not isinstance(n_rows_used, int)
        or not 0 <= n_rows_used <= end - start
    ):
        raise ValueError(
            "Discovery n_rows_used must be between zero and the selected window row count."
        )
    return start, end


@dataclass(frozen=True)
class DiscoveryEdgeMetadata:
    """Exact endpoint-preserving edge snapshot copied from a DiscoveryReport."""

    source: str
    target: str
    source_endpoint: str
    target_endpoint: str
    notation: str

    def to_dict(self) -> dict[str, str]:
        """Return a fresh JSON-safe edge representation."""
        return {
            "source": self.source,
            "target": self.target,
            "source_endpoint": self.source_endpoint,
            "target_endpoint": self.target_endpoint,
            "notation": self.notation,
        }


@dataclass(frozen=True)
class DiscoveryMetadata:
    """Metadata copied from DiscoveryReport without internal library objects."""

    status: str
    algorithm: str
    ci_test: str
    alpha: float
    n_rows_input: int
    n_rows_used: int
    enforce_setpoint_tiers: bool
    regime_label: str | None = None
    n_rows_window: int | None = None
    window_start_row: int | None = None
    window_end_row: int | None = None
    source_dataset_fingerprint: str | None = None
    discovery_report_fingerprint: str | None = None
    graph_edges: tuple[DiscoveryEdgeMetadata, ...] | None = None
    boundary_evidence: RowWindowBoundaryEvidence = field(
        default_factory=RowWindowBoundaryEvidence
    )

    def __post_init__(self) -> None:
        if not math.isfinite(self.alpha):
            raise ValueError("alpha must be finite.")
        if self.graph_edges is not None:
            object.__setattr__(self, "graph_edges", tuple(self.graph_edges))

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh JSON-safe dictionary representation."""
        return {
            "status": self.status,
            "algorithm": self.algorithm,
            "ci_test": self.ci_test,
            "alpha": self.alpha,
            "n_rows_input": self.n_rows_input,
            "n_rows_used": self.n_rows_used,
            "enforce_setpoint_tiers": self.enforce_setpoint_tiers,
            "regime_label": self.regime_label,
            "n_rows_window": self.n_rows_window,
            "window_start_row": self.window_start_row,
            "window_end_row": self.window_end_row,
            "source_dataset_fingerprint": self.source_dataset_fingerprint,
            "discovery_report_fingerprint": self.discovery_report_fingerprint,
            "graph_edges": (
                [edge.to_dict() for edge in self.graph_edges]
                if self.graph_edges is not None
                else None
            ),
            "boundary_evidence": self.boundary_evidence.to_dict(),
        }


@dataclass(frozen=True)
class AncestralSpec:
    """PAG-derived relationship classification for a single variable."""

    definite_ancestors: tuple[str, ...] = ()
    possible_ancestors_or_confounded: tuple[str, ...] = ()
    confirmed_confounded_with: tuple[str, ...] = ()
    ambiguous_neighbors: tuple[str, ...] = ()
    undirected_neighbors: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "definite_ancestors",
            "possible_ancestors_or_confounded",
            "confirmed_confounded_with",
            "ambiguous_neighbors",
            "undirected_neighbors",
        ):
            val = getattr(self, field_name)
            object.__setattr__(self, field_name, tuple(str(x) for x in val))

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh JSON-safe dictionary representation."""
        return {
            "definite_ancestors": list(self.definite_ancestors),
            "possible_ancestors_or_confounded": list(self.possible_ancestors_or_confounded),
            "confirmed_confounded_with": list(self.confirmed_confounded_with),
            "ambiguous_neighbors": list(self.ambiguous_neighbors),
            "undirected_neighbors": list(self.undirected_neighbors),
        }


@dataclass(frozen=True)
class ObservationalSummary:
    """Strictly non-causal descriptive summary for an observed variable."""

    n_total: int
    n_finite: int
    n_missing_or_non_finite: int
    mean: float | None
    std: float | None
    min_value: float | None
    max_value: float | None
    top_correlations: Mapping[str, float]
    causal_claim: Literal[False] = False

    def __post_init__(self) -> None:
        if self.causal_claim is not False:
            raise ValueError("ObservationalSummary.causal_claim must always be False.")
        for attr in ("mean", "std", "min_value", "max_value"):
            val = getattr(self, attr)
            if val is not None and not math.isfinite(val):
                raise ValueError(f"ObservationalSummary.{attr} must be finite or None.")
        object.__setattr__(
            self, "top_correlations", _freeze_value(dict(self.top_correlations))
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh JSON-safe dictionary representation."""
        return {
            "n_total": self.n_total,
            "n_finite": self.n_finite,
            "n_missing_or_non_finite": self.n_missing_or_non_finite,
            "mean": self.mean,
            "std": self.std,
            "min_value": self.min_value,
            "max_value": self.max_value,
            "top_correlations": _unfreeze_to_json(self.top_correlations),
            "causal_claim": self.causal_claim,
        }


@dataclass(frozen=True)
class VariableModel:
    """Per-variable ancestral classification and non-causal observational summary."""

    variable: str
    mechanism_status: MechanismStatus
    ancestral_spec: AncestralSpec
    mechanism_parents: tuple[str, ...] = ()
    provenance: str = "discovered"
    observational_summary: ObservationalSummary | None = None

    def __post_init__(self) -> None:
        if self.mechanism_parents:
            raise ValueError(
                "mechanism_parents must remain empty in the initial PartialSCM representation."
            )
        object.__setattr__(self, "mechanism_parents", ())

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh JSON-safe dictionary representation."""
        return {
            "variable": self.variable,
            "mechanism_status": self.mechanism_status,
            "ancestral_spec": self.ancestral_spec.to_dict(),
            "mechanism_parents": list(self.mechanism_parents),
            "provenance": self.provenance,
            "observational_summary": (
                self.observational_summary.to_dict()
                if self.observational_summary is not None
                else None
            ),
        }


@dataclass(frozen=True)
class PartialSCM:
    """Deeply immutable partial structural causal model representation."""

    schema_version: str
    model_id: str
    status: SCMStatus
    regime_label: str | None
    data_provenance: DataProvenance
    discovery_metadata: DiscoveryMetadata
    variables: tuple[str, ...]
    variable_models: Mapping[str, VariableModel]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "variables", tuple(str(v) for v in self.variables))
        object.__setattr__(
            self, "variable_models", _freeze_value(dict(self.variable_models))
        )
        object.__setattr__(self, "assumptions", tuple(str(a) for a in self.assumptions))
        object.__setattr__(self, "limitations", tuple(str(lim) for lim in self.limitations))

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, strictly JSON-safe dictionary representation."""
        return {
            "schema_version": self.schema_version,
            "model_id": self.model_id,
            "status": self.status,
            "regime_label": self.regime_label,
            "data_provenance": self.data_provenance.to_dict(),
            "discovery_metadata": self.discovery_metadata.to_dict(),
            "variables": list(self.variables),
            "variable_models": _unfreeze_to_json(self.variable_models),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
        }
