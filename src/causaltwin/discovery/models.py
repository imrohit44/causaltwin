"""Immutable report and PAG edge models for CausalTwin causal discovery."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

from causaltwin._windows import RowWindowBoundaryEvidence

EndpointMark = Literal["TAIL", "ARROW", "CIRCLE"]
DiscoveryStatus = Literal["SUCCESS", "INSUFFICIENT_DATA"]

_EDGE_NOTATION: dict[tuple[EndpointMark, EndpointMark], str] = {
    ("TAIL", "ARROW"): "-->",
    ("CIRCLE", "ARROW"): "o->",
    ("CIRCLE", "CIRCLE"): "o-o",
    ("ARROW", "ARROW"): "<->",
    ("TAIL", "CIRCLE"): "--o",
    ("TAIL", "TAIL"): "---",
}


def format_edge_notation(
    source: str,
    target: str,
    source_endpoint: EndpointMark,
    target_endpoint: EndpointMark,
) -> str:
    """Format a PAG/CPDAG edge into a human-readable string."""
    connector = _EDGE_NOTATION.get((source_endpoint, target_endpoint))
    if connector is None:
        connector = f"{source_endpoint}--{target_endpoint}"
    return f"{source} {connector} {target}"


@dataclass(frozen=True)
class DiscoveredEdge:
    """Discovered graph edge preserving both endpoint marks explicitly."""

    source: str
    target: str
    source_endpoint: EndpointMark
    target_endpoint: EndpointMark
    notation: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize the edge to a JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class DiscoveryReport:
    """Structured output report produced by CausalDiscoveryEngine.discover()."""

    status: DiscoveryStatus
    algorithm: str
    ci_test: str
    alpha: float
    n_rows_input: int
    n_rows_used: int
    variables: tuple[str, ...]
    edges: tuple[DiscoveredEdge, ...]
    sampling_strategy: str
    subsampled: bool
    regime_label: str | None
    enforce_setpoint_tiers: bool
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    reason: str | None = None
    n_rows_window: int | None = None
    window_start_row: int | None = None
    window_end_row: int | None = None
    window_timestamp_start: str | None = None
    window_timestamp_end: str | None = None
    boundary_evidence: RowWindowBoundaryEvidence = field(
        default_factory=RowWindowBoundaryEvidence
    )
    source_dataset_fingerprint: str | None = None
    dataset_specification_identifier: str | None = None
    dataset_specification_version: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the discovery report to a strictly JSON-safe dictionary."""
        report = {
            "status": self.status,
            "algorithm": self.algorithm,
            "ci_test": self.ci_test,
            "alpha": self.alpha,
            "n_rows_input": self.n_rows_input,
            "n_rows_window": self.n_rows_window,
            "window_start_row": self.window_start_row,
            "window_end_row": self.window_end_row,
            "n_rows_used": self.n_rows_used,
            "variables": list(self.variables),
            "edges": [edge.to_dict() for edge in self.edges],
            "sampling_strategy": self.sampling_strategy,
            "subsampled": self.subsampled,
            "regime_label": self.regime_label,
            "enforce_setpoint_tiers": self.enforce_setpoint_tiers,
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "reason": self.reason,
            "boundary_evidence": self.boundary_evidence.to_dict(),
            "source_dataset_fingerprint": self.source_dataset_fingerprint,
        }
        if (
            self.window_timestamp_start is not None
            and self.window_timestamp_end is not None
        ):
            report["window_timestamp_start"] = self.window_timestamp_start
            report["window_timestamp_end"] = self.window_timestamp_end
        if self.dataset_specification_identifier is not None:
            report["dataset_specification_identifier"] = self.dataset_specification_identifier
        if self.dataset_specification_version is not None:
            report["dataset_specification_version"] = self.dataset_specification_version
        return report
