"""Shared validation for discovery reports and their derived PartialSCMs."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence

from causaltwin._windows import RowWindowBoundaryEvidence
from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.scm.models import (
    AncestralSpec,
    DiscoveryEdgeMetadata,
    PartialSCM,
    VariableModel,
    _resolve_discovery_window,
)

_ENDPOINTS = frozenset({"TAIL", "ARROW", "CIRCLE"})
_SUPPORTED_ENDPOINT_PAIRS = frozenset(
    {
        ("TAIL", "ARROW"),
        ("ARROW", "TAIL"),
        ("CIRCLE", "ARROW"),
        ("ARROW", "CIRCLE"),
        ("ARROW", "ARROW"),
        ("CIRCLE", "CIRCLE"),
        ("TAIL", "TAIL"),
    }
)

EdgeSignature = tuple[str, str, str, str]


def _validate_variables(variables: Sequence[object], label: str) -> tuple[str, ...]:
    if isinstance(variables, (str, bytes)) or not isinstance(variables, Sequence):
        raise ValueError(f"{label} must be a sequence of unique variable names.")
    normalized = tuple(variables)
    if not normalized or any(
        not isinstance(variable, str) or not variable for variable in normalized
    ):
        raise ValueError(f"{label} must contain non-empty string variable names.")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"{label} contains duplicate variables.")
    return normalized


def _canonical_edge_signature(
    source: str,
    target: str,
    source_endpoint: str,
    target_endpoint: str,
) -> EdgeSignature:
    if source == target:
        raise ValueError(f"Self-loop detected on {source!r}.")
    if (source, source_endpoint) <= (target, target_endpoint):
        return source, target, source_endpoint, target_endpoint
    return target, source, target_endpoint, source_endpoint


def _edge_signatures(
    edges: Sequence[object],
    variables: tuple[str, ...],
    label: str,
) -> tuple[EdgeSignature, ...]:
    variable_set = set(variables)
    signatures: list[EdgeSignature] = []
    adjacencies: set[tuple[str, str]] = set()
    for edge in edges:
        if not isinstance(edge, (DiscoveredEdge, DiscoveryEdgeMetadata)):
            raise ValueError(f"{label} contains an invalid edge record.")
        source = edge.source
        target = edge.target
        source_endpoint = edge.source_endpoint
        target_endpoint = edge.target_endpoint
        if not isinstance(source, str) or not isinstance(target, str):
            raise ValueError(f"{label} edge endpoints must be variable names.")
        if source not in variable_set or target not in variable_set:
            raise ValueError(
                f"{label} edge {edge.notation!r} references a variable outside the declared set."
            )
        if (
            source_endpoint not in _ENDPOINTS
            or target_endpoint not in _ENDPOINTS
            or (source_endpoint, target_endpoint) not in _SUPPORTED_ENDPOINT_PAIRS
        ):
            raise ValueError(
                f"Unsupported edge endpoint combination ({source_endpoint!r}, "
                f"{target_endpoint!r}) for {label} edge {edge.notation!r}."
            )
        adjacency = tuple(sorted((source, target)))
        if adjacency in adjacencies:
            raise ValueError(
                f"{label} contains Duplicate edge adjacency {adjacency!r}."
            )
        adjacencies.add(adjacency)
        signatures.append(
            _canonical_edge_signature(
                source, target, source_endpoint, target_endpoint
            )
        )
    return tuple(sorted(signatures))


def _validate_boundary_evidence(
    evidence: RowWindowBoundaryEvidence,
    window: tuple[int, int],
    label: str,
) -> None:
    if not isinstance(evidence, RowWindowBoundaryEvidence):
        raise ValueError(f"{label} boundary evidence has an invalid type.")
    if not isinstance(evidence.assessment_available, bool):
        raise ValueError(f"{label} boundary assessment availability must be boolean.")
    if not isinstance(evidence.explanation, str) or not evidence.explanation:
        raise ValueError(f"{label} boundary evidence must include an explanation.")
    if not isinstance(evidence.boundary_positions, tuple):
        raise ValueError(f"{label} boundary positions must be an immutable tuple.")

    positions = evidence.boundary_positions
    if any(
        isinstance(position, bool) or not isinstance(position, int)
        for position in positions
    ):
        raise ValueError(f"{label} boundary positions must be integers.")
    if tuple(sorted(set(positions))) != positions:
        raise ValueError(f"{label} boundary positions must be unique and sorted.")

    start, end = window
    if any(not start < position < end for position in positions):
        raise ValueError(
            f"{label} boundary positions must lie strictly inside the selected window."
        )
    if evidence.assessment_available:
        if evidence.crosses_known_boundary is not bool(positions):
            raise ValueError(
                f"{label} boundary-crossing flag does not match its positions."
            )
    elif evidence.crosses_known_boundary is not None or positions:
        raise ValueError(
            f"{label} unavailable boundary evidence cannot assert a crossing or positions."
        )


def validate_discovery_report(
    report: DiscoveryReport,
    *,
    row_count: int | None = None,
    data_columns: Sequence[str] | None = None,
    dataset_fingerprint: str | None = None,
) -> None:
    """Validate report variables, graph, window, boundary evidence, and known provenance."""
    if not isinstance(report, DiscoveryReport):
        raise TypeError("report must be a DiscoveryReport.")

    variables = _validate_variables(report.variables, "DiscoveryReport.variables")
    source_rows = report.n_rows_input if row_count is None else row_count
    if report.n_rows_input != source_rows:
        raise ValueError(
            "DiscoveryReport.n_rows_input does not match the full source row count."
        )
    window = _resolve_discovery_window(
        row_count=source_rows,
        n_rows_input=report.n_rows_input,
        n_rows_used=report.n_rows_used,
        n_rows_window=report.n_rows_window,
        window_start_row=report.window_start_row,
        window_end_row=report.window_end_row,
    )
    if isinstance(report.edges, (str, bytes)) or not isinstance(report.edges, Sequence):
        raise ValueError("DiscoveryReport.edges must be a sequence of edge records.")
    _edge_signatures(report.edges, variables, "DiscoveryReport")
    _validate_boundary_evidence(report.boundary_evidence, window, "DiscoveryReport")

    if data_columns is not None:
        columns = tuple(data_columns)
        if any(not isinstance(column, str) for column in columns):
            raise ValueError("Source data column names must be strings.")
        if len(set(columns)) != len(columns):
            raise ValueError("Source data contains duplicate column names.")
        missing = [variable for variable in variables if variable not in columns]
        if missing:
            raise ValueError(
                f"DiscoveryReport.variables are missing from source data: {missing}."
            )

    if report.source_dataset_fingerprint is not None:
        if (
            not isinstance(report.source_dataset_fingerprint, str)
            or not report.source_dataset_fingerprint
        ):
            raise ValueError(
                "DiscoveryReport.source_dataset_fingerprint must be a non-empty string or None."
            )
        if (
            dataset_fingerprint is not None
            and report.source_dataset_fingerprint != dataset_fingerprint
        ):
            raise ValueError(
                "DiscoveryReport source dataset fingerprint does not match its registered dataset."
            )


def compute_discovery_report_fingerprint(report: DiscoveryReport) -> str:
    """Fingerprint the complete serialized report as its immutable discovery lineage."""
    validate_discovery_report(report)
    encoded = json.dumps(
        report.to_dict(),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def graph_edge_metadata(report: DiscoveryReport) -> tuple[DiscoveryEdgeMetadata, ...]:
    """Create an exact, immutable endpoint-preserving snapshot of report edges."""
    return tuple(
        DiscoveryEdgeMetadata(
            source=edge.source,
            target=edge.target,
            source_endpoint=edge.source_endpoint,
            target_endpoint=edge.target_endpoint,
            notation=edge.notation,
        )
        for edge in report.edges
    )


def _add_projection_edge(
    edges: dict[tuple[str, str], EdgeSignature],
    source: str,
    target: str,
    source_endpoint: str,
    target_endpoint: str,
) -> None:
    signature = _canonical_edge_signature(
        source, target, source_endpoint, target_endpoint
    )
    adjacency = tuple(sorted((source, target)))
    if adjacency in edges:
        raise ValueError(
            f"PartialSCM graph contains duplicate edge adjacency {adjacency!r}."
        )
    edges[adjacency] = signature


def _partial_scm_graph_signature(scm: PartialSCM) -> tuple[EdgeSignature, ...]:
    variables = _validate_variables(scm.variables, "PartialSCM.variables")
    if not isinstance(scm.variable_models, Mapping):
        raise ValueError("PartialSCM.variable_models must be a mapping.")
    if tuple(scm.variable_models) != variables:
        raise ValueError(
            "PartialSCM.variable_models keys must match PartialSCM.variables in order."
        )

    for variable, variable_model in scm.variable_models.items():
        if not isinstance(variable_model, VariableModel):
            raise ValueError(
                f"PartialSCM.variable_models[{variable!r}] is not a VariableModel."
            )
        if variable_model.variable != variable:
            raise ValueError(
                f"PartialSCM variable model {variable!r} declares "
                f"{variable_model.variable!r}."
            )
        if not isinstance(variable_model.ancestral_spec, AncestralSpec):
            raise ValueError(
                f"PartialSCM variable model {variable!r} has an invalid ancestral spec."
            )

    variable_set = set(variables)
    projected: dict[tuple[str, str], EdgeSignature] = {}
    for target, variable_model in scm.variable_models.items():
        spec = variable_model.ancestral_spec
        for category in (
            "definite_ancestors",
            "possible_ancestors_or_confounded",
            "confirmed_confounded_with",
            "ambiguous_neighbors",
            "undirected_neighbors",
        ):
            values = getattr(spec, category)
            if (
                not isinstance(values, tuple)
                or any(not isinstance(value, str) for value in values)
                or len(set(values)) != len(values)
            ):
                raise ValueError(
                    f"PartialSCM {category} for {target!r} must be a unique tuple."
                )
            unknown = [value for value in values if value not in variable_set]
            if unknown:
                raise ValueError(
                    f"PartialSCM {category} for {target!r} contains unknown variables: {unknown}."
                )

        for source in spec.definite_ancestors:
            _add_projection_edge(projected, source, target, "TAIL", "ARROW")
        for source in spec.possible_ancestors_or_confounded:
            _add_projection_edge(projected, source, target, "CIRCLE", "ARROW")

        for category, endpoint in (
            ("confirmed_confounded_with", "ARROW"),
            ("ambiguous_neighbors", "CIRCLE"),
            ("undirected_neighbors", "TAIL"),
        ):
            for neighbor in getattr(spec, category):
                reciprocal = getattr(
                    scm.variable_models[neighbor].ancestral_spec, category
                )
                if target not in reciprocal:
                    raise ValueError(
                        f"PartialSCM {category} must be symmetric for "
                        f"{target!r} and {neighbor!r}."
                    )
                if target < neighbor:
                    _add_projection_edge(
                        projected, target, neighbor, endpoint, endpoint
                    )

    return tuple(sorted(projected.values()))


def validate_partial_scm_integrity(scm: PartialSCM) -> None:
    """Validate SCM variable, window, provenance, boundary, and graph snapshots."""
    if not isinstance(scm, PartialSCM):
        raise TypeError("scm must be a PartialSCM.")
    graph_signature = _partial_scm_graph_signature(scm)
    provenance = scm.data_provenance
    metadata = scm.discovery_metadata
    if (
        not isinstance(provenance.dataset_fingerprint, str)
        or not provenance.dataset_fingerprint
    ):
        raise ValueError("PartialSCM data provenance must include a dataset fingerprint.")
    if len(set(provenance.columns)) != len(provenance.columns):
        raise ValueError("PartialSCM data provenance contains duplicate columns.")
    if (
        metadata.source_dataset_fingerprint is not None
        and metadata.source_dataset_fingerprint != provenance.dataset_fingerprint
    ):
        raise ValueError(
            "PartialSCM source fingerprint does not match its data provenance."
        )
    window = _resolve_discovery_window(
        row_count=provenance.n_rows,
        n_rows_input=metadata.n_rows_input,
        n_rows_used=metadata.n_rows_used,
        n_rows_window=metadata.n_rows_window,
        window_start_row=metadata.window_start_row,
        window_end_row=metadata.window_end_row,
    )
    _validate_boundary_evidence(
        metadata.boundary_evidence, window, "PartialSCM"
    )
    if metadata.graph_edges is not None:
        snapshot_signature = _edge_signatures(
            metadata.graph_edges, scm.variables, "PartialSCM graph snapshot"
        )
        if snapshot_signature != graph_signature:
            raise ValueError(
                "PartialSCM graph snapshot does not match its variable-model graph."
            )


def validate_discovery_scm_consistency(
    report: DiscoveryReport,
    scm: PartialSCM,
    *,
    dataset_fingerprint: str | None = None,
) -> None:
    """Require a PartialSCM to preserve the report graph and all discovery lineage."""
    if not isinstance(scm, PartialSCM):
        raise TypeError("scm must be a PartialSCM.")
    validate_discovery_report(
        report,
        row_count=scm.data_provenance.n_rows,
        data_columns=scm.data_provenance.columns,
        dataset_fingerprint=(
            dataset_fingerprint
            if dataset_fingerprint is not None
            else scm.data_provenance.dataset_fingerprint
        ),
    )
    validate_partial_scm_integrity(scm)

    if tuple(scm.variables) != tuple(report.variables):
        raise ValueError(
            "PartialSCM.variables does not match DiscoveryReport.variables in order."
        )
    report_edges = _edge_signatures(report.edges, report.variables, "DiscoveryReport")
    scm_edges = _partial_scm_graph_signature(scm)
    if report_edges != scm_edges:
        raise ValueError(
            "PartialSCM graph edges/endpoints do not match DiscoveryReport.edges."
        )

    metadata = scm.discovery_metadata
    report_window = _resolve_discovery_window(
        row_count=scm.data_provenance.n_rows,
        n_rows_input=report.n_rows_input,
        n_rows_used=report.n_rows_used,
        n_rows_window=report.n_rows_window,
        window_start_row=report.window_start_row,
        window_end_row=report.window_end_row,
    )
    scm_window = _resolve_discovery_window(
        row_count=scm.data_provenance.n_rows,
        n_rows_input=metadata.n_rows_input,
        n_rows_used=metadata.n_rows_used,
        n_rows_window=metadata.n_rows_window,
        window_start_row=metadata.window_start_row,
        window_end_row=metadata.window_end_row,
    )

    matching_metadata = (
        metadata.status == report.status
        and metadata.algorithm == report.algorithm
        and metadata.ci_test == report.ci_test
        and metadata.alpha == report.alpha
        and metadata.n_rows_input == report.n_rows_input
        and metadata.n_rows_used == report.n_rows_used
        and metadata.enforce_setpoint_tiers == report.enforce_setpoint_tiers
        and metadata.regime_label == report.regime_label
        and scm.regime_label == report.regime_label
        and scm_window == report_window
        and metadata.boundary_evidence == report.boundary_evidence
        and metadata.source_dataset_fingerprint
        == report.source_dataset_fingerprint
        and scm.data_provenance.subsampled == report.subsampled
        and scm.data_provenance.sampling_strategy == report.sampling_strategy
    )
    if not matching_metadata:
        raise ValueError(
            "PartialSCM discovery metadata/variables/window/boundary evidence "
            "do not match the supplied DiscoveryReport."
        )

    if (
        report.source_dataset_fingerprint is not None
        and scm.data_provenance.dataset_fingerprint
        != report.source_dataset_fingerprint
    ):
        raise ValueError(
            "DiscoveryReport source dataset fingerprint does not match PartialSCM provenance."
        )
    if (
        metadata.discovery_report_fingerprint is not None
        and metadata.discovery_report_fingerprint
        != compute_discovery_report_fingerprint(report)
    ):
        raise ValueError(
            "PartialSCM discovery report fingerprint does not match the supplied report."
        )
    if metadata.graph_edges is not None:
        snapshot_signature = _edge_signatures(
            metadata.graph_edges, scm.variables, "PartialSCM graph snapshot"
        )
        if snapshot_signature != report_edges:
            raise ValueError(
                "PartialSCM graph snapshot does not match DiscoveryReport.edges."
            )
        if metadata.graph_edges != graph_edge_metadata(report):
            raise ValueError(
                "PartialSCM graph edge records do not exactly match DiscoveryReport.edges."
            )
    if (
        dataset_fingerprint is not None
        and scm.data_provenance.dataset_fingerprint != dataset_fingerprint
    ):
        raise ValueError(
            "PartialSCM data fingerprint does not match the expected source dataset."
        )
