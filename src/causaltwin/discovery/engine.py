"""Standalone causal discovery engine for CausalTwin observable telemetry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd
from causallearn.graph.Endpoint import Endpoint
from causallearn.graph.GraphNode import GraphNode
from causallearn.search.ConstraintBased.FCI import fci
from causallearn.search.ConstraintBased.PC import pc
from causallearn.utils.PCUtils.BackgroundKnowledge import BackgroundKnowledge

from causaltwin.discovery.config import DiscoveryConfig
from causaltwin.discovery.models import (
    DiscoveredEdge,
    DiscoveryReport,
    EndpointMark,
    format_edge_notation,
)
from causaltwin._telemetry import OBSERVABLE_COLUMNS, OperatingLimitsConfig
from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin._windows import (
    assess_row_window_boundaries,
    normalize_row_window,
)
from causaltwin.monitoring.data_quality import DataQualityConfig, TelemetryQualityMonitor

DISCOVERY_COLUMNS: tuple[str, ...] = OBSERVABLE_COLUMNS
CONTINUOUS_DISCOVERY_COLUMNS: tuple[str, ...] = tuple(
    col for col in OBSERVABLE_COLUMNS if col != "failure"
)
SETPOINT_COLUMNS: tuple[str, ...] = ("machine_load_setpoint", "coolant_setpoint")


def _map_endpoint(ep: Endpoint) -> EndpointMark:
    """Convert a causal-learn Endpoint enum instance to EndpointMark."""
    if ep == Endpoint.TAIL:
        return "TAIL"
    if ep == Endpoint.ARROW:
        return "ARROW"
    if ep == Endpoint.CIRCLE:
        return "CIRCLE"
    raise ValueError(f"Unsupported causal-learn endpoint: {ep!r}.")


def map_causal_learn_edge(edge: Any) -> DiscoveredEdge:
    """Convert a causal-learn Edge into a DiscoveredEdge preserving both endpoints."""
    node1 = edge.get_node1().get_name()
    node2 = edge.get_node2().get_name()
    ep1 = _map_endpoint(edge.get_endpoint1())
    ep2 = _map_endpoint(edge.get_endpoint2())

    # Normalize ARROW--TAIL / ARROW--CIRCLE so directed/partially-directed edges read A --> B or A o-> B
    if ep1 == "ARROW" and ep2 in ("TAIL", "CIRCLE"):
        source, target, source_ep, target_ep = node2, node1, ep2, ep1
    elif ep1 == "CIRCLE" and ep2 == "TAIL":
        source, target, source_ep, target_ep = node2, node1, ep2, ep1
    else:
        source, target, source_ep, target_ep = node1, node2, ep1, ep2

    return DiscoveredEdge(
        source=source,
        target=target,
        source_endpoint=source_ep,
        target_endpoint=target_ep,
        notation=format_edge_notation(source, target, source_ep, target_ep),
    )


def _build_setpoint_background_knowledge(variables: tuple[str, ...]) -> BackgroundKnowledge:
    """Forbid incoming edges into actionable setpoint variables."""
    bk = BackgroundKnowledge()
    nodes = {name: GraphNode(name) for name in variables}
    for setpoint in SETPOINT_COLUMNS:
        if setpoint not in nodes:
            continue
        for other in variables:
            if other != setpoint:
                bk.add_forbidden_by_node(nodes[other], nodes[setpoint])
    return bk


def _unbounded_operating_limits() -> OperatingLimitsConfig:
    """Return unbounded operating limits so discovery validates finiteness without range clipping."""
    neg_inf = float("-inf")
    pos_inf = float("inf")
    return OperatingLimitsConfig(
        load_min=neg_inf,
        load_max=pos_inf,
        coolant_flow_min=neg_inf,
        coolant_flow_max=pos_inf,
        temperature_min=neg_inf,
        temperature_max=pos_inf,
        vibration_min=neg_inf,
        vibration_max=pos_inf,
        pressure_min=neg_inf,
        pressure_max=pos_inf,
    )


class CausalDiscoveryEngine:
    """Independent causal discovery engine producing PAG/CPDAG reports from telemetry."""

    def __init__(
        self,
        config: DiscoveryConfig | None = None,
        *,
        generic_variable_types: Mapping[str, str] | None = None,
    ) -> None:
        self.config = config if config is not None else DiscoveryConfig()
        self._generic_variable_types = (
            dict(generic_variable_types) if generic_variable_types is not None else None
        )
        self._generic_variables = (
            tuple(self._generic_variable_types) if self._generic_variable_types is not None else None
        )
        self._quality_monitor = (
            TelemetryQualityMonitor(
                DataQualityConfig(
                    operating_limits=_unbounded_operating_limits(),
                    required_columns=DISCOVERY_COLUMNS,
                    min_observations=20,
                )
            )
            if self._generic_variable_types is None
            else None
        )

    def _validate_input(self, data: pd.DataFrame) -> None:
        """Validate observable telemetry schema and value integrity without mutating data."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")

        if self._generic_variable_types is not None:
            if not self._generic_variables:
                raise ValueError("Generic discovery requires at least one declared variable.")
            missing = [name for name in self._generic_variables if name not in data.columns]
            if missing:
                raise ValueError(f"Generic discovery variables are missing from data: {missing}.")
            for name in self._generic_variables:
                variable_type = self._generic_variable_types[name]
                if variable_type not in {"continuous", "binary"}:
                    raise ValueError(
                        f"Variable {name!r} has unsupported discovery type {variable_type!r}."
                    )
                values = data[name]
                if not pd.api.types.is_numeric_dtype(values.dtype):
                    raise ValueError(f"Generic discovery variable {name!r} must be numeric.")
                array = values.to_numpy(dtype=np.float64, copy=False)
                if not np.isfinite(array).all():
                    raise ValueError(f"Generic discovery variable {name!r} contains missing or non-finite values.")
                if variable_type == "binary" and not np.isin(array, (0.0, 1.0)).all():
                    raise ValueError(f"Binary discovery variable {name!r} must contain only 0 and 1.")
            return

        unexpected = [str(col) for col in data.columns if col not in DISCOVERY_COLUMNS]
        if unexpected:
            raise ValueError(
                f"Unexpected columns in discovery input (ground-truth or unknown fields "
                f"are not permitted): {unexpected}."
            )

        assert self._quality_monitor is not None
        quality = self._quality_monitor.assess(data)
        if quality.has_failures:
            details = "; ".join(issue.message for issue in quality.issues if issue.severity == "FAIL")
            raise ValueError(f"Telemetry failed data-quality validation: {details}")

    def _select_variables(self) -> tuple[str, ...]:
        """Select variables appropriate for the configured CI test."""
        if self._generic_variables is not None:
            if self.config.ci_test == "fisherz":
                return tuple(
                    name for name in self._generic_variables
                    if self._generic_variable_types[name] == "continuous"
                )
            return self._generic_variables
        if self.config.ci_test == "fisherz":
            return CONTINUOUS_DISCOVERY_COLUMNS
        return DISCOVERY_COLUMNS

    def _subsample(self, data: pd.DataFrame) -> tuple[pd.DataFrame, bool]:
        """Deterministically subsample rows without replacement when exceeding max_samples."""
        if len(data) <= self.config.max_samples:
            return data, False
        rng = np.random.default_rng(self.config.seed)
        chosen = np.sort(
            rng.choice(len(data), size=self.config.max_samples, replace=False)
        )
        return data.iloc[chosen], True

    def _build_assumptions_and_limitations(
        self, variables: tuple[str, ...], subsampled: bool
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        assumptions: list[str] = []
        if self._generic_variables is not None:
            if self.config.algorithm == "fci":
                assumptions.append(
                    "FCI/KCI does not assume causal sufficiency; its PAG can represent latent confounding and uncertain orientations."
                )
            else:
                assumptions.append(
                    "PC/Fisher-Z assumes causal sufficiency (no unmeasured confounders)."
                )
            if self.config.ci_test == "fisherz":
                assumptions.append(
                    "Fisher-Z is used only for declared continuous variables and assumes linear-Gaussian conditional independence tests."
                )
            else:
                assumptions.append(
                    "KCI receives declared numeric values; binary variables are encoded as 0/1 and do not use a dedicated categorical kernel."
                )
            limitations: list[str] = [
                "Generic discovery uses only the explicitly selected, discovery-eligible variables; variable roles do not orient edges.",
                "KCI with binary variables uses numeric encoding; calibration may be limited, especially for rare outcomes.",
                "Integer/count and categorical variables are not supported by this generic discovery path.",
                "Temporal dependence, regime homogeneity, sample sufficiency for causal conclusions, and real-world validity are not established by this discovery run.",
                "Discovered endpoint marks represent graph structure under the selected algorithm's assumptions, not verified physical mechanisms.",
            ]
            if subsampled:
                limitations.append(
                    f"Input was subsampled to {self.config.max_samples} rows via {self.config.subsampling_strategy}."
                )
            return tuple(assumptions), tuple(limitations)

        if self.config.algorithm == "fci":
            assumptions.append(
                "No causal sufficiency assumed; PAG permits latent confounding and uncertain orientations."
            )
        else:
            assumptions.append(
                "PC comparison baseline assumes causal sufficiency (no unmeasured confounders)."
            )
        if self.config.ci_test == "fisherz":
            assumptions.append(
                "Fisher-Z assumes linear-Gaussian relationships; binary 'failure' is excluded."
            )
        else:
            assumptions.append(
                "KCI is non-parametric over continuous/numeric variables; binary 'failure' is encoded as numeric 0/1."
            )
        if self.config.enforce_setpoint_tiers:
            assumptions.append(
                "Background knowledge forbids incoming edges into machine_load_setpoint and coolant_setpoint."
            )

        limitations: list[str] = [
            "Temporal dependence may remain because multiple sampled rows can belong to the same coolant-setpoint plateau.",
            "Finite-sample conditional independence tests are subject to Type I/II errors.",
            "Regime homogeneity of the selected rows is not validated by discovery; selecting a row window does not establish regime stability.",
            "Supplied boundary positions are external evidence only; their absence does not prove regime homogeneity or rule out a causal mechanism change.",
            "No automatic regime detection or regime splitting is performed by discovery.",
            "Discovered edges represent ancestral/PAG relationships under assumptions, not verified industrial physical mechanisms.",
        ]
        if "failure" in variables and self.config.ci_test == "kci":
            limitations.append(
                "Binary 'failure' (0/1) is processed through KCI's default numeric kernel rather than a dedicated categorical kernel, which may lose calibration when failure events are rare."
            )
        if self.config.ci_test == "fisherz":
            limitations.append(
                "Reduced variable set: binary 'failure' was excluded for Fisher-Z linear-Gaussian comparison."
            )
        if subsampled:
            limitations.append(
                f"Input was subsampled to {self.config.max_samples} rows via {self.config.subsampling_strategy}."
            )
        return tuple(assumptions), tuple(limitations)

    def discover(
        self,
        data: pd.DataFrame,
        regime_label: str | None = None,
        *,
        start_row: int | None = None,
        end_row: int | None = None,
        known_boundary_positions: Sequence[int] | None = None,
    ) -> DiscoveryReport:
        """Run causal discovery on validated observable telemetry.

        ``start_row`` and ``end_row`` select a half-open positional window from
        the source DataFrame. When omitted, discovery uses the full DataFrame.
        ``known_boundary_positions`` optionally supplies authorized boundary
        positions; discovery never infers them from simulator ground truth.

        Note: When ``enforce_setpoint_tiers=True``, ``causal-learn`` 0.1.4.8 may
        print background-knowledge orientation messages directly to stdout.
        """
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")

        n_rows_input = int(len(data))
        window_start, window_end = normalize_row_window(
            n_rows_input, start_row=start_row, end_row=end_row
        )
        boundary_evidence = assess_row_window_boundaries(
            n_rows_input,
            start_row=window_start,
            end_row=window_end,
            boundary_positions=known_boundary_positions,
        )
        window_data = data.iloc[window_start:window_end]
        self._validate_input(window_data)
        source_dataset_fingerprint = compute_dataset_fingerprint(data)

        window_index = window_data.index
        window_timestamp_start: str | None = None
        window_timestamp_end: str | None = None
        if (
            isinstance(window_index, pd.DatetimeIndex)
            and window_index.is_monotonic_increasing
            and not window_index.hasnans
        ):
            window_timestamp_start = window_index[0].isoformat()
            window_timestamp_end = window_index[-1].isoformat()

        window_metadata = {
            "n_rows_window": int(len(window_data)),
            "window_start_row": window_start,
            "window_end_row": window_end,
            "window_timestamp_start": window_timestamp_start,
            "window_timestamp_end": window_timestamp_end,
            "boundary_evidence": boundary_evidence,
            "source_dataset_fingerprint": source_dataset_fingerprint,
        }

        variables = self._select_variables()
        sampled_df, subsampled = self._subsample(window_data)
        n_rows_used = int(len(sampled_df))

        assumptions, limitations = self._build_assumptions_and_limitations(
            variables, subsampled
        )

        # Require sufficient observations for conditioning sets
        min_required = max(len(variables) + 2, 20)
        if n_rows_used < min_required:
            return DiscoveryReport(
                status="INSUFFICIENT_DATA",
                algorithm=self.config.algorithm,
                ci_test=self.config.ci_test,
                alpha=self.config.alpha,
                n_rows_input=n_rows_input,
                n_rows_used=n_rows_used,
                **window_metadata,
                variables=variables,
                edges=(),
                sampling_strategy=self.config.subsampling_strategy,
                subsampled=subsampled,
                regime_label=regime_label,
                enforce_setpoint_tiers=self.config.enforce_setpoint_tiers,
                assumptions=assumptions,
                limitations=limitations,
                reason=f"Insufficient observations ({n_rows_used} < {min_required}).",
            )

        binary_variables = (
            [name for name in variables if self._generic_variable_types[name] == "binary"]
            if self._generic_variable_types is not None
            else (["failure"] if "failure" in variables else [])
        )
        for binary_variable in binary_variables:
            binary_vals = sampled_df[binary_variable].to_numpy(dtype=np.int64, copy=False)
            n_pos = int(np.sum(binary_vals == 1))
            n_neg = int(np.sum(binary_vals == 0))
            if n_pos < self.config.min_failure_events or n_neg < self.config.min_failure_events:
                balance_reason = (
                    f"Insufficient failure class balance for KCI: positive={n_pos}, "
                    f"negative={n_neg}, required>={self.config.min_failure_events}."
                    if self._generic_variable_types is None
                    else (
                        f"Insufficient binary class balance for {binary_variable!r} in KCI: "
                        f"positive={n_pos}, negative={n_neg}, "
                        f"required>={self.config.min_failure_events}."
                    )
                )
                return DiscoveryReport(
                    status="INSUFFICIENT_DATA",
                    algorithm=self.config.algorithm,
                    ci_test=self.config.ci_test,
                    alpha=self.config.alpha,
                    n_rows_input=n_rows_input,
                    n_rows_used=n_rows_used,
                    **window_metadata,
                    variables=variables,
                    edges=(),
                    sampling_strategy=self.config.subsampling_strategy,
                    subsampled=subsampled,
                    regime_label=regime_label,
                    enforce_setpoint_tiers=self.config.enforce_setpoint_tiers,
                    assumptions=assumptions,
                    limitations=limitations,
                    reason=balance_reason,
                )

        matrix = sampled_df.loc[:, list(variables)].to_numpy(dtype=np.float64, copy=True)
        node_names = list(variables)
        bk = (
            _build_setpoint_background_knowledge(variables)
            if self.config.enforce_setpoint_tiers
            else None
        )

        if self.config.algorithm == "fci":
            _, raw_edges = fci(
                matrix,
                independence_test_method=self.config.ci_test,
                alpha=self.config.alpha,
                background_knowledge=bk,
                verbose=False,
                show_progress=False,
                node_names=node_names,
            )
        else:
            cg = pc(
                matrix,
                alpha=self.config.alpha,
                indep_test=self.config.ci_test,
                background_knowledge=bk,
                verbose=False,
                show_progress=False,
                node_names=node_names,
            )
            raw_edges = cg.G.get_graph_edges()

        mapped_edges = tuple(
            sorted(
                (map_causal_learn_edge(edge) for edge in raw_edges),
                key=lambda item: (item.source, item.target, item.notation),
            )
        )

        return DiscoveryReport(
            status="SUCCESS",
            algorithm=self.config.algorithm,
            ci_test=self.config.ci_test,
            alpha=self.config.alpha,
            n_rows_input=n_rows_input,
            n_rows_used=n_rows_used,
            **window_metadata,
            variables=variables,
            edges=mapped_edges,
            sampling_strategy=self.config.subsampling_strategy,
            subsampled=subsampled,
            regime_label=regime_label,
            enforce_setpoint_tiers=self.config.enforce_setpoint_tiers,
            assumptions=assumptions,
            limitations=limitations,
            reason=None,
        )
