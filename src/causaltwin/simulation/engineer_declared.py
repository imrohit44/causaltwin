"""Conditional model predictions using an explicit engineer-declared DAG."""

from __future__ import annotations

from collections import deque
import math
from numbers import Real
from typing import Any

import numpy as np
import pandas as pd

from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.engineer_graph import EngineerDeclaredDAG
from causaltwin.engineer_graph_validation import (
    CompatibilityReport,
    validate_registered_engineer_dag,
)
from causaltwin.mcp.session import SessionRegistry
from causaltwin.monitoring.regime_monitor import RegimeMonitor, RegimeMonitorConfig
from causaltwin.simulation._mechanisms import (
    _FittedMechanism,
    _MechanismFitError,
    _fit_binary,
    _fit_continuous,
)
from causaltwin.simulation.conditional_prediction import (
    ConditionalPredictionReport,
    MechanismDiagnostic,
    PredictionReason,
)
from causaltwin.specification import DatasetSpecification

_MIN_REGIME_WINDOW_ROWS = 30


def _topological_order(
    variables: tuple[str, ...], parents: dict[str, tuple[str, ...]]
) -> tuple[str, ...] | None:
    """Return a deterministic topological order, or None for malformed/cyclic input."""
    variable_set = set(variables)
    if len(variable_set) != len(variables) or set(parents) != variable_set:
        return None
    indegree = {variable: len(parents[variable]) for variable in variables}
    children: dict[str, list[str]] = {variable: [] for variable in variables}
    for child, parent_names in parents.items():
        if len(set(parent_names)) != len(parent_names) or any(parent not in variable_set for parent in parent_names):
            return None
        for parent in parent_names:
            children[parent].append(child)
    ready = deque(sorted(variable for variable in variables if indegree[variable] == 0))
    order: list[str] = []
    while ready:
        node = ready.popleft()
        order.append(node)
        for child in sorted(children[node]):
            indegree[child] -= 1
            if indegree[child] == 0:
                ready.append(child)
    return tuple(order) if len(order) == len(variables) else None


def _reason_from_issue(issue) -> PredictionReason:
    return PredictionReason(
        code=issue.code,
        message=issue.message,
        variable=issue.variable,
        details=dict(issue.details),
    )


def _compatibility_status(report: CompatibilityReport) -> str:
    unsupported_codes = {
        "invalid_graph", "invalid_registry", "invalid_specification",
        "invalid_dataset_id", "specification_id_mismatch", "specification_version_mismatch",
        "variable_not_in_specification", "variable_missing_from_data", "duplicate_data_column",
        "variable_not_observed", "variable_ignored", "variable_not_discovery_eligible",
        "variable_not_estimation_eligible", "unsupported_variable_type", "variable_not_numeric",
        "treatment_not_in_graph", "treatment_not_in_specification", "treatment_role_missing",
        "treatment_not_estimation_eligible", "treatment_not_intervention_eligible",
        "outcome_not_in_graph", "outcome_not_in_specification", "outcome_role_missing",
        "outcome_not_estimation_eligible",
    }
    return "UNSUPPORTED" if any(issue.code in unsupported_codes for issue in report.issues) else "ABSTAINED"


class EngineerDeclaredDAGSimulationProvider:
    """Generate paired predictions conditional on a declared DAG and fitted data."""

    def __init__(self, *, seed: int = 42) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        self.seed = seed

    def _report(
        self,
        graph: EngineerDeclaredDAG,
        *,
        status: str,
        treatment: str,
        outcome: str,
        baseline_value: float | None,
        target_value: float | None,
        reasons: tuple[PredictionReason, ...] = (),
        row_count: int | None = None,
        mechanisms: tuple[MechanismDiagnostic, ...] = (),
        baseline_outcome: dict[str, Any] | None = None,
        target_outcome: dict[str, Any] | None = None,
        paired_difference: float | None = None,
        model_assumptions: tuple[str, ...] = (),
        limitations: tuple[str, ...] = (),
    ) -> ConditionalPredictionReport:
        return ConditionalPredictionReport(
            status=status,  # type: ignore[arg-type]
            dataset_id=graph.dataset_id,
            dataset_fingerprint=graph.dataset_fingerprint,
            specification_id=graph.specification_identifier,
            specification_version=graph.specification_version,
            engineer_graph_id=graph.graph_id,
            engineer_graph_version=graph.version,
            engineer_graph_fingerprint=graph.fingerprint,
            treatment=treatment,
            outcome=outcome,
            baseline_value=baseline_value,
            target_value=target_value,
            row_window=(0, row_count) if row_count is not None and row_count > 0 else None,
            row_count=row_count if row_count is not None and row_count > 0 else None,
            reasons=reasons,
            mechanism_diagnostics=mechanisms,
            baseline_outcome=baseline_outcome,
            target_outcome=target_outcome,
            paired_difference=paired_difference,
            engineer_assumptions=graph.assumptions,
            model_assumptions=model_assumptions,
            limitations=limitations,
        )

    @staticmethod
    def _time_order_check(data: pd.DataFrame, specification: DatasetSpecification) -> str | None:
        time = specification.time
        if time is None:
            return "An ordered time specification is required to assess within-dataset regime stability."
        if time.ordering_policy == "unordered":
            return "DatasetSpec declares unordered observations; temporal regime stability cannot be assessed."
        if time.timestamp_column is not None:
            if time.timestamp_column not in data.columns:
                return f"Declared timestamp column {time.timestamp_column!r} is missing."
            values = data[time.timestamp_column]
            if not pd.api.types.is_datetime64_any_dtype(values.dtype):
                return "Declared timestamp values must already be parsed as datetimes; timestamps are not coerced here."
            if values.isna().any():
                return "Declared timestamp column contains missing values."
            if time.timezone is not None and values.dt.tz is None:
                return "Declared timezone is present but timestamps are timezone-naive."
            if not values.is_monotonic_increasing:
                return "Rows are not in monotonic timestamp order."
            if time.duplicate_timestamp_policy == "reject" and values.duplicated().any():
                return "Duplicate timestamps violate the declared duplicate policy."
        elif time.use_index:
            if not data.index.is_monotonic_increasing:
                return "Rows are not in monotonic index order."
            if time.duplicate_timestamp_policy == "reject" and not data.index.is_unique:
                return "Duplicate index values violate the declared duplicate policy."
        else:
            return "DatasetSpec does not provide an ordered timestamp column or index."
        return None

    @staticmethod
    def _summary(values: np.ndarray) -> dict[str, Any]:
        return {
            "mean": float(np.mean(values)),
            "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "n_simulations": int(len(values)),
            "interpretation": "Mean of model-generated outcomes conditional on the declared graph and fitted mechanisms.",
        }

    def simulate(
        self,
        graph: EngineerDeclaredDAG,
        registry: SessionRegistry,
        *,
        treatment: str,
        outcome: str,
        target_value: float,
        baseline_value: float,
        single_regime_confirmed: bool = False,
        temporal_continuity_confirmed: bool = False,
    ) -> ConditionalPredictionReport:
        if not isinstance(graph, EngineerDeclaredDAG):
            raise TypeError("graph must be an EngineerDeclaredDAG.")
        if not isinstance(registry, SessionRegistry):
            raise TypeError("registry must be a SessionRegistry.")

        # Revalidate on every call; a prior successful check is never authorization.
        compatibility = validate_registered_engineer_dag(
            graph, registry, treatment=treatment, outcome=outcome
        )
        baseline = self._finite_input(baseline_value)
        target = self._finite_input(target_value)
        if not compatibility.compatible:
            return self._report(
                graph, status=_compatibility_status(compatibility), treatment=treatment,
                outcome=outcome, baseline_value=baseline, target_value=target,
                reasons=tuple(_reason_from_issue(issue) for issue in compatibility.issues),
            )

        try:
            data = registry.get_dataset(graph.dataset_id)
            specification = registry.get_dataset_specification(graph.dataset_id)
            registered_fingerprint = registry.get_dataset_fingerprint(graph.dataset_id)
        except Exception as exc:
            return self._report(
                graph, status="ABSTAINED", treatment=treatment, outcome=outcome,
                baseline_value=baseline, target_value=target,
                reasons=(PredictionReason("dataset_unavailable", "Registered dataset state could not be reloaded immediately before simulation.", details={"error_type": type(exc).__name__}),),
            )
        if (
            specification is None
            or specification.identifier != graph.specification_identifier
            or specification.version != graph.specification_version
            or registered_fingerprint != compute_dataset_fingerprint(data)
            or registered_fingerprint != graph.dataset_fingerprint
        ):
            return self._report(
                graph, status="ABSTAINED", treatment=treatment, outcome=outcome,
                baseline_value=baseline, target_value=target, row_count=len(data),
                reasons=(PredictionReason("dataset_lineage_changed", "Dataset lineage changed after compatibility validation; no prediction was produced."),),
            )

        def abstain(code: str, message: str, *, status: str = "ABSTAINED", variable: str | None = None, details: dict[str, Any] | None = None, row_count: int | None = len(data)):
            return self._report(
                graph, status=status, treatment=treatment, outcome=outcome,
                baseline_value=baseline, target_value=target,
                reasons=(PredictionReason(code, message, variable, details or {}),),
                row_count=row_count,
            )

        if baseline is None or target is None:
            return abstain("invalid_intervention_value", "Baseline and target values must be finite numbers.")
        if not isinstance(single_regime_confirmed, bool) or not single_regime_confirmed:
            return abstain("single_regime_not_confirmed", "Explicit confirmation of one consistent operating regime is required; confirmation is an assumption, not evidence of stationarity.")

        time_problem = self._time_order_check(data, specification)
        if time_problem:
            return abstain("regime_assessment_unavailable", time_problem, status="UNSUPPORTED")
        if not isinstance(temporal_continuity_confirmed, bool) or not temporal_continuity_confirmed:
            return abstain("temporal_continuity_not_confirmed", "Explicit temporal-continuity confirmation is required for this ordered dataset; confirmation does not prove continuity.")

        variables = graph.variables
        parent_lists: dict[str, list[str]] = {name: [] for name in variables}
        for edge in graph.edges:
            if edge.source not in parent_lists or edge.target not in parent_lists or edge.source == edge.target:
                return abstain("invalid_graph_edge", "Declared edge endpoint is not in the graph variable set.", status="UNSUPPORTED")
            parent_lists[edge.target].append(edge.source)
        parents = {name: tuple(sorted(items)) for name, items in parent_lists.items()}
        order = _topological_order(variables, parents)
        if order is None:
            return abstain("cyclic_or_invalid_graph", "Declared graph failed independent acyclicity validation.", status="UNSUPPORTED")

        ancestors = {outcome}
        pending = [outcome]
        while pending:
            child = pending.pop()
            for parent in parents[child]:
                if parent not in ancestors:
                    ancestors.add(parent)
                    pending.append(parent)
        if treatment not in ancestors:
            return abstain("no_declared_treatment_path", "The engineer-declared graph has no directed path from treatment to outcome; no downstream prediction was produced.", status="UNSUPPORTED")
        model_variables = tuple(name for name in order if name in ancestors)
        model_parents = {name: parents[name] for name in model_variables}
        rows = len(data)
        if rows < 2 * _MIN_REGIME_WINDOW_ROWS:
            return abstain(
                "insufficient_rows_for_regime_check",
                "At least 60 ordered rows are required to compare two 30-row windows. This is a monitor implementation guard, not a universal sufficiency threshold.",
                details={"row_count": rows, "minimum_rows": 60},
            )

        half = rows // 2
        monitored = data.loc[:, list(variables)]
        regime = RegimeMonitor(RegimeMonitorConfig(columns=variables, min_observations=_MIN_REGIME_WINDOW_ROWS)).assess(
            monitored.iloc[:half], monitored.iloc[half:]
        )
        if regime.status == "INSUFFICIENT_DATA":
            return abstain("regime_monitor_insufficient_data", "The existing heuristic regime monitor could not assess both halves of the ordered dataset.", details={"regime_status": regime.status, "n_reference_rows": regime.n_reference_rows, "n_current_rows": regime.n_current_rows})
        if regime.status != "STABLE":
            return abstain("regime_change_detected", "The existing heuristic monitor detected distribution or relationship changes between the dataset halves.", details={"regime_status": regime.status, "affected_variables": list(regime.affected_variables)})

        declared = specification.variable_map
        treatment_spec = declared[treatment]
        if treatment_spec.data_type not in {"continuous", "binary"}:
            return abstain("unsupported_treatment_type", "Treatment mechanism type is not supported.", status="UNSUPPORTED", variable=treatment)
        for value, label in ((baseline, "baseline_value"), (target, "target_value")):
            constraints = treatment_spec.validation
            if constraints is not None:
                if constraints.minimum is not None and value < constraints.minimum:
                    return abstain("below_declared_bound", f"{label} is below the declared minimum.", status="UNSUPPORTED", variable=treatment, details={"minimum": constraints.minimum})
                if constraints.maximum is not None and value > constraints.maximum:
                    return abstain("above_declared_bound", f"{label} exceeds the declared maximum.", status="UNSUPPORTED", variable=treatment, details={"maximum": constraints.maximum})
                if constraints.allowed_values is not None and value not in constraints.allowed_values:
                    return abstain("outside_declared_values", f"{label} is outside declared allowed_values.", status="UNSUPPORTED", variable=treatment)
        treatment_values = data[treatment].to_numpy(dtype=np.float64, copy=False)
        observed_min, observed_max = float(np.min(treatment_values)), float(np.max(treatment_values))
        if baseline < observed_min or baseline > observed_max or target < observed_min or target > observed_max:
            return abstain("outside_observed_support", "Baseline and target must remain within observed treatment support; this check does not prove positivity.", details={"observed_min": observed_min, "observed_max": observed_max})
        if treatment_spec.data_type == "binary" and (baseline not in (0.0, 1.0) or target not in (0.0, 1.0)):
            return abstain("invalid_binary_intervention", "Binary treatments accept only 0 or 1.", status="UNSUPPORTED", variable=treatment)

        mechanisms: dict[str, _FittedMechanism] = {}
        try:
            for name in model_variables:
                variable_spec = declared[name]
                mechanism_parents = model_parents[name]
                if variable_spec.data_type == "continuous":
                    mechanisms[name] = _fit_continuous(data, variable_spec, mechanism_parents)
                elif variable_spec.data_type == "binary":
                    mechanisms[name] = _fit_binary(data, variable_spec, mechanism_parents)
                else:
                    return abstain("unsupported_mechanism_type", "Only continuous and binary mechanisms are supported.", status="UNSUPPORTED", variable=name)
        except (_MechanismFitError, np.linalg.LinAlgError, ValueError, FloatingPointError) as exc:
            return abstain("mechanism_fit_failed", str(exc), variable=None)

        rng = np.random.default_rng(self.seed)
        innovations: dict[str, np.ndarray] = {}
        for name in model_variables:
            mechanism = mechanisms[name]
            if mechanism.data_type == "continuous" and mechanism.parents:
                if mechanism.residuals is None or len(mechanism.residuals) == 0:
                    return abstain("mechanism_residuals_unavailable", "A fitted continuous mechanism has no residuals for paired simulation.", variable=name)
                innovations[name] = rng.integers(0, len(mechanism.residuals), size=rows)
            elif mechanism.data_type == "binary" and mechanism.parents:
                innovations[name] = rng.random(rows)

        def run_world(intervention: float) -> dict[str, np.ndarray]:
            values: dict[str, np.ndarray] = {}
            for name in model_variables:
                if name == treatment:
                    values[name] = np.full(rows, intervention, dtype=np.float64)
                    continue
                mechanism = mechanisms[name]
                if not mechanism.parents:
                    values[name] = data[name].to_numpy(dtype=np.float64, copy=True)
                    continue
                matrix = np.column_stack(
                    [np.ones(rows, dtype=np.float64)] + [values[parent] for parent in mechanism.parents]
                )
                linear_predictor = matrix @ np.asarray(mechanism.coefficients)
                if mechanism.data_type == "continuous":
                    values[name] = linear_predictor + mechanism.residuals[innovations[name]]
                else:
                    probabilities = 1.0 / (1.0 + np.exp(-np.clip(linear_predictor, -30.0, 30.0)))
                    values[name] = (innovations[name] < probabilities).astype(np.float64)
            return values

        try:
            baseline_outcomes = run_world(baseline)[outcome]
            target_outcomes = run_world(target)[outcome]
            difference = target_outcomes - baseline_outcomes
            if not (np.isfinite(baseline_outcomes).all() and np.isfinite(target_outcomes).all() and np.isfinite(difference).all()):
                return abstain("non_finite_prediction", "Simulation produced non-finite outcomes; no numeric prediction was returned.")
        except (KeyError, ValueError, FloatingPointError, np.linalg.LinAlgError) as exc:
            return abstain("simulation_failed", "Paired model propagation failed; no numeric prediction was returned.", details={"error_type": type(exc).__name__})

        diagnostics = tuple(
            MechanismDiagnostic(name, mechanisms[name].data_type, mechanisms[name].method, mechanisms[name].diagnostics or {})
            for name in model_variables
        )
        return self._report(
            graph, status="CONDITIONALLY_PREDICTED", treatment=treatment, outcome=outcome,
            baseline_value=baseline, target_value=target, row_count=rows,
            mechanisms=diagnostics,
            baseline_outcome=self._summary(baseline_outcomes),
            target_outcome=self._summary(target_outcomes),
            paired_difference=float(np.mean(difference)),
            model_assumptions=(
                "Predictions are conditional on the engineer-declared directed graph; edge directions are assumptions, not discovery or formal identification results.",
                "Mechanisms are fitted from the registered observational data using additive OLS for continuous variables and logistic IRLS for binary variables.",
                "Continuous residuals are centered and resampled; homoscedastic independent innovations are assumed.",
                "Baseline and target worlds use common random numbers for paired comparison.",
                "A stable result from the existing heuristic split-window regime monitor and explicit user confirmations do not prove stationarity.",
            ),
            limitations=(
                "No real intervention was executed; this is not a verified real-world causal effect.",
                "Graph and mechanism-parameter uncertainty are not quantified.",
                "Residual and Bernoulli simulation spread is not a confidence interval.",
                "The regime monitor is heuristic and compares the first and second halves of the ordered dataset; it cannot establish future regime stability.",
                "Observed treatment support is a basic range check and does not establish positivity or eliminate confounding.",
            ),
        )

    @staticmethod
    def _finite_input(value: object) -> float | None:
        if isinstance(value, bool) or not isinstance(value, Real):
            return None
        result = float(value)
        return result if math.isfinite(result) else None
