"""Conservative model-based intervention simulation for supported numeric DAGs.

This provider fits local mechanisms from observational measurements. It does not
execute interventions and does not establish that fitted mechanisms are causal
outside the stated graph, measurement, and no-unmeasured-confounding assumptions.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass
import math
from typing import Any, Literal, Protocol

import numpy as np
import pandas as pd

from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.discovery.models import DiscoveryReport
from causaltwin.scm.builder import SCMBuilder
from causaltwin.scm.estimator import CausalEffectEstimator, CausalEffectEstimate
from causaltwin.scm.identifier import InterventionIdentifier, InterventionIdentificationResult
from causaltwin.scm.models import PartialSCM, _resolve_discovery_window
from causaltwin.specification import DatasetSpecification, VariableSpecification

SimulationStatus = Literal["SIMULATED", "UNSUPPORTED", "ABSTAINED"]


class SimulationProvider(Protocol):
    """Interface for providers that simulate interventions in a fitted model."""

    def simulate(
        self,
        data: pd.DataFrame,
        discovery_report: DiscoveryReport,
        specification: DatasetSpecification,
        *,
        treatment: str,
        outcome: str,
        target_value: float,
        baseline_value: float,
        single_regime_confirmed: bool,
        temporal_continuity_confirmed: bool,
        dataset_version: str | None = None,
    ) -> "ModelBasedSimulationReport": ...


@dataclass(frozen=True)
class ModelBasedSimulationReport:
    """Strictly serializable result of a fitted structural-mechanism simulation."""

    status: SimulationStatus
    treatment: str
    outcome: str
    target_value: float
    baseline_value: float
    reasons: tuple[str, ...]
    baseline_outcome: Mapping[str, Any] | None = None
    intervention_outcome: Mapping[str, Any] | None = None
    estimated_difference: float | None = None
    paired_difference_distribution: Mapping[str, Any] | None = None
    uncertainty: Mapping[str, Any] | None = None
    mechanisms: tuple[Mapping[str, Any], ...] = ()
    graph_provenance: Mapping[str, Any] | None = None
    identification: Mapping[str, Any] | None = None
    support_gate: Mapping[str, Any] | None = None
    simulation_metadata: Mapping[str, Any] | None = None
    assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    actual_intervention_executed: bool = False
    partial_scm: PartialSCM | None = None
    identification_result: InterventionIdentificationResult | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "treatment": self.treatment,
            "outcome": self.outcome,
            "target_value": self.target_value,
            "baseline_value": self.baseline_value,
            "reasons": list(self.reasons),
            "baseline_outcome": dict(self.baseline_outcome) if self.baseline_outcome is not None else None,
            "intervention_outcome": dict(self.intervention_outcome) if self.intervention_outcome is not None else None,
            "estimated_difference": self.estimated_difference,
            "paired_difference_distribution": dict(self.paired_difference_distribution) if self.paired_difference_distribution is not None else None,
            "uncertainty": dict(self.uncertainty) if self.uncertainty is not None else None,
            "mechanisms": [dict(item) for item in self.mechanisms],
            "graph_provenance": dict(self.graph_provenance) if self.graph_provenance is not None else None,
            "identification": dict(self.identification) if self.identification is not None else None,
            "support_gate": dict(self.support_gate) if self.support_gate is not None else None,
            "simulation_metadata": dict(self.simulation_metadata) if self.simulation_metadata is not None else None,
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "actual_intervention_executed": self.actual_intervention_executed,
        }


@dataclass(frozen=True)
class _FittedMechanism:
    variable: str
    data_type: str
    parents: tuple[str, ...]
    method: str
    coefficients: tuple[float, ...] = ()
    residuals: np.ndarray | None = None
    diagnostics: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        names = ("intercept",) + self.parents
        return {
            "variable": self.variable,
            "data_type": self.data_type,
            "parents": list(self.parents),
            "method": self.method,
            "coefficients": dict(zip(names, self.coefficients, strict=True)) if self.coefficients else {},
            "diagnostics": dict(self.diagnostics or {}),
            "noise_assumption": (
                "Centered empirical residual resampling; homoscedastic and independent innovations are assumed."
                if self.data_type == "continuous" and self.parents
                else "Bernoulli draws from fitted logistic probabilities."
                if self.data_type == "binary" and self.parents
                else "Observed empirical root distribution; no causal parent mechanism was fitted."
            ),
        }


class _MechanismFitError(ValueError):
    pass


def _design(data: pd.DataFrame, parents: tuple[str, ...]) -> np.ndarray:
    if not parents:
        return np.ones((len(data), 1), dtype=np.float64)
    return np.column_stack(
        [np.ones(len(data), dtype=np.float64)]
        + [data[parent].to_numpy(dtype=np.float64, copy=False) for parent in parents]
    )


def _fit_continuous(
    data: pd.DataFrame, variable: VariableSpecification, parents: tuple[str, ...]
) -> _FittedMechanism:
    target = data[variable.identifier].to_numpy(dtype=np.float64, copy=False)
    if not parents:
        return _FittedMechanism(
            variable=variable.identifier,
            data_type="continuous",
            parents=(),
            method="empirical_root_distribution",
            diagnostics={
                "n_rows": int(len(target)),
                "mean": float(np.mean(target)),
                "std": float(np.std(target, ddof=1)) if len(target) > 1 else 0.0,
            },
        )
    matrix = _design(data, parents)
    rank = int(np.linalg.matrix_rank(matrix))
    if rank < matrix.shape[1]:
        raise _MechanismFitError(
            f"Continuous mechanism for {variable.identifier!r} is rank-deficient (rank {rank}/{matrix.shape[1]})."
        )
    coefficients, _, _, _ = np.linalg.lstsq(matrix, target, rcond=None)
    residuals = target - matrix @ coefficients
    if not np.isfinite(coefficients).all() or not np.isfinite(residuals).all():
        raise _MechanismFitError(f"Continuous mechanism for {variable.identifier!r} produced non-finite fit values.")
    residuals = residuals - float(np.mean(residuals))
    condition = float(np.linalg.cond(matrix))
    if not math.isfinite(condition) or condition > 1e8:
        raise _MechanismFitError(
            f"Continuous mechanism for {variable.identifier!r} is ill-conditioned (condition number {condition:.3g})."
        )
    return _FittedMechanism(
        variable=variable.identifier,
        data_type="continuous",
        parents=parents,
        method="additive_ols_with_empirical_residual_resampling" if parents else "empirical_root_distribution",
        coefficients=tuple(float(value) for value in coefficients),
        residuals=residuals,
        diagnostics={
            "n_rows": int(len(target)),
            "design_rank": rank,
            "design_columns": int(matrix.shape[1]),
            "condition_number": condition,
            "residual_std": float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0,
        },
    )


def _fit_binary(
    data: pd.DataFrame, variable: VariableSpecification, parents: tuple[str, ...]
) -> _FittedMechanism:
    target = data[variable.identifier].to_numpy(dtype=np.float64, copy=False)
    positives = int(np.sum(target == 1.0))
    negatives = int(np.sum(target == 0.0))
    if not parents:
        return _FittedMechanism(
            variable=variable.identifier,
            data_type="binary",
            parents=(),
            method="empirical_root_distribution",
            diagnostics={
                "n_rows": int(len(target)),
                "n_positive": positives,
                "n_negative": negatives,
                "prevalence": float(np.mean(target)),
            },
        )
    min_events = max(15, 10 * (len(parents) + 2))
    if positives < min_events or negatives < min_events:
        raise _MechanismFitError(
            f"Binary mechanism for {variable.identifier!r} has insufficient events: positive={positives}, negative={negatives}, required>={min_events}."
        )
    matrix = _design(data, parents)
    rank = int(np.linalg.matrix_rank(matrix))
    if rank < matrix.shape[1]:
        raise _MechanismFitError(
            f"Binary mechanism for {variable.identifier!r} is rank-deficient (rank {rank}/{matrix.shape[1]})."
        )
    beta = np.zeros(matrix.shape[1], dtype=np.float64)
    penalty = np.eye(matrix.shape[1], dtype=np.float64) * 1e-6
    penalty[0, 0] = 0.0
    converged = False
    max_iter = 100
    for iteration in range(1, max_iter + 1):
        eta = np.clip(matrix @ beta, -30.0, 30.0)
        probabilities = 1.0 / (1.0 + np.exp(-eta))
        weights = np.maximum(probabilities * (1.0 - probabilities), 1e-8)
        hessian = matrix.T @ (weights[:, None] * matrix) + penalty
        gradient = matrix.T @ (target - probabilities) - penalty @ beta
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as exc:
            raise _MechanismFitError(f"Binary mechanism for {variable.identifier!r} has a singular IRLS update.") from exc
        beta += step
        if not np.isfinite(beta).all() or float(np.linalg.norm(beta)) > 25.0:
            raise _MechanismFitError(f"Binary mechanism for {variable.identifier!r} exceeded the coefficient norm limit.")
        if float(np.max(np.abs(step))) < 1e-6:
            converged = True
            break
    if not converged:
        raise _MechanismFitError(f"Binary mechanism for {variable.identifier!r} did not converge in {max_iter} IRLS iterations.")
    condition = float(np.linalg.cond(matrix))
    if not math.isfinite(condition) or condition > 1e8:
        raise _MechanismFitError(
            f"Binary mechanism for {variable.identifier!r} is ill-conditioned (condition number {condition:.3g})."
        )
    return _FittedMechanism(
        variable=variable.identifier,
        data_type="binary",
        parents=parents,
        method="logistic_irls_bernoulli" if parents else "empirical_root_distribution",
        coefficients=tuple(float(value) for value in beta),
        diagnostics={
            "n_rows": int(len(target)),
            "n_positive": positives,
            "n_negative": negatives,
            "minimum_events_required": min_events,
            "design_rank": rank,
            "design_columns": int(matrix.shape[1]),
            "condition_number": condition,
            "converged": converged,
            "iterations": iteration,
            "ridge_penalty": 1e-6,
        },
    )


def _topological_order(
    variables: tuple[str, ...], parents: Mapping[str, tuple[str, ...]]
) -> tuple[str, ...] | None:
    indegree = {variable: len(parents[variable]) for variable in variables}
    children: dict[str, list[str]] = {variable: [] for variable in variables}
    for child, parent_names in parents.items():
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


def _summary(values: np.ndarray) -> dict[str, Any]:
    return {
        "n_simulations": int(len(values)),
        "mean": float(np.mean(values)),
        "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        "p05": float(np.quantile(values, 0.05)),
        "median": float(np.median(values)),
        "p95": float(np.quantile(values, 0.95)),
    }


class FittedDAGSimulationProvider:
    """Fit local OLS/logistic mechanisms for a fully directed discovered graph."""

    def __init__(self, *, seed: int = 42) -> None:
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        self.seed = seed

    def _abstain(
        self,
        status: SimulationStatus,
        treatment: str,
        outcome: str,
        target_value: float,
        baseline_value: float,
        reason: str,
        **fields: Any,
    ) -> ModelBasedSimulationReport:
        limitations = fields.pop(
            "limitations",
            ("No simulated outcome was produced because this request did not pass the stated model and evidence gates.",),
        )
        return ModelBasedSimulationReport(
            status=status,
            treatment=treatment,
            outcome=outcome,
            target_value=target_value,
            baseline_value=baseline_value,
            reasons=(reason,),
            limitations=tuple(limitations),
            **fields,
        )

    def simulate(
        self,
        data: pd.DataFrame,
        discovery_report: DiscoveryReport,
        specification: DatasetSpecification,
        *,
        treatment: str,
        outcome: str,
        target_value: float,
        baseline_value: float,
        single_regime_confirmed: bool = False,
        temporal_continuity_confirmed: bool = False,
        dataset_version: str | None = None,
    ) -> ModelBasedSimulationReport:
        """Fit and simulate two model runs, returning explicit abstentions on failed gates."""
        graph_meta = {
            "algorithm": discovery_report.algorithm,
            "ci_test": discovery_report.ci_test,
            "background_knowledge_constraints_enabled": discovery_report.enforce_setpoint_tiers,
            "orientation_provenance": "observational discovery only" if not discovery_report.enforce_setpoint_tiers else "mixed or background-oriented; not accepted",
            "edge_count": len(discovery_report.edges),
        }
        common = {
            "graph_provenance": graph_meta,
            "limitations": (
                "Mechanisms are fitted from observational data; the simulation is not an executed intervention or an intervention study.",
                "Unmeasured confounding, model misspecification, measurement error, and domain shift may invalidate predictions.",
            ),
        }
        if not isinstance(data, pd.DataFrame):
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, "data must be a pandas DataFrame.", **common)
        if discovery_report.status != "SUCCESS":
            return self._abstain("ABSTAINED", treatment, outcome, target_value, baseline_value, discovery_report.reason or "Discovery did not return a usable graph.", **common)
        if discovery_report.enforce_setpoint_tiers:
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, "The report used background-knowledge constraints, but the report cannot attribute individual edge orientations to observational evidence.", **common)
        if discovery_report.algorithm not in {"fci", "pc"}:
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, f"Discovery algorithm {discovery_report.algorithm!r} is unsupported for mechanism fitting.", **common)
        if (
            discovery_report.dataset_specification_identifier != specification.identifier
            or discovery_report.dataset_specification_version != specification.version
            or discovery_report.source_dataset_fingerprint != compute_dataset_fingerprint(data)
        ):
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, "Dataset fingerprint or specification version does not match the discovery report.", **common)
        if not single_regime_confirmed:
            return self._abstain("ABSTAINED", treatment, outcome, target_value, baseline_value, "A single consistent operating regime was not explicitly confirmed.", **common)
        if temporal_continuity_confirmed and not (
            specification.time
            and (specification.time.use_index or specification.time.timestamp_column)
            and specification.time.ordering_policy != "unordered"
        ):
            return self._abstain("ABSTAINED", treatment, outcome, target_value, baseline_value, "Temporal continuity was confirmed but the DatasetSpec does not declare an ordered time axis.", **common)

        variables = tuple(discovery_report.variables)
        declared = specification.variable_map
        if treatment not in declared or outcome not in declared:
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, "Treatment and outcome must be declared by DatasetSpec.", **common)
        treatment_spec = declared[treatment]
        outcome_spec = declared[outcome]
        if "actionable" not in treatment_spec.roles or not treatment_spec.intervention_eligible:
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, f"Treatment {treatment!r} is not explicitly actionable and intervention-eligible.", **common)
        if "outcome" not in outcome_spec.roles:
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, f"Outcome {outcome!r} is not explicitly declared with the outcome role.", **common)
        if treatment not in variables or outcome not in variables:
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, "Treatment and outcome must both appear in the discovered graph.", **common)
        if len(set(variables)) != len(variables) or any(variable not in declared for variable in variables):
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, "The discovery graph contains duplicate or undeclared variables.", **common)
        ineligible_graph_variables = [
            variable
            for variable in variables
            if (
                "observed" not in declared[variable].roles
                or "ignored" in declared[variable].roles
                or not declared[variable].discovery_eligible
                or not declared[variable].estimation_eligible
            )
        ]
        if ineligible_graph_variables:
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, f"Every modeled graph variable must be observed, discovery-eligible, and estimation-eligible: {ineligible_graph_variables}.", **common)
        unsupported = [
            {"identifier": variable, "data_type": declared[variable].data_type}
            for variable in variables
            if declared[variable].data_type not in {"continuous", "binary"}
        ]
        if unsupported:
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, f"Categorical and integer/count mechanisms are unsupported: {unsupported}.", **common)
        if not treatment_spec.estimation_eligible or not outcome_spec.estimation_eligible:
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, "Treatment and outcome must both be marked estimation_eligible.", **common)
        if isinstance(target_value, bool) or isinstance(baseline_value, bool) or not math.isfinite(float(target_value)) or not math.isfinite(float(baseline_value)):
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, "Treatment values must be finite numeric values.", **common)
        for variable_spec, value, label in (
            (treatment_spec, float(target_value), "target_value"),
            (treatment_spec, float(baseline_value), "baseline_value"),
        ):
            constraints = variable_spec.validation
            if constraints is None:
                continue
            if constraints.minimum is not None and value < constraints.minimum:
                return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, f"{label} is below the declared minimum {constraints.minimum}.", **common)
            if constraints.maximum is not None and value > constraints.maximum:
                return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, f"{label} is above the declared maximum {constraints.maximum}.", **common)
            if constraints.allowed_values is not None and value not in constraints.allowed_values:
                return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, f"{label} is not in the declared allowed_values.", **common)
        if treatment_spec.data_type == "binary" and (target_value not in (0, 1) or baseline_value not in (0, 1)):
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, "Binary treatment values must both be exactly 0 or 1.", **common)

        # Every edge must already be directed. PAG circles, CPDAG lines, and
        # bidirected edges are rejected without changing endpoint semantics.
        parent_lists: dict[str, list[str]] = {variable: [] for variable in variables}
        edge_records: list[dict[str, str]] = []
        for edge in discovery_report.edges:
            edge_records.append(edge.to_dict())
            if edge.source_endpoint != "TAIL" or edge.target_endpoint != "ARROW":
                return self._abstain(
                    "UNSUPPORTED", treatment, outcome, target_value, baseline_value,
                    f"Graph edge {edge.notation!r} is not a directed tail-to-arrow edge; unresolved, undirected, and bidirected marks are not oriented for simulation.",
                    graph_provenance={**graph_meta, "edges": edge_records},
                    **{key: value for key, value in common.items() if key != "graph_provenance"},
                )
            if edge.source not in parent_lists or edge.target not in parent_lists:
                return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, f"Graph edge {edge.notation!r} references an undeclared graph variable.", **common)
            parent_lists[edge.target].append(edge.source)
        parents = {variable: tuple(sorted(names)) for variable, names in parent_lists.items()}
        order = _topological_order(variables, parents)
        if order is None:
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, "The fully directed graph contains a cycle and cannot be used as a structural DAG.", graph_provenance={**graph_meta, "edges": edge_records}, **{key: value for key, value in common.items() if key != "graph_provenance"})

        descendants = {treatment}
        changed = True
        while changed:
            changed = False
            for node, parent_names in parents.items():
                if node not in descendants and set(parent_names) & descendants:
                    descendants.add(node)
                    changed = True
        if outcome not in descendants:
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, "The discovered DAG contains no directed treatment-to-outcome path; no downstream simulation is reported.", **common)

        window_start, window_end = _resolve_discovery_window(
            row_count=len(data),
            n_rows_input=discovery_report.n_rows_input,
            n_rows_used=discovery_report.n_rows_used,
            n_rows_window=discovery_report.n_rows_window,
            window_start_row=discovery_report.window_start_row,
            window_end_row=discovery_report.window_end_row,
        )
        window_data = data.iloc[window_start:window_end].copy()
        if len(window_data) < 30:
            return self._abstain("ABSTAINED", treatment, outcome, target_value, baseline_value, f"The selected graph window contains only {len(window_data)} rows; at least 30 are required for model fitting.", **common)
        missing = [variable for variable in variables if variable not in window_data.columns]
        if missing:
            return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, f"Graph variables are missing from the selected data window: {missing}.", **common)
        for variable in variables:
            series = window_data[variable]
            if not pd.api.types.is_numeric_dtype(series.dtype) or pd.api.types.is_bool_dtype(series.dtype):
                return self._abstain("UNSUPPORTED", treatment, outcome, target_value, baseline_value, f"Graph variable {variable!r} must be numeric and non-boolean.", **common)
            values = series.to_numpy(dtype=np.float64, copy=False)
            if not np.isfinite(values).all():
                return self._abstain("ABSTAINED", treatment, outcome, target_value, baseline_value, f"Graph variable {variable!r} contains missing or non-finite values.", **common)
            if declared[variable].data_type == "binary" and not np.isin(values, [0.0, 1.0]).all():
                return self._abstain("ABSTAINED", treatment, outcome, target_value, baseline_value, f"Binary graph variable {variable!r} contains values outside {{0, 1}}.", **common)

        x = window_data[treatment].to_numpy(dtype=np.float64, copy=False)
        if target_value < float(np.min(x)) or target_value > float(np.max(x)) or baseline_value < float(np.min(x)) or baseline_value > float(np.max(x)):
            return self._abstain("ABSTAINED", treatment, outcome, target_value, baseline_value, f"Requested treatment values are outside observed support [{float(np.min(x))}, {float(np.max(x))}].", **common)

        graph_provenance = {
            **graph_meta,
            "orientation_provenance": "returned graph endpoints from discovery; no background constraints used",
            "edge_count": len(discovery_report.edges),
            "edges": edge_records,
            "graph_representation": "fully directed acyclic graph required",
            "model_variables": list(order),
        }
        try:
            scm = SCMBuilder().fit(data, discovery_report, dataset_version=dataset_version)
            identification = InterventionIdentifier().identify(
                scm, discovery_report, treatment, outcome
            )
        except (TypeError, ValueError) as exc:
            return self._abstain("ABSTAINED", treatment, outcome, target_value, baseline_value, f"Existing SCM construction or PAG-GAC identification could not run: {exc}", graph_provenance=graph_provenance, **{key: value for key, value in common.items() if key != "graph_provenance"})
        if identification.status != "IDENTIFIED" or identification.rigour != "FORMAL":
            return self._abstain("ABSTAINED", treatment, outcome, target_value, baseline_value, f"PAG-GAC identification returned {identification.status}; no simulation was performed.", graph_provenance=graph_provenance, identification=identification.to_dict(), partial_scm=scm, identification_result=identification, **{key: value for key, value in common.items() if key != "graph_provenance"})

        # Reuse the existing conservative estimator as a support/regime gate.
        # Its effect estimate is deliberately not returned as a simulation result.
        try:
            support_estimate: CausalEffectEstimate = CausalEffectEstimator().estimate(
                data,
                identification,
                scm,
                target_value=float(target_value),
                baseline_value=float(baseline_value),
                single_regime_confirmed=single_regime_confirmed,
                temporal_continuity_confirmed=temporal_continuity_confirmed,
                discovery_report=discovery_report,
                treatment_type=treatment_spec.data_type,
                outcome_type=outcome_spec.data_type,
            )
        except (TypeError, ValueError) as exc:
            return self._abstain("ABSTAINED", treatment, outcome, target_value, baseline_value, f"Existing estimator validation rejected the simulation support gate: {exc}", graph_provenance=graph_provenance, identification=identification.to_dict(), partial_scm=scm, identification_result=identification, **{key: value for key, value in common.items() if key != "graph_provenance"})
        support_gate = {
            "status": support_estimate.status,
            "diagnostics": dict(support_estimate.diagnostics),
            "reasoning": list(support_estimate.reasoning),
            "limitations": list(support_estimate.limitations),
            "effect_estimate_used_as_simulation": False,
        }
        if support_estimate.status != "ESTIMATED":
            return self._abstain("ABSTAINED", treatment, outcome, target_value, baseline_value, f"Existing estimator support/regime gate returned {support_estimate.status}; no model simulation was performed.", graph_provenance=graph_provenance, identification=identification.to_dict(), support_gate=support_gate, partial_scm=scm, identification_result=identification, **{key: value for key, value in common.items() if key != "graph_provenance"})

        mechanisms: dict[str, _FittedMechanism] = {}
        try:
            for variable in order:
                variable_spec = declared[variable]
                parent_names = parents[variable]
                if variable_spec.data_type == "continuous":
                    mechanisms[variable] = _fit_continuous(window_data, variable_spec, parent_names)
                else:
                    mechanisms[variable] = _fit_binary(window_data, variable_spec, parent_names)
        except _MechanismFitError as exc:
            return self._abstain("ABSTAINED", treatment, outcome, target_value, baseline_value, f"Structural mechanism fitting failed: {exc}", graph_provenance=graph_provenance, identification=identification.to_dict(), support_gate=support_gate, partial_scm=scm, identification_result=identification, **{key: value for key, value in common.items() if key != "graph_provenance"})

        rng = np.random.default_rng(self.seed)
        n_rows = len(window_data)
        innovations: dict[str, np.ndarray] = {}
        for variable in order:
            mechanism = mechanisms[variable]
            if mechanism.data_type == "continuous" and mechanism.parents:
                innovations[variable] = rng.integers(0, len(mechanism.residuals), size=n_rows)
            elif mechanism.data_type == "binary" and mechanism.parents:
                innovations[variable] = rng.random(n_rows)

        def run_world(intervention_value: float) -> dict[str, np.ndarray]:
            values: dict[str, np.ndarray] = {}
            for variable in order:
                if variable == treatment:
                    values[variable] = np.full(n_rows, float(intervention_value), dtype=np.float64)
                    continue
                mechanism = mechanisms[variable]
                if not mechanism.parents:
                    values[variable] = window_data[variable].to_numpy(dtype=np.float64, copy=True)
                    continue
                matrix = np.column_stack(
                    [np.ones(n_rows, dtype=np.float64)]
                    + [values[parent] for parent in mechanism.parents]
                )
                linear_predictor = matrix @ np.asarray(mechanism.coefficients)
                if mechanism.data_type == "continuous":
                    residual_indices = innovations[variable]
                    assert mechanism.residuals is not None
                    values[variable] = linear_predictor + mechanism.residuals[residual_indices]
                else:
                    probabilities = 1.0 / (1.0 + np.exp(-np.clip(linear_predictor, -30.0, 30.0)))
                    values[variable] = (innovations[variable] < probabilities).astype(np.float64)
            return values

        baseline_values = run_world(float(baseline_value))[outcome]
        intervention_values = run_world(float(target_value))[outcome]
        paired_difference = intervention_values - baseline_values
        uncertainty = {
            "status": "NOT_ESTIMATED",
            "confidence_interval": None,
            "reason": "Mechanism-parameter and graph uncertainty are not estimated by this provider.",
            "temporal_continuity_confirmed": temporal_continuity_confirmed,
        }
        limitations = list(common["limitations"])
        limitations.extend([
            "Continuous mechanisms use additive OLS with centered empirical residual resampling; homoscedastic independent innovations are assumed.",
            "Binary mechanisms use logistic IRLS and Bernoulli simulation; effect heterogeneity and mechanism parameter uncertainty are not propagated.",
            "A fully oriented graph and formal adjustment result remain observational evidence under algorithm assumptions, not proof of true mechanisms.",
            "Paired difference spread describes simulated row-level outcomes; it is not a confidence interval for the mean effect.",
        ])
        if not temporal_continuity_confirmed:
            limitations.append("Temporal continuity was not confirmed; no time-aware uncertainty calculation is provided.")
        return ModelBasedSimulationReport(
            status="SIMULATED",
            treatment=treatment,
            outcome=outcome,
            target_value=float(target_value),
            baseline_value=float(baseline_value),
            reasons=(),
            baseline_outcome=_summary(baseline_values),
            intervention_outcome=_summary(intervention_values),
            estimated_difference=float(np.mean(paired_difference)),
            paired_difference_distribution={
                "n_simulations": int(n_rows),
                "mean": float(np.mean(paired_difference)),
                "median": float(np.median(paired_difference)),
                "p025": float(np.quantile(paired_difference, 0.025)),
                "p975": float(np.quantile(paired_difference, 0.975)),
                "interpretation": "Paired model-simulated row-level difference distribution, not a confidence interval.",
            },
            uncertainty=uncertainty,
            mechanisms=tuple(mechanisms[name].to_dict() for name in order),
            graph_provenance=graph_provenance,
            identification=identification.to_dict(),
            support_gate=support_gate,
            simulation_metadata={
                "seed": self.seed,
                "n_simulations": int(n_rows),
                "single_regime_confirmed": single_regime_confirmed,
                "temporal_continuity_confirmed": temporal_continuity_confirmed,
                "root_contexts": "Aligned observed rows from the selected analysis window.",
                "continuous_noise": "Paired empirical residual resampling with common random numbers.",
                "binary_noise": "Paired uniforms and Bernoulli draws from fitted logistic probabilities.",
            },
            assumptions=(
                *identification.assumptions,
                "Each variable's conditional mechanism is estimated from its declared graph parents in the selected observational window.",
                "Non-root continuous mechanisms are additive linear regressions; non-root binary mechanisms are logistic regressions.",
                "The graph is treated as a fully observed structural DAG only for this model-based what-if calculation.",
            ),
            limitations=tuple(limitations),
            partial_scm=scm,
            identification_result=identification,
        )
