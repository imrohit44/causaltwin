"""Constrained candidate ranking over the generic model-based simulation provider."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
import math
from typing import Any, Literal

import pandas as pd

from causaltwin.discovery.models import DiscoveryReport
from causaltwin.simulation.generic import (
    FittedDAGSimulationProvider,
    ModelBasedSimulationReport,
    SimulationProvider,
)
from causaltwin.specification import DatasetSpecification

RecommendationStatus = Literal["RECOMMENDED", "NO_FEASIBLE_CANDIDATE", "ABSTAINED"]
OutcomeGoal = Literal["AT_MOST", "AT_LEAST"]


@dataclass(frozen=True)
class CandidateRecommendationResult:
    """One explicit candidate evaluation and its provider report."""

    candidate_value: float
    cost: float
    cost_rank: int
    simulation_status: str
    feasible: bool | None
    predicted_outcome: Mapping[str, Any] | None
    baseline_outcome: Mapping[str, Any] | None
    estimated_difference_from_baseline: float | None
    rejection_reasons: tuple[str, ...]
    simulation_report: Mapping[str, Any] | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_value": self.candidate_value,
            "cost": self.cost,
            "cost_rank": self.cost_rank,
            "simulation_status": self.simulation_status,
            "feasible": self.feasible,
            "predicted_outcome": dict(self.predicted_outcome) if self.predicted_outcome is not None else None,
            "baseline_outcome": dict(self.baseline_outcome) if self.baseline_outcome is not None else None,
            "estimated_difference_from_baseline": self.estimated_difference_from_baseline,
            "rejection_reasons": list(self.rejection_reasons),
            "simulation_report": dict(self.simulation_report) if self.simulation_report is not None else None,
        }


@dataclass(frozen=True)
class InterventionRecommendationReport:
    """Auditable ranking of only the user-supplied intervention candidates."""

    status: RecommendationStatus
    treatment: str
    outcome: str
    baseline_value: float
    goal: OutcomeGoal
    outcome_threshold: float
    candidate_results: tuple[CandidateRecommendationResult, ...]
    selected_candidate: Mapping[str, Any] | None
    closest_candidate: Mapping[str, Any] | None
    baseline_outcome: Mapping[str, Any] | None
    abstention_reasons: tuple[str, ...]
    provenance: Mapping[str, Any]
    graph_provenance: Mapping[str, Any] | None
    mechanisms: tuple[Mapping[str, Any], ...]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    policy_statement: str = (
        "This is a model-based recommendation from observationally fitted mechanisms. "
        "It is not an executed intervention or a verified real-world causal effect. "
        "Parameter and graph uncertainty are not estimated. The selected value is only "
        "the lowest-cost feasible item among the supplied candidates, not a proof of "
        "global optimality, and must not be treated as an operational command."
    )
    cost_definition: str = "Absolute numeric distance from the supplied baseline; this is not operational or financial cost."
    tie_breaker: str = "Equal-cost candidates are ordered by ascending numeric candidate value."
    simulation_artifacts: tuple[ModelBasedSimulationReport, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "treatment": self.treatment,
            "outcome": self.outcome,
            "baseline_value": self.baseline_value,
            "goal": self.goal,
            "outcome_threshold": self.outcome_threshold,
            "candidate_results": [item.to_dict() for item in self.candidate_results],
            "selected_candidate": dict(self.selected_candidate) if self.selected_candidate is not None else None,
            "closest_candidate": dict(self.closest_candidate) if self.closest_candidate is not None else None,
            "baseline_outcome": dict(self.baseline_outcome) if self.baseline_outcome is not None else None,
            "abstention_reasons": list(self.abstention_reasons),
            "provenance": dict(self.provenance),
            "graph_provenance": dict(self.graph_provenance) if self.graph_provenance is not None else None,
            "mechanisms": [dict(item) for item in self.mechanisms],
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "policy_statement": self.policy_statement,
            "cost_definition": self.cost_definition,
            "tie_breaker": self.tie_breaker,
        }


class FittedDAGRecommendationProvider:
    """Evaluate supplied candidate values with the existing simulation provider."""

    def __init__(self, simulation_provider: SimulationProvider | None = None) -> None:
        self.simulation_provider = simulation_provider or FittedDAGSimulationProvider()

    def recommend(
        self,
        data: pd.DataFrame,
        discovery_report: DiscoveryReport,
        specification: DatasetSpecification,
        *,
        dataset_id: str,
        investigation_id: str,
        treatment: str,
        outcome: str,
        baseline_value: float,
        candidate_values: Sequence[float],
        goal: OutcomeGoal,
        outcome_threshold: float,
        start_row: int,
        end_row: int,
        single_regime_confirmed: bool,
        temporal_continuity_confirmed: bool,
    ) -> InterventionRecommendationReport:
        if goal not in {"AT_MOST", "AT_LEAST"}:
            raise ValueError("goal must be AT_MOST or AT_LEAST.")
        candidates = tuple(float(value) for value in candidate_values)
        if not candidates or any(not math.isfinite(value) for value in candidates):
            raise ValueError("candidate_values must contain finite numeric values.")
        if len(set(candidates)) != len(candidates):
            raise ValueError("candidate_values must not contain duplicates.")
        if not math.isfinite(float(baseline_value)) or not math.isfinite(float(outcome_threshold)):
            raise ValueError("baseline_value and outcome_threshold must be finite.")

        common_provenance = {
            "dataset_id": dataset_id,
            "investigation_id": investigation_id,
            "dataset_fingerprint": discovery_report.source_dataset_fingerprint,
            "specification_identifier": specification.identifier,
            "specification_version": specification.version,
            "analysis_window": {"start_row": start_row, "end_row": end_row},
            "discovery_algorithm": discovery_report.algorithm,
            "ci_test": discovery_report.ci_test,
        }
        results_by_value: dict[float, CandidateRecommendationResult] = {}
        simulation_reports: list[ModelBasedSimulationReport] = []
        for candidate in candidates:
            try:
                simulation = self.simulation_provider.simulate(
                    data,
                    discovery_report,
                    specification,
                    treatment=treatment,
                    outcome=outcome,
                    target_value=candidate,
                    baseline_value=float(baseline_value),
                    single_regime_confirmed=single_regime_confirmed,
                    temporal_continuity_confirmed=temporal_continuity_confirmed,
                    dataset_version=dataset_id,
                )
            except (TypeError, ValueError, RuntimeError) as exc:
                simulation = None
                status = "ABSTAINED"
                reasons = (f"Simulation provider rejected this candidate: {exc}",)
                predicted = baseline = None
                difference = None
                feasible = None
                simulation_payload = None
            else:
                simulation_reports.append(simulation)
                status = simulation.status
                reasons = tuple(simulation.reasons)
                predicted = simulation.intervention_outcome
                baseline = simulation.baseline_outcome
                difference = simulation.estimated_difference
                simulation_payload = simulation.to_dict()
                if simulation.status != "SIMULATED" or predicted is None:
                    feasible = None
                    if not reasons:
                        reasons = (f"Simulation returned status {simulation.status} without an outcome prediction.",)
                else:
                    predicted_mean = float(predicted["mean"])
                    feasible = (
                        predicted_mean <= outcome_threshold
                        if goal == "AT_MOST"
                        else predicted_mean >= outcome_threshold
                    )
                    if not feasible:
                        reasons = (
                            f"Predicted outcome mean {predicted_mean:.8g} does not satisfy {goal} {outcome_threshold:.8g}.",
                        )
            results_by_value[candidate] = CandidateRecommendationResult(
                candidate_value=candidate,
                cost=abs(candidate - float(baseline_value)),
                cost_rank=0,
                simulation_status=status,
                feasible=feasible,
                predicted_outcome=predicted,
                baseline_outcome=baseline,
                estimated_difference_from_baseline=difference,
                rejection_reasons=reasons,
                simulation_report=simulation_payload,
            )

        cost_order = sorted(candidates, key=lambda value: (abs(value - float(baseline_value)), value))
        ranked = {
            candidate: replace(results_by_value[candidate], cost_rank=rank)
            for rank, candidate in enumerate(cost_order, start=1)
        }
        candidate_results = tuple(ranked[value] for value in candidates)
        feasible_results = [item for item in candidate_results if item.feasible is True]
        selected = min(feasible_results, key=lambda item: (item.cost, item.candidate_value)) if feasible_results else None
        simulated = [item for item in candidate_results if item.simulation_status == "SIMULATED" and item.predicted_outcome is not None]
        closest = None
        if simulated and selected is None:
            def shortfall(item: CandidateRecommendationResult) -> tuple[float, float, float]:
                mean = float(item.predicted_outcome["mean"])
                gap = mean - outcome_threshold if goal == "AT_MOST" else outcome_threshold - mean
                return max(0.0, gap), item.cost, item.candidate_value
            closest_item = min(simulated, key=shortfall)
            closest = {
                "candidate_value": closest_item.candidate_value,
                "predicted_outcome": dict(closest_item.predicted_outcome),
                "shortfall": shortfall(closest_item)[0],
                "reason": closest_item.rejection_reasons[0] if closest_item.rejection_reasons else "Candidate did not meet the outcome goal.",
            }

        if selected is not None:
            status: RecommendationStatus = "RECOMMENDED"
            abstention_reasons: tuple[str, ...] = ()
        elif simulated:
            status = "NO_FEASIBLE_CANDIDATE"
            abstention_reasons = ("None of the successfully simulated candidates met the requested outcome threshold.",)
        else:
            status = "ABSTAINED"
            all_reasons = tuple(dict.fromkeys(
                reason for item in candidate_results for reason in item.rejection_reasons
            ))
            abstention_reasons = all_reasons or ("No candidate produced a supported simulation.",)

        representative = next((item for item in simulation_reports if item.status == "SIMULATED"), None)
        if representative is None:
            representative = simulation_reports[0] if simulation_reports else None
        baseline_summary = next((item.baseline_outcome for item in candidate_results if item.baseline_outcome is not None), None)
        limitations = list(representative.limitations if representative else ())
        limitations.extend([
            "Recommendation ranking uses only the supplied candidate values; no search over unlisted values is performed.",
            "Cost is absolute numeric distance from baseline, not a domain-specific operational, safety, or financial cost.",
            "No parameter or graph uncertainty is estimated, and the result is not a verified real-world causal effect.",
            "A recommendation is investigative guidance only and must not be treated as an operational command.",
        ])
        graph_provenance = dict(representative.graph_provenance or {}) if representative else {}
        graph_provenance.update(
            {
                "algorithm": discovery_report.algorithm,
                "ci_test": discovery_report.ci_test,
                "background_knowledge_constraints_enabled": discovery_report.enforce_setpoint_tiers,
                "orientation_provenance": (
                    "background-knowledge constraints were enabled; individual orientation provenance is not separated"
                    if discovery_report.enforce_setpoint_tiers
                    else "actual returned graph endpoint marks; not independent proof of causal direction"
                ),
                "edge_count": len(discovery_report.edges),
                "edges": [edge.to_dict() for edge in discovery_report.edges],
            }
        )
        return InterventionRecommendationReport(
            status=status,
            treatment=treatment,
            outcome=outcome,
            baseline_value=float(baseline_value),
            goal=goal,
            outcome_threshold=float(outcome_threshold),
            candidate_results=candidate_results,
            selected_candidate=(
                {
                    "candidate_value": selected.candidate_value,
                    "cost": selected.cost,
                    "cost_rank": selected.cost_rank,
                    "predicted_outcome": dict(selected.predicted_outcome),
                    "estimated_difference_from_baseline": selected.estimated_difference_from_baseline,
                }
                if selected is not None
                else None
            ),
            closest_candidate=closest,
            baseline_outcome=dict(baseline_summary) if baseline_summary is not None else None,
            abstention_reasons=abstention_reasons,
            provenance=common_provenance,
            graph_provenance=graph_provenance,
            mechanisms=representative.mechanisms if representative else (),
            assumptions=representative.assumptions if representative else (),
            limitations=tuple(dict.fromkeys(limitations)),
            simulation_artifacts=tuple(simulation_reports),
        )
