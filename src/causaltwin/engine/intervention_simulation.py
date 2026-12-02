"""Simulator-only paired intervention outcome comparisons."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
import uuid
from typing import TYPE_CHECKING, Any

from causaltwin.engine.simulator import FactorySimulator, SimulatorConfig

if TYPE_CHECKING:
    import pandas as pd


@dataclass(frozen=True)
class SimulatorInterventionResult:
    """JSON-serializable measured outcomes for a seeded simulator comparison."""

    simulation_id: str
    scenario_id: str
    control_variable: str
    baseline_control_value: float
    intervention_value: float
    baseline_metrics: dict[str, float | int]
    intervention_metrics: dict[str, float | int]
    metric_deltas: dict[str, dict[str, float | None]]
    comparison_method: str
    seed: int
    n_observations: int
    limitations: list[str]
    simulation_only: bool

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh JSON-compatible representation."""
        return asdict(self)


def _measure(
    data: pd.DataFrame, control_variable: str
) -> dict[str, float | int]:
    return {
        "failure_rate": float(data["failure"].mean()),
        "failure_count": int(data["failure"].sum()),
        "mean_temperature": float(data["temperature"].mean()),
        "mean_vibration": float(data["vibration"].mean()),
        "mean_pressure": float(data["pressure"].mean()),
        "mean_machine_load": float(data["machine_load"].mean()),
        "mean_control_setpoint": float(data[control_variable].mean()),
        "n_observations": int(len(data)),
    }


def _metric_deltas(
    baseline: dict[str, float | int],
    intervention: dict[str, float | int],
) -> dict[str, dict[str, float | None]]:
    deltas: dict[str, dict[str, float | None]] = {}
    metric_names = (
        "failure_rate",
        "failure_count",
        "mean_temperature",
        "mean_vibration",
        "mean_pressure",
        "mean_machine_load",
    )
    for metric_name in metric_names:
        baseline_value = float(baseline[metric_name])
        absolute_change = float(intervention[metric_name]) - baseline_value
        deltas[metric_name] = {
            "absolute_change": absolute_change,
            "relative_change": (
                absolute_change / baseline_value if baseline_value != 0.0 else None
            ),
        }
    return deltas


def simulate_intervention_comparison(
    config: SimulatorConfig,
    *,
    scenario_id: str,
    control_variable: str,
    intervention_value: float,
    seed: int,
    n_observations: int,
) -> SimulatorInterventionResult:
    """Compare an unmodified simulator run with a matched seeded intervention run."""
    if not isinstance(config, SimulatorConfig):
        raise TypeError("config must be a SimulatorConfig.")
    if not isinstance(scenario_id, str) or not scenario_id.strip():
        raise ValueError("scenario_id must be a non-empty string.")
    if not isinstance(control_variable, str) or not control_variable:
        raise ValueError("control_variable must be a non-empty string.")
    if isinstance(intervention_value, bool) or not isinstance(
        intervention_value, (int, float)
    ):
        raise TypeError("intervention_value must be numeric and must not be a boolean.")
    if not math.isfinite(float(intervention_value)):
        raise ValueError("intervention_value must be finite.")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")
    if (
        isinstance(n_observations, bool)
        or not isinstance(n_observations, int)
        or n_observations <= 0
    ):
        raise ValueError("n_observations must be a positive integer.")

    baseline_simulator = FactorySimulator(config, seed=seed)
    intervention_simulator = FactorySimulator(config, seed=seed)
    interventions = intervention_simulator._validate_interventions(
        {control_variable: float(intervention_value)}
    )

    baseline_data = baseline_simulator.run_paired(
        n_samples=n_observations,
        seed=seed,
    )
    intervention_data = intervention_simulator.run_paired(
        n_samples=n_observations,
        interventions=interventions,
        seed=seed,
    )
    baseline_metrics = _measure(baseline_data, control_variable)
    intervention_metrics = _measure(intervention_data, control_variable)
    baseline_control_value = float(baseline_data[control_variable].mean())

    return SimulatorInterventionResult(
        simulation_id=f"sim_{uuid.uuid4().hex[:12]}",
        scenario_id=scenario_id,
        control_variable=control_variable,
        baseline_control_value=baseline_control_value,
        intervention_value=interventions[control_variable],
        baseline_metrics=baseline_metrics,
        intervention_metrics=intervention_metrics,
        metric_deltas=_metric_deltas(baseline_metrics, intervention_metrics),
        comparison_method="common_random_numbers_by_simulator_stage",
        seed=seed,
        n_observations=n_observations,
        limitations=[
            "These are measured outcomes from the synthetic simulator, not real-world predictions.",
            "The measured difference is not an observationally estimated causal effect.",
            "The baseline control value is the mean setpoint in the unmodified simulator run.",
            "Results aggregate all observations, including any configured regime transition.",
        ],
        simulation_only=True,
    )
