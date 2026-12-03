"""Dedicated ground-truth representation for CausalTwin simulation and evaluation.

Boundary Contract
-----------------
1. Simulation (`FactorySimulator`):
   Owns the structural causal model (SCM), latent state, and ground-truth spec.
2. Observation (`FactorySimulator.run()`):
   Exposes ONLY measurable industrial telemetry (`OBSERVABLE_COLUMNS`) as a plain
   `pd.DataFrame` with no hidden variables, no causal edges, and no metadata attrs.
   Future causal discovery engines must only consume this observable DataFrame.
3. Evaluation (`SimulatorGroundTruth` / `GroundTruthSpec`):
   Held in a separate object accessible via `FactorySimulator.get_ground_truth()`
   for benchmarking discovered graphs, regime shifts, and intervention effects.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import pandas as pd

if TYPE_CHECKING:
    from causaltwin.engine.simulator import SimulatorConfig

VariableType = Literal["continuous", "binary"]
VariableVisibility = Literal["observable", "hidden"]


@dataclass(frozen=True)
class VariableMetadata:
    """Metadata describing a single simulator variable."""

    name: str
    var_type: VariableType
    unit: str
    visibility: VariableVisibility
    actionable: bool
    description: str


@dataclass(frozen=True)
class GroundTruthSpec:
    """Deterministic ground-truth specification derived from SimulatorConfig."""

    causal_graph: dict[str, tuple[str, ...]]
    structural_equations: dict[str, str]
    coefficients: dict[str, Any]
    hidden_variables: dict[str, VariableMetadata]
    variable_metadata: dict[str, VariableMetadata]
    failure_mechanism: dict[str, Any]
    regime_parameters: dict[str, Any]
    actionable_variables: tuple[str, ...]
    non_actionable_variables: tuple[str, ...]

    @classmethod
    def from_config(cls, config: SimulatorConfig) -> GroundTruthSpec:
        """Construct a reproducible GroundTruthSpec from a SimulatorConfig."""
        variables = (
            VariableMetadata(
                name="machine_load_setpoint",
                var_type="continuous",
                unit="fraction",
                visibility="observable",
                actionable=True,
                description="Operator/controller target load fraction.",
            ),
            VariableMetadata(
                name="machine_load",
                var_type="continuous",
                unit="fraction",
                visibility="observable",
                actionable=False,
                description="Actual realized machine load fraction.",
            ),
            VariableMetadata(
                name="coolant_setpoint",
                var_type="continuous",
                unit="L/min",
                visibility="observable",
                actionable=True,
                description="Operator/controller target coolant flow rate.",
            ),
            VariableMetadata(
                name="coolant_flow",
                var_type="continuous",
                unit="L/min",
                visibility="observable",
                actionable=False,
                description="Measured coolant flow rate.",
            ),
            VariableMetadata(
                name="temperature",
                var_type="continuous",
                unit="degC",
                visibility="observable",
                actionable=False,
                description="Measured machine operating temperature.",
            ),
            VariableMetadata(
                name="vibration",
                var_type="continuous",
                unit="mm/s RMS",
                visibility="observable",
                actionable=False,
                description="Measured mechanical vibration.",
            ),
            VariableMetadata(
                name="pressure",
                var_type="continuous",
                unit="bar",
                visibility="observable",
                actionable=False,
                description="Measured hydraulic/operating pressure.",
            ),
            VariableMetadata(
                name="internal_stress",
                var_type="continuous",
                unit="index",
                visibility="hidden",
                actionable=False,
                description="Unobserved latent mechanical stress driving failure.",
            ),
            VariableMetadata(
                name="failure",
                var_type="binary",
                unit="boolean",
                visibility="observable",
                actionable=False,
                description="Binary equipment failure indicator.",
            ),
        )

        var_map = {var.name: var for var in variables}
        hidden_map = {
            var.name: var for var in variables if var.visibility == "hidden"
        }
        actionable = tuple(var.name for var in variables if var.actionable)
        non_actionable = tuple(var.name for var in variables if not var.actionable)

        causal_graph: dict[str, tuple[str, ...]] = {
            "machine_load_setpoint": (),
            "coolant_setpoint": (),
            "machine_load": ("machine_load_setpoint",),
            "coolant_flow": ("coolant_setpoint",),
            "temperature": ("machine_load", "coolant_flow"),
            "vibration": ("machine_load",),
            "pressure": ("machine_load",),
            "internal_stress": ("machine_load", "vibration", "pressure"),
            "failure": ("internal_stress",),
        }

        structural_equations: dict[str, str] = {
            "machine_load_setpoint": "clip(Normal(load_setpoint_mean, load_setpoint_std), load_min, load_max)",
            "coolant_setpoint": "clip(Uniform(coolant_setpoint_min, coolant_setpoint_max), coolant_flow_min, coolant_flow_max)",
            "machine_load": "clip(load_tracking_gain * machine_load_setpoint + Normal(0, machine_load_std), load_min, load_max)",
            "coolant_flow": "clip(coolant_tracking_gain * coolant_setpoint + Normal(0, coolant_flow_std), coolant_flow_min, coolant_flow_max)",
            "temperature": "clip(temperature_ambient + temperature_load_coeff * machine_load - coolant_coeff(t) * coolant_flow + Normal(0, temperature_std), temperature_min, temperature_max)",
            "vibration": "clip(vibration_base + vibration_load_coeff * machine_load + Normal(0, vibration_std), vibration_min, vibration_max)",
            "pressure": "clip(pressure_base + pressure_load_coeff * machine_load + Normal(0, pressure_std), pressure_min, pressure_max)",
            "internal_stress": "max(0, stress_load_coeff * machine_load + stress_vibration_coeff * vibration + stress_pressure_coeff * (pressure / 100) + Normal(0, internal_stress_std))",
            "failure": "Bernoulli(sigmoid(stress_intercept + stress_slope * (internal_stress - stress_reference)))",
        }

        return cls(
            causal_graph=causal_graph,
            structural_equations=structural_equations,
            coefficients={
                "structural_equations": asdict(config.structural_equations),
                "sensor_noise": asdict(config.sensor_noise),
                "operating_limits": asdict(config.operating_limits),
            },
            hidden_variables=hidden_map,
            variable_metadata=var_map,
            failure_mechanism={
                "distribution": "Bernoulli",
                "link": "logistic",
                "parent": "internal_stress",
                "parameters": asdict(config.failure_model),
            },
            regime_parameters={
                "regime_shift_timestep": config.regime_shift_timestep,
                "regimes": {
                    "initial": {
                        "coolant_to_temperature_coeff": config.coolant_coefficients.initial,
                        "coolant_tracking_gain": config.structural_equations.coolant_tracking_gain,
                        "temperature_ambient": config.structural_equations.temperature_ambient,
                        "temperature_load_coeff": config.structural_equations.temperature_load_coeff,
                    },
                    "degraded": {
                        "coolant_to_temperature_coeff": config.coolant_coefficients.degraded,
                        "coolant_tracking_gain": config.structural_equations.coolant_tracking_gain,
                        "temperature_ambient": config.structural_equations.temperature_ambient,
                        "temperature_load_coeff": config.structural_equations.temperature_load_coeff,
                    },
                },
            },
            actionable_variables=actionable,
            non_actionable_variables=non_actionable,
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize the ground-truth specification to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class SimulatorGroundTruth:
    """Complete ground-truth container for simulator evaluation only."""

    spec: GroundTruthSpec
    latent_state: pd.DataFrame
    interventions: dict[str, float] = field(default_factory=dict)

    @property
    def causal_graph(self) -> dict[str, tuple[str, ...]]:
        """Return the true causal DAG mapping each variable to its parents."""
        return dict(self.spec.causal_graph)

    def get_latent_state(self) -> pd.DataFrame:
        """Return a defensive copy of the latent per-timestep ground-truth state."""
        return self.latent_state.copy()
