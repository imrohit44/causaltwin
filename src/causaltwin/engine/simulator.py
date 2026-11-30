"""Industrial factory simulator and structural causal model for CausalTwin.

Units and Operating Ranges
--------------------------
- machine_load_setpoint : dimensionless fraction [load_min, load_max] (default 0.10 - 1.00)
- machine_load          : dimensionless fraction [load_min, load_max] (default 0.10 - 1.00)
- coolant_setpoint      : L/min [coolant_flow_min, coolant_flow_max] (default 5.0 - 40.0)
- coolant_flow          : L/min [coolant_flow_min, coolant_flow_max] (default 5.0 - 40.0)
- temperature           : degrees Celsius [temperature_min, temperature_max] (default 20.0 - 115.0)
- vibration             : mm/s RMS [vibration_min, vibration_max] (default 0.1 - 8.5)
- pressure              : bar [pressure_min, pressure_max] (default 10.0 - 180.0)
- internal_stress       : dimensionless latent stress index [0.0, inf)
- failure               : binary {0, 1}
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from causaltwin.engine.ground_truth import GroundTruthSpec, SimulatorGroundTruth

OBSERVABLE_COLUMNS: tuple[str, ...] = (
    "machine_load_setpoint",
    "machine_load",
    "coolant_setpoint",
    "coolant_flow",
    "temperature",
    "vibration",
    "pressure",
    "failure",
)

EVENT_LOG_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "event_type",
    "metadata",
)


@dataclass(frozen=True)
class SensorNoiseConfig:
    """Standard deviations for additive stochastic noise."""

    temperature_std: float
    vibration_std: float
    pressure_std: float
    coolant_flow_std: float
    power_draw_std: float
    machine_load_std: float = 0.03
    internal_stress_std: float = 0.25


@dataclass(frozen=True)
class OperatingLimitsConfig:
    """Physical and operational bounds for simulated factory equipment."""

    rpm_min: float
    rpm_max: float
    load_min: float
    load_max: float
    coolant_flow_min: float
    coolant_flow_max: float
    temperature_max: float
    vibration_max: float
    pressure_max: float
    temperature_min: float = 20.0
    vibration_min: float = 0.1
    pressure_min: float = 10.0


@dataclass(frozen=True)
class CoolantCoefficientsConfig:
    """Coolant efficiency coefficients before and after regime shift."""

    initial: float
    degraded: float


@dataclass(frozen=True)
class StructuralEquationsConfig:
    """Coefficients for the structural causal model equations."""

    load_setpoint_mean: float = 0.60
    load_setpoint_std: float = 0.20
    coolant_setpoint_min: float = 10.0
    coolant_setpoint_max: float = 35.0
    load_tracking_gain: float = 1.0
    coolant_tracking_gain: float = 1.0
    temperature_ambient: float = 45.0
    temperature_load_coeff: float = 65.0
    vibration_base: float = 0.60
    vibration_load_coeff: float = 5.50
    pressure_base: float = 35.0
    pressure_load_coeff: float = 110.0
    stress_load_coeff: float = 2.50
    stress_vibration_coeff: float = 0.55
    stress_pressure_coeff: float = 1.00


@dataclass(frozen=True)
class FailureModelConfig:
    """Parameters governing the logistic equipment failure probability model."""

    base_rate: float
    temperature_threshold: float
    vibration_threshold: float
    temperature_weight: float
    vibration_weight: float
    stress_intercept: float = -2.80
    stress_slope: float = 1.60
    stress_reference: float = 4.80


@dataclass(frozen=True)
class EventsConfig:
    """Configuration for operational event log generation."""

    shift_interval: int = 480
    maintenance_interval: int = 2000
    coolant_adjustment_prob: float = 0.015


@dataclass(frozen=True)
class SimulatorConfig:
    """Top-level configuration for the industrial factory simulator."""

    n_observations: int
    random_seed: int
    regime_shift_timestep: int
    sensor_noise: SensorNoiseConfig
    operating_limits: OperatingLimitsConfig
    coolant_coefficients: CoolantCoefficientsConfig
    failure_model: FailureModelConfig
    structural_equations: StructuralEquationsConfig = field(
        default_factory=StructuralEquationsConfig
    )
    events: EventsConfig = field(default_factory=EventsConfig)

    def __post_init__(self) -> None:
        if self.n_observations <= 0:
            raise ValueError("n_observations must be a positive integer.")
        if not 0 <= self.regime_shift_timestep <= self.n_observations:
            raise ValueError(
                "regime_shift_timestep must be between 0 and n_observations."
            )

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SimulatorConfig:
        """Build a validated SimulatorConfig from a raw dictionary."""
        structural_raw = data.get("structural_equations", {})
        events_raw = data.get("events", {})
        return cls(
            n_observations=int(data["n_observations"]),
            random_seed=int(data["random_seed"]),
            regime_shift_timestep=int(data["regime_shift_timestep"]),
            sensor_noise=SensorNoiseConfig(**data["sensor_noise"]),
            operating_limits=OperatingLimitsConfig(**data["operating_limits"]),
            coolant_coefficients=CoolantCoefficientsConfig(
                **data["coolant_coefficients"]
            ),
            failure_model=FailureModelConfig(**data["failure_model"]),
            structural_equations=StructuralEquationsConfig(**structural_raw),
            events=EventsConfig(**events_raw),
        )

    @classmethod
    def from_yaml(cls, path: Path | str) -> SimulatorConfig:
        """Load a SimulatorConfig from a YAML file."""
        config_path = Path(path)
        with config_path.open("r", encoding="utf-8") as handle:
            raw_data = yaml.safe_load(handle)
        if not isinstance(raw_data, dict):
            raise ValueError(f"Expected a YAML mapping in {config_path}.")
        return cls.from_dict(raw_data)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the configuration to a plain dictionary."""
        return asdict(self)


def load_simulator_config(path: Path | str) -> SimulatorConfig:
    """Load and validate simulator configuration from a YAML file path."""
    return SimulatorConfig.from_yaml(path)


def _logistic(x: np.ndarray) -> np.ndarray:
    """Numerically stable element-wise logistic sigmoid."""
    clipped = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class FactorySimulator:
    """Structural causal model simulator for an industrial factory unit."""

    def __init__(self, config: SimulatorConfig, seed: int | None = None) -> None:
        self.config = config
        self.seed = config.random_seed if seed is None else int(seed)
        self._rng = np.random.default_rng(self.seed)
        self._ground_truth_spec = GroundTruthSpec.from_config(config)
        self._latent_state: pd.DataFrame | None = None
        self._event_log: pd.DataFrame | None = None

    def get_metadata(self) -> dict[str, Any]:
        """Return a summary of the configured simulation parameters."""
        return {
            "n_observations": self.config.n_observations,
            "random_seed": self.seed,
            "regime_shift_timestep": self.config.regime_shift_timestep,
            "coolant_initial": self.config.coolant_coefficients.initial,
            "coolant_degraded": self.config.coolant_coefficients.degraded,
        }

    def get_causal_graph(self) -> dict[str, tuple[str, ...]]:
        """Return the true structural causal DAG mapping each node to its parents."""
        return dict(self._ground_truth_spec.causal_graph)

    def get_ground_truth(self) -> SimulatorGroundTruth:
        """Return the dedicated ground-truth object for simulator/evaluation use only."""
        if self._latent_state is None:
            raise RuntimeError(
                "No ground truth available yet. Call FactorySimulator.run() first."
            )
        return SimulatorGroundTruth(
            spec=self._ground_truth_spec,
            latent_state=self._latent_state.copy(),
        )

    def get_event_log(self) -> pd.DataFrame:
        """Return the timestamped operational event log from the most recent run."""
        if self._event_log is None:
            raise RuntimeError(
                "No event log available yet. Call FactorySimulator.run() first."
            )
        return self._event_log.copy()

    def _generate_coolant_schedule_and_events(
        self, count: int
    ) -> tuple[np.ndarray, pd.DataFrame]:
        """Generate piecewise-constant coolant setpoints and aligned operational events."""
        limits = self.config.operating_limits
        eq = self.config.structural_equations
        ev_cfg = self.config.events

        coolant_setpoint = np.empty(count, dtype=np.float64)
        current_setpoint = float(
            np.clip(
                self._rng.uniform(eq.coolant_setpoint_min, eq.coolant_setpoint_max),
                limits.coolant_flow_min,
                limits.coolant_flow_max,
            )
        )
        coolant_setpoint[0] = current_setpoint

        adjust_flags = self._rng.random(count) < ev_cfg.coolant_adjustment_prob
        events: list[dict[str, Any]] = []

        for t in range(1, count):
            if adjust_flags[t]:
                new_setpoint = float(
                    np.clip(
                        self._rng.uniform(
                            eq.coolant_setpoint_min, eq.coolant_setpoint_max
                        ),
                        limits.coolant_flow_min,
                        limits.coolant_flow_max,
                    )
                )
                events.append(
                    {
                        "timestamp": int(t),
                        "event_type": "coolant_setpoint_adjustment",
                        "metadata": {
                            "previous_setpoint": round(current_setpoint, 3),
                            "new_setpoint": round(new_setpoint, 3),
                            "delta": round(new_setpoint - current_setpoint, 3),
                        },
                    }
                )
                current_setpoint = new_setpoint
            coolant_setpoint[t] = current_setpoint

        shift_names = ("day", "swing", "night")
        for idx, t in enumerate(range(0, count, ev_cfg.shift_interval)):
            events.append(
                {
                    "timestamp": int(t),
                    "event_type": "shift_change",
                    "metadata": {
                        "shift_number": idx + 1,
                        "shift_name": shift_names[idx % len(shift_names)],
                    },
                }
            )

        for idx, t in enumerate(
            range(ev_cfg.maintenance_interval, count, ev_cfg.maintenance_interval),
            start=1,
        ):
            events.append(
                {
                    "timestamp": int(t),
                    "event_type": "scheduled_maintenance",
                    "metadata": {
                        "maintenance_id": idx,
                        "maintenance_type": "inspection_and_lubrication",
                        "duration_steps": 20,
                    },
                }
            )

        shift_t = self.config.regime_shift_timestep
        if shift_t < count:
            events.append(
                {
                    "timestamp": int(shift_t),
                    "event_type": "coolant_pump_degradation",
                    "metadata": {
                        "component": "coolant_pump",
                        "alert_type": "pump_degradation",
                    },
                }
            )

        event_df = (
            pd.DataFrame(events, columns=list(EVENT_LOG_COLUMNS))
            .sort_values("timestamp", kind="stable")
            .reset_index(drop=True)
        )
        return coolant_setpoint, event_df

    def run(self, n_samples: int | None = None) -> pd.DataFrame:
        """Simulate factory observations and return only observable variables."""
        count = self.config.n_observations if n_samples is None else int(n_samples)
        if count <= 0:
            raise ValueError("n_samples must be a positive integer.")

        limits = self.config.operating_limits
        noise = self.config.sensor_noise
        eq = self.config.structural_equations
        fail_cfg = self.config.failure_model

        timesteps = np.arange(count, dtype=np.int64)
        is_degraded = timesteps >= self.config.regime_shift_timestep
        coolant_coeff = np.where(
            is_degraded,
            self.config.coolant_coefficients.degraded,
            self.config.coolant_coefficients.initial,
        )

        # 1. Exogenous setpoints & operational event log
        machine_load_setpoint = np.clip(
            self._rng.normal(eq.load_setpoint_mean, eq.load_setpoint_std, size=count),
            limits.load_min,
            limits.load_max,
        )
        coolant_setpoint, self._event_log = self._generate_coolant_schedule_and_events(
            count
        )

        # 2. Actuator responses: setpoint -> actual operating variable
        machine_load = np.clip(
            eq.load_tracking_gain * machine_load_setpoint
            + self._rng.normal(0.0, noise.machine_load_std, size=count),
            limits.load_min,
            limits.load_max,
        )
        coolant_flow = np.clip(
            eq.coolant_tracking_gain * coolant_setpoint
            + self._rng.normal(0.0, noise.coolant_flow_std, size=count),
            limits.coolant_flow_min,
            limits.coolant_flow_max,
        )

        # 3. Common-cause downstream observables driven by machine_load
        temperature = np.clip(
            eq.temperature_ambient
            + eq.temperature_load_coeff * machine_load
            - coolant_coeff * coolant_flow
            + self._rng.normal(0.0, noise.temperature_std, size=count),
            limits.temperature_min,
            limits.temperature_max,
        )
        vibration = np.clip(
            eq.vibration_base
            + eq.vibration_load_coeff * machine_load
            + self._rng.normal(0.0, noise.vibration_std, size=count),
            limits.vibration_min,
            limits.vibration_max,
        )
        pressure = np.clip(
            eq.pressure_base
            + eq.pressure_load_coeff * machine_load
            + self._rng.normal(0.0, noise.pressure_std, size=count),
            limits.pressure_min,
            limits.pressure_max,
        )

        # 4. Hidden latent mechanical stress (not exposed in observable DataFrame)
        internal_stress = np.maximum(
            0.0,
            eq.stress_load_coeff * machine_load
            + eq.stress_vibration_coeff * vibration
            + eq.stress_pressure_coeff * (pressure / 100.0)
            + self._rng.normal(0.0, noise.internal_stress_std, size=count),
        )

        # 5. Failure probability via logistic function of internal_stress
        logits = fail_cfg.stress_intercept + fail_cfg.stress_slope * (
            internal_stress - fail_cfg.stress_reference
        )
        failure_prob = _logistic(logits)
        failure = self._rng.binomial(1, failure_prob, size=count).astype(np.int64)

        timestamp_index = pd.Index(timesteps, name="timestamp")

        self._latent_state = pd.DataFrame(
            {
                "timestep": timesteps,
                "regime": np.where(is_degraded, "degraded", "initial"),
                "coolant_coefficient": coolant_coeff,
                "internal_stress": internal_stress,
                "failure_probability": failure_prob,
                "failure": failure,
            },
            index=timestamp_index,
        )

        observable_df = pd.DataFrame(
            {
                "machine_load_setpoint": machine_load_setpoint,
                "machine_load": machine_load,
                "coolant_setpoint": coolant_setpoint,
                "coolant_flow": coolant_flow,
                "temperature": temperature,
                "vibration": vibration,
                "pressure": pressure,
                "failure": failure,
            },
            columns=list(OBSERVABLE_COLUMNS),
            index=timestamp_index,
        )
        observable_df.attrs.clear()
        return observable_df
