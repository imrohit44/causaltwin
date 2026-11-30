"""Placeholder factory simulator and configuration schema for CausalTwin."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml


@dataclass(frozen=True)
class SensorNoiseConfig:
    """Standard deviations for additive sensor measurement noise."""

    temperature_std: float
    vibration_std: float
    pressure_std: float
    coolant_flow_std: float
    power_draw_std: float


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


@dataclass(frozen=True)
class CoolantCoefficientsConfig:
    """Coolant efficiency coefficients before and after regime shift."""

    initial: float
    degraded: float


@dataclass(frozen=True)
class FailureModelConfig:
    """Parameters governing the equipment failure probability model."""

    base_rate: float
    temperature_threshold: float
    vibration_threshold: float
    temperature_weight: float
    vibration_weight: float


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


class FactorySimulator:
    """Placeholder interface for the CausalTwin industrial factory simulator."""

    def __init__(self, config: SimulatorConfig) -> None:
        self.config = config
        self._rng = np.random.default_rng(config.random_seed)

    def get_metadata(self) -> dict[str, Any]:
        """Return a summary of the configured simulation parameters."""
        return {
            "n_observations": self.config.n_observations,
            "random_seed": self.config.random_seed,
            "regime_shift_timestep": self.config.regime_shift_timestep,
            "coolant_initial": self.config.coolant_coefficients.initial,
            "coolant_degraded": self.config.coolant_coefficients.degraded,
        }

    def run(self) -> pd.DataFrame:
        """Generate simulated factory observations (not yet implemented)."""
        raise NotImplementedError(
            "FactorySimulator.run is a placeholder in Phase 1, Step 1."
        )
