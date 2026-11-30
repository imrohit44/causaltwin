"""Baseline import and configuration tests for CausalTwin (Phase 1, Step 1)."""

from __future__ import annotations

from pathlib import Path

import pytest

import causaltwin
from causaltwin.engine import (
    FactorySimulator,
    SimulatorConfig,
    load_simulator_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "simulator.yaml"


def test_package_imports() -> None:
    """Verify top-level package version and engine exports."""
    assert causaltwin.__version__ == "0.1.0"
    assert FactorySimulator is not None
    assert SimulatorConfig is not None


def test_load_simulator_config() -> None:
    """Verify simulator.yaml loads and populates all required configuration sections."""
    config = load_simulator_config(CONFIG_PATH)

    assert config.n_observations == 10000
    assert config.random_seed == 42
    assert config.regime_shift_timestep == 5000

    assert config.sensor_noise.temperature_std > 0
    assert config.sensor_noise.vibration_std > 0
    assert config.sensor_noise.pressure_std > 0
    assert config.sensor_noise.coolant_flow_std > 0
    assert config.sensor_noise.power_draw_std > 0

    assert config.operating_limits.rpm_min < config.operating_limits.rpm_max
    assert config.operating_limits.load_min < config.operating_limits.load_max
    assert config.operating_limits.coolant_flow_min < config.operating_limits.coolant_flow_max
    assert config.operating_limits.temperature_max > 0
    assert config.operating_limits.vibration_max > 0
    assert config.operating_limits.pressure_max > 0

    assert config.coolant_coefficients.initial > config.coolant_coefficients.degraded

    assert config.failure_model.base_rate > 0
    assert config.failure_model.temperature_threshold > 0
    assert config.failure_model.vibration_threshold > 0
    assert config.failure_model.temperature_weight > 0
    assert config.failure_model.vibration_weight > 0


def test_simulator_placeholder_interface() -> None:
    """Verify FactorySimulator initializes from config and run() raises NotImplementedError."""
    config = load_simulator_config(CONFIG_PATH)
    simulator = FactorySimulator(config)

    metadata = simulator.get_metadata()
    assert metadata["n_observations"] == config.n_observations
    assert metadata["random_seed"] == config.random_seed

    with pytest.raises(NotImplementedError):
        simulator.run()
