"""Unit tests for CausalTwin config and structural causal factory simulator."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import causaltwin
from causaltwin.engine import (
    OBSERVABLE_COLUMNS,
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
    assert config.coolant_coefficients.initial > config.coolant_coefficients.degraded
    assert config.operating_limits.load_min < config.operating_limits.load_max
    assert config.operating_limits.coolant_flow_min < config.operating_limits.coolant_flow_max


def test_observable_and_hidden_separation() -> None:
    """Verify observable output excludes internal_stress and ground truth exposes it."""
    config = load_simulator_config(CONFIG_PATH)
    simulator = FactorySimulator(config)

    with pytest.raises(RuntimeError):
        simulator.get_ground_truth()

    obs = simulator.run(n_samples=500)
    assert tuple(obs.columns) == OBSERVABLE_COLUMNS
    assert len(obs) == 500
    assert "internal_stress" not in obs.columns

    truth = simulator.get_ground_truth()
    assert len(truth) == 500
    assert "internal_stress" in truth.columns
    assert "failure_probability" in truth.columns
    assert "coolant_coefficient" in truth.columns
    assert np.array_equal(obs["failure"].to_numpy(), truth["failure"].to_numpy())


def test_seeded_reproducibility_and_sample_count() -> None:
    """Verify identical seeds produce identical datasets and invalid counts fail."""
    config = load_simulator_config(CONFIG_PATH)
    sim_a = FactorySimulator(config, seed=123)
    sim_b = FactorySimulator(config, seed=123)

    obs_a = sim_a.run(n_samples=250)
    obs_b = sim_b.run(n_samples=250)
    assert obs_a.equals(obs_b)

    with pytest.raises(ValueError):
        sim_a.run(n_samples=0)


def test_operating_bounds_and_binary_failure() -> None:
    """Verify all simulated variables remain within configured operating bounds."""
    config = load_simulator_config(CONFIG_PATH)
    limits = config.operating_limits
    obs = FactorySimulator(config).run(n_samples=2000)
    truth = FactorySimulator(config)
    truth.run(n_samples=2000)
    gt = truth.get_ground_truth()

    assert obs["machine_load_setpoint"].between(limits.load_min, limits.load_max).all()
    assert obs["machine_load"].between(limits.load_min, limits.load_max).all()
    assert obs["coolant_setpoint"].between(limits.coolant_flow_min, limits.coolant_flow_max).all()
    assert obs["coolant_flow"].between(limits.coolant_flow_min, limits.coolant_flow_max).all()
    assert obs["temperature"].between(limits.temperature_min, limits.temperature_max).all()
    assert obs["vibration"].between(limits.vibration_min, limits.vibration_max).all()
    assert obs["pressure"].between(limits.pressure_min, limits.pressure_max).all()
    assert set(obs["failure"].unique()).issubset({0, 1})
    assert (gt["internal_stress"] >= 0.0).all()
    assert gt["failure_probability"].between(0.0, 1.0).all()


def test_causal_structure_and_correlation_trap() -> None:
    """Verify common-cause confounding creates temperature-failure association without direct link."""
    config = load_simulator_config(CONFIG_PATH)
    simulator = FactorySimulator(config)
    obs = simulator.run()
    truth = simulator.get_ground_truth()

    graph = simulator.get_causal_graph()
    assert "machine_load" in graph["temperature"]
    assert "machine_load" in graph["internal_stress"]
    assert graph["failure"] == ("internal_stress",)
    assert "temperature" not in graph["failure"]

    # Common cause machine_load drives both temperature and internal_stress
    assert obs["machine_load"].corr(obs["temperature"]) > 0.5
    assert obs["machine_load"].corr(truth["internal_stress"]) > 0.8
    assert obs["coolant_flow"].corr(obs["temperature"]) < -0.1

    # Spurious/confounded association between temperature and failure emerges naturally
    assert obs["temperature"].corr(obs["failure"]) > 0.1

    # Regime shift applied at regime_shift_timestep
    shift = config.regime_shift_timestep
    assert (truth.loc[: shift - 1, "regime"] == "initial").all()
    assert (truth.loc[shift:, "regime"] == "degraded").all()
