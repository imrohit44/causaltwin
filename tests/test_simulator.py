"""Unit tests for CausalTwin config, SCM simulator, and ground-truth isolation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

import causaltwin
from causaltwin.engine import (
    OBSERVABLE_COLUMNS,
    FactorySimulator,
    SimulatorConfig,
    SimulatorGroundTruth,
    load_simulator_config,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "simulator.yaml"


def test_package_imports() -> None:
    """Verify top-level package version and engine exports."""
    assert causaltwin.__version__ == "0.1.0"
    assert FactorySimulator is not None
    assert SimulatorConfig is not None
    assert SimulatorGroundTruth is not None


def test_load_simulator_config() -> None:
    """Verify simulator.yaml loads and populates all required configuration sections."""
    config = load_simulator_config(CONFIG_PATH)

    assert config.n_observations == 10000
    assert config.random_seed == 42
    assert config.regime_shift_timestep == 5000
    assert config.coolant_coefficients.initial > config.coolant_coefficients.degraded
    assert config.operating_limits.load_min < config.operating_limits.load_max
    assert config.operating_limits.coolant_flow_min < config.operating_limits.coolant_flow_max


def test_observable_and_ground_truth_separation() -> None:
    """1 & 2. Observable and ground-truth data are separate; hidden vars never leak."""
    config = load_simulator_config(CONFIG_PATH)
    simulator = FactorySimulator(config)

    with pytest.raises(RuntimeError):
        simulator.get_ground_truth()

    obs = simulator.run(n_samples=500)
    gt = simulator.get_ground_truth()

    assert isinstance(obs, pd.DataFrame)
    assert isinstance(gt, SimulatorGroundTruth)
    assert obs.attrs == {}
    assert tuple(obs.columns) == OBSERVABLE_COLUMNS
    assert len(obs) == 500

    # Hidden variables and ground-truth fields must never appear in observable columns
    hidden_names = set(gt.spec.hidden_variables.keys())
    forbidden_observable = hidden_names | {
        "failure_probability",
        "coolant_coefficient",
        "regime",
        "causal_graph",
    }
    assert set(obs.columns).isdisjoint(forbidden_observable)

    latent = gt.get_latent_state()
    assert len(latent) == 500
    assert "internal_stress" in latent.columns
    assert "failure_probability" in latent.columns
    assert np.array_equal(obs["failure"].to_numpy(), latent["failure"].to_numpy())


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
    simulator = FactorySimulator(config)
    obs = simulator.run(n_samples=2000)
    latent = simulator.get_ground_truth().get_latent_state()

    assert obs["machine_load_setpoint"].between(limits.load_min, limits.load_max).all()
    assert obs["machine_load"].between(limits.load_min, limits.load_max).all()
    assert obs["coolant_setpoint"].between(limits.coolant_flow_min, limits.coolant_flow_max).all()
    assert obs["coolant_flow"].between(limits.coolant_flow_min, limits.coolant_flow_max).all()
    assert obs["temperature"].between(limits.temperature_min, limits.temperature_max).all()
    assert obs["vibration"].between(limits.vibration_min, limits.vibration_max).all()
    assert obs["pressure"].between(limits.pressure_min, limits.pressure_max).all()
    assert set(obs["failure"].unique()).issubset({0, 1})
    assert (latent["internal_stress"] >= 0.0).all()
    assert latent["failure_probability"].between(0.0, 1.0).all()


def test_ground_truth_graph_and_correlation_trap() -> None:
    """3. Ground-truth graph includes intended causal relationships and correlation trap."""
    config = load_simulator_config(CONFIG_PATH)
    simulator = FactorySimulator(config)
    obs = simulator.run()
    gt = simulator.get_ground_truth()
    latent = gt.get_latent_state()

    graph = gt.causal_graph
    assert graph["machine_load"] == ("machine_load_setpoint",)
    assert graph["coolant_flow"] == ("coolant_setpoint",)
    assert graph["temperature"] == ("machine_load", "coolant_flow")
    assert graph["vibration"] == ("machine_load",)
    assert graph["pressure"] == ("machine_load",)
    assert graph["internal_stress"] == ("machine_load", "vibration", "pressure")
    assert graph["failure"] == ("internal_stress",)
    assert "temperature" not in graph["failure"]

    # Common cause machine_load drives both temperature and internal_stress
    assert obs["machine_load"].corr(obs["temperature"]) > 0.5
    assert obs["machine_load"].corr(latent["internal_stress"]) > 0.8
    assert obs["coolant_flow"].corr(obs["temperature"]) < -0.1

    # Confounded association between temperature and failure emerges naturally
    assert obs["temperature"].corr(obs["failure"]) > 0.1

    # Regime shift applied at regime_shift_timestep
    shift = config.regime_shift_timestep
    assert (latent.loc[: shift - 1, "regime"] == "initial").all()
    assert (latent.loc[shift:, "regime"] == "degraded").all()


def test_actionable_controls_metadata() -> None:
    """4. Actionable controls are correctly identified and distinguished from sensors."""
    config = load_simulator_config(CONFIG_PATH)
    simulator = FactorySimulator(config)
    simulator.run(n_samples=100)
    spec = simulator.get_ground_truth().spec

    assert set(spec.actionable_variables) == {"machine_load_setpoint", "coolant_setpoint"}
    assert set(spec.non_actionable_variables) == {
        "machine_load",
        "coolant_flow",
        "temperature",
        "vibration",
        "pressure",
        "internal_stress",
        "failure",
    }
    assert spec.variable_metadata["internal_stress"].visibility == "hidden"
    assert spec.variable_metadata["temperature"].unit == "degC"
    assert spec.variable_metadata["failure"].var_type == "binary"


def test_ground_truth_metadata_reproducibility() -> None:
    """5. Ground-truth metadata is reproducible for identical configurations."""
    config_a = load_simulator_config(CONFIG_PATH)
    config_b = load_simulator_config(CONFIG_PATH)

    sim_a = FactorySimulator(config_a, seed=1)
    sim_b = FactorySimulator(config_b, seed=999)

    sim_a.run(n_samples=100)
    sim_b.run(n_samples=250)

    gt_a = sim_a.get_ground_truth()
    gt_b = sim_b.get_ground_truth()

    assert gt_a.spec == gt_b.spec
    assert gt_a.spec.to_dict() == gt_b.spec.to_dict()
