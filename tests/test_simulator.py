"""Unit tests for CausalTwin config, SCM simulator, and ground-truth isolation."""

from __future__ import annotations

import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pandas as pd
import pytest

import causaltwin
from causaltwin.engine import (
    EVENT_LOG_COLUMNS,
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


def test_event_log_schema_alignment_and_reproducibility() -> None:
    """Verify event log schema, timestamp alignment, and seeded reproducibility."""
    config = load_simulator_config(CONFIG_PATH)
    sim_a = FactorySimulator(config, seed=42)
    with pytest.raises(RuntimeError):
        sim_a.get_event_log()

    obs_a = sim_a.run()
    events_a = sim_a.get_event_log()

    sim_b = FactorySimulator(config, seed=42)
    obs_b = sim_b.run()
    events_b = sim_b.get_event_log()

    assert obs_a.index.name == "timestamp"
    assert obs_a.equals(obs_b)
    assert events_a.equals(events_b)
    assert tuple(events_a.columns) == EVENT_LOG_COLUMNS
    assert events_a["timestamp"].between(0, len(obs_a) - 1).all()
    assert events_a["timestamp"].is_monotonic_increasing

    event_types = set(events_a["event_type"].unique())
    assert {
        "shift_change",
        "scheduled_maintenance",
        "coolant_setpoint_adjustment",
        "coolant_pump_degradation",
    }.issubset(event_types)

    # Pump degradation event aligns with configured regime_shift_timestep
    degrad_events = events_a[events_a["event_type"] == "coolant_pump_degradation"]
    assert len(degrad_events) == 1
    assert int(degrad_events.iloc[0]["timestamp"]) == config.regime_shift_timestep

    # Coolant setpoint adjustments align with actual changes in observable coolant_setpoint
    adj_events = events_a[events_a["event_type"] == "coolant_setpoint_adjustment"]
    assert len(adj_events) > 0
    for _, row in adj_events.head(10).iterrows():
        ts = int(row["timestamp"])
        meta = row["metadata"]
        assert obs_a.loc[ts, "coolant_setpoint"] == pytest.approx(meta["new_setpoint"], abs=1e-3)
        assert obs_a.loc[ts - 1, "coolant_setpoint"] == pytest.approx(meta["previous_setpoint"], abs=1e-3)


def test_regime_isolation_and_structural_coefficient_change() -> None:
    """Verify regime label is only in ground truth and cooling slope changes across regimes."""
    config = load_simulator_config(CONFIG_PATH)
    sim = FactorySimulator(config)
    obs = sim.run()
    events = sim.get_event_log()
    gt = sim.get_ground_truth()
    latent = gt.get_latent_state()

    # Regime label must not appear in observable data or event log
    assert "regime" not in obs.columns
    assert "regime" not in events.columns
    for meta in events["metadata"]:
        assert "regime" not in meta

    # Ground truth maintains separate parameter sets for both regimes
    regimes_spec = gt.spec.regime_parameters["regimes"]
    assert regimes_spec["initial"]["coolant_to_temperature_coeff"] == pytest.approx(
        config.coolant_coefficients.initial
    )
    assert regimes_spec["degraded"]["coolant_to_temperature_coeff"] == pytest.approx(
        config.coolant_coefficients.degraded
    )

    # Verify genuine structural mechanism change (coolant_flow -> temperature slope)
    shift = config.regime_shift_timestep
    pre = obs.loc[: shift - 1]
    post = obs.loc[shift:]

    # Regress temperature on [1, machine_load, coolant_flow] in each regime
    x_pre = np.column_stack([np.ones(len(pre)), pre["machine_load"], pre["coolant_flow"]])
    beta_pre, *_ = np.linalg.lstsq(x_pre, pre["temperature"], rcond=None)

    x_post = np.column_stack([np.ones(len(post)), post["machine_load"], post["coolant_flow"]])
    beta_post, *_ = np.linalg.lstsq(x_post, post["temperature"], rcond=None)

    assert -beta_pre[2] == pytest.approx(config.coolant_coefficients.initial, abs=0.05)
    assert -beta_post[2] == pytest.approx(config.coolant_coefficients.degraded, abs=0.05)
    assert (latent.loc[: shift - 1, "regime"] == "initial").all()
    assert (latent.loc[shift:, "regime"] == "degraded").all()


def test_intervention_validation_and_reproducibility() -> None:
    """Verify do() rejects non-actionable/out-of-range targets and is seed-reproducible."""
    config = load_simulator_config(CONFIG_PATH)
    sim = FactorySimulator(config)

    for forbidden in (
        "temperature",
        "vibration",
        "pressure",
        "internal_stress",
        "failure",
        "machine_load",
        "coolant_flow",
        "unknown_var",
    ):
        with pytest.raises(ValueError):
            sim.intervene({forbidden: 1.0}, n_samples=100)

    with pytest.raises(ValueError):
        sim.intervene({"machine_load_setpoint": 1.5}, n_samples=100)
    with pytest.raises(ValueError):
        sim.intervene({"coolant_setpoint": 0.5}, n_samples=100)
    with pytest.raises(ValueError):
        sim.intervene({}, n_samples=100)

    obs_a = sim.intervene({"coolant_setpoint": 35.0}, n_samples=300, seed=77)
    gt_a = sim.get_ground_truth()
    obs_b = sim.intervene({"coolant_setpoint": 35.0}, n_samples=300, seed=77)

    assert obs_a.equals(obs_b)
    assert (obs_a["coolant_setpoint"] == 35.0).all()
    assert "internal_stress" not in obs_a.columns
    assert gt_a.interventions == {"coolant_setpoint": 35.0}


def test_repeated_simulation_correlation_trap_and_causal_effects() -> None:
    """Validate correlation vs. do()-intervention effects across repeated simulations."""
    config = load_simulator_config(CONFIG_PATH)
    sim = FactorySimulator(config)

    # 1. Observational associations across 15 repeated runs
    corr_load_temp = []
    corr_load_stress = []
    corr_temp_fail = []
    for i in range(15):
        obs = sim.run(n_samples=2000, seed=1000 + i)
        latent = sim.get_ground_truth().get_latent_state()
        corr_load_temp.append(obs["machine_load"].corr(obs["temperature"]))
        corr_load_stress.append(obs["machine_load"].corr(latent["internal_stress"]))
        corr_temp_fail.append(obs["temperature"].corr(obs["failure"]))

    assert float(np.mean(corr_load_temp)) > 0.5
    assert float(np.mean(corr_load_stress)) > 0.8
    assert float(np.mean(corr_temp_fail)) > 0.1

    # 2. Reducing machine_load_setpoint reduces temperature, internal_stress, and failure
    obs_load_cmp, gt_load_cmp = sim.compare_interventions(
        {"machine_load_setpoint": 0.25}, n_repeats=15, n_samples=2000, base_seed=2000
    )
    assert set(obs_load_cmp.columns).isdisjoint({"baseline_internal_stress_mean", "intervention_internal_stress_mean"})
    assert obs_load_cmp["delta_temperature_mean"].mean() < -15.0
    assert gt_load_cmp["delta_internal_stress_mean"].mean() < -2.0
    assert obs_load_cmp["delta_failure_rate"].mean() < -0.05

    # 3. Increasing coolant_setpoint reduces temperature, but NOT internal_stress or failure
    obs_cool_cmp, gt_cool_cmp = sim.compare_interventions(
        {"coolant_setpoint": 38.0}, n_repeats=15, n_samples=2000, base_seed=3000
    )
    assert obs_cool_cmp["delta_temperature_mean"].mean() < -5.0
    assert abs(float(gt_cool_cmp["delta_internal_stress_mean"].mean())) < 0.05
    assert abs(float(obs_cool_cmp["delta_failure_rate"].mean())) < 0.015


def test_stochasticity_failure_model_and_integrity() -> None:
    """Verify different seeds differ, failure probability tracks stress, and no NaNs occur."""
    config = load_simulator_config(CONFIG_PATH)
    obs_1 = FactorySimulator(config, seed=101).run(n_samples=1000)
    sim_2 = FactorySimulator(config, seed=202)
    obs_2 = sim_2.run(n_samples=1000)
    latent_2 = sim_2.get_ground_truth().get_latent_state()
    events_2 = sim_2.get_event_log()

    assert not obs_1.equals(obs_2)
    assert not obs_2.isna().any().any()
    assert np.isfinite(obs_2.to_numpy()).all()
    assert not events_2.isna().any().any()
    stress = latent_2["internal_stress"].to_numpy()
    prob = latent_2["failure_probability"].to_numpy()
    order = np.argsort(stress)
    assert np.all(np.diff(prob[order]) >= 0.0)
    assert latent_2["internal_stress"].corr(latent_2["failure_probability"]) > 0.75


def test_verify_simulator_script_passes() -> None:
    """Verify the simulator verification script runs end-to-end and returns 0."""
    env = os.environ.copy()
    src_path = str(PROJECT_ROOT / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        path for path in (src_path, env.get("PYTHONPATH", "")) if path
    )
    proc = subprocess.run(
        [
            sys.executable,
            str(PROJECT_ROOT / "scripts" / "verify_simulator.py"),
            "--repeats",
            "10",
            "--samples",
            "1000",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=env,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
