"""Focused unit tests for deterministic statistical regime monitoring."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causaltwin.engine import FactorySimulator, load_simulator_config
from causaltwin.monitoring import (
    RegimeMonitor,
    RegimeMonitorConfig,
)


def _make_baseline_window(n_rows: int = 300, seed: int = 11) -> pd.DataFrame:
    """Create a synthetic observable telemetry window without using FactorySimulator."""
    rng = np.random.default_rng(seed)
    load_sp = np.clip(rng.normal(0.60, 0.18, size=n_rows), 0.10, 1.00)
    load = np.clip(load_sp + rng.normal(0.0, 0.03, size=n_rows), 0.10, 1.00)
    coolant_sp = rng.uniform(10.0, 35.0, size=n_rows)
    coolant = np.clip(coolant_sp + rng.normal(0.0, 0.25, size=n_rows), 5.0, 40.0)
    temp = 45.0 + 65.0 * load - 0.85 * coolant + rng.normal(0.0, 0.75, size=n_rows)
    vib = 0.60 + 5.50 * load + rng.normal(0.0, 0.12, size=n_rows)
    press = 35.0 + 110.0 * load + rng.normal(0.0, 0.50, size=n_rows)
    return pd.DataFrame(
        {
            "machine_load_setpoint": load_sp,
            "machine_load": load,
            "coolant_setpoint": coolant_sp,
            "coolant_flow": coolant,
            "temperature": temp,
            "vibration": vib,
            "pressure": press,
        }
    )


@pytest.fixture(scope="module")
def seed_42_factory_observations() -> pd.DataFrame:
    config_path = Path(__file__).resolve().parents[1] / "configs" / "simulator.yaml"
    config = load_simulator_config(config_path)
    assert config.n_observations == 10_000
    assert config.random_seed == 42
    assert config.regime_shift_timestep == 5_000
    assert config.coolant_coefficients.initial == 0.85
    assert config.coolant_coefficients.degraded == 0.45
    return FactorySimulator(config, seed=42).run()


def test_identical_windows_are_stable() -> None:
    """Identical reference and current windows report STABLE with no findings."""
    ref = _make_baseline_window(n_rows=200, seed=1)
    cur = ref.copy(deep=True)

    report = RegimeMonitor().assess(ref, cur)
    assert report.status == "STABLE"
    assert report.n_reference_rows == 200
    assert report.n_current_rows == 200
    assert report.distribution_changes == ()
    assert report.relationship_changes == ()
    assert report.affected_variables == ()


@pytest.mark.parametrize(
    (
        "reference_bounds",
        "current_bounds",
        "expected_distribution",
        "expected_relationships",
    ),
    (
        (
            (0, 5_000),
            (5_000, 10_000),
            {
                "coolant_setpoint": ("distribution_shape",),
                "temperature": ("mean", "distribution_shape"),
            },
            (),
        ),
        (
            (0, 2_500),
            (2_500, 5_000),
            {
                "coolant_setpoint": ("distribution_shape",),
                "coolant_flow": ("distribution_shape",),
            },
            (),
        ),
        (
            (5_000, 7_500),
            (7_500, 10_000),
            {
                "coolant_setpoint": ("mean", "distribution_shape"),
                "coolant_flow": ("mean", "distribution_shape"),
            },
            (),
        ),
    ),
    ids=("cross-shift", "pre-shift", "post-shift"),
)
def test_factory_window_regression_findings(
    seed_42_factory_observations: pd.DataFrame,
    reference_bounds: tuple[int, int],
    current_bounds: tuple[int, int],
    expected_distribution: dict[str, tuple[str, ...]],
    expected_relationships: tuple[tuple[str, str], ...],
) -> None:
    """Lock observed findings for this seed/config; these are not universal guarantees."""
    reference = seed_42_factory_observations.iloc[
        reference_bounds[0] : reference_bounds[1]
    ]
    current = seed_42_factory_observations.iloc[
        current_bounds[0] : current_bounds[1]
    ]

    report = RegimeMonitor().assess(reference, current)

    assert report.status == "CHANGE_DETECTED"
    assert {
        finding.variable: finding.shift_types
        for finding in report.distribution_changes
    } == expected_distribution
    actual_relationships = tuple(
        finding.variables for finding in report.relationship_changes
    )
    assert actual_relationships == expected_relationships


def test_mean_and_variance_shifts() -> None:
    """Mean shifts and variance shifts are detected with supporting evidence."""
    ref = _make_baseline_window(n_rows=300, seed=2)
    cur_mean = ref.copy(deep=True)
    cur_mean["temperature"] = cur_mean["temperature"] + 15.0

    report_mean = RegimeMonitor().assess(ref, cur_mean)
    assert report_mean.status == "CHANGE_DETECTED"
    assert "temperature" in report_mean.affected_variables
    temp_finding = next(
        f for f in report_mean.distribution_changes if f.variable == "temperature"
    )
    assert "mean" in temp_finding.shift_types
    assert temp_finding.evidence["mean_diff"] > 10.0

    cur_var = _make_baseline_window(n_rows=300, seed=3)
    cur_var["vibration"] = (cur_var["vibration"] - cur_var["vibration"].mean()) * 2.5 + cur_var["vibration"].mean()
    report_var = RegimeMonitor().assess(ref, cur_var)
    assert report_var.status == "CHANGE_DETECTED"
    vib_finding = next(
        f for f in report_var.distribution_changes if f.variable == "vibration"
    )
    assert "std" in vib_finding.shift_types
    assert vib_finding.evidence["rel_std_change"] >= 0.35


def test_distribution_shape_change_beyond_mean_and_variance() -> None:
    """Detect bimodal vs. unimodal distribution change when mean and std match."""
    rng = np.random.default_rng(42)
    n_rows = 600
    ref = pd.DataFrame({"signal": rng.normal(0.0, 1.0, size=n_rows)})
    # Symmetric bimodal with mean=0 and std=1.0
    modes = rng.choice([-0.98, 0.98], size=n_rows)
    cur = pd.DataFrame({"signal": modes + rng.normal(0.0, 0.199, size=n_rows)})

    monitor = RegimeMonitor(
        RegimeMonitorConfig(
            columns=("signal",),
            mean_shift_threshold=0.50,
            std_change_threshold=0.35,
            ks_stat_threshold=0.15,
        )
    )
    report = monitor.assess(ref, cur)
    assert report.status == "CHANGE_DETECTED"
    finding = report.distribution_changes[0]
    assert finding.variable == "signal"
    assert "distribution_shape" in finding.shift_types
    assert "mean" not in finding.shift_types
    assert "std" not in finding.shift_types


def test_correlation_change_and_direction_reversal() -> None:
    """Detect both correlation strength changes and sign reversals."""
    rng = np.random.default_rng(9)
    n_rows = 400
    x = rng.normal(0.0, 1.0, size=n_rows)
    ref = pd.DataFrame({"a": x, "b": 0.9 * x + rng.normal(0.0, 0.2, size=n_rows)})
    cur_weak = pd.DataFrame({"a": x, "b": rng.normal(0.0, 1.0, size=n_rows)})
    cur_rev = pd.DataFrame({"a": x, "b": -0.9 * x + rng.normal(0.0, 0.2, size=n_rows)})

    monitor = RegimeMonitor(RegimeMonitorConfig(columns=("a", "b")))
    rep_weak = monitor.assess(ref, cur_weak)
    assert rep_weak.status == "CHANGE_DETECTED"
    assert len(rep_weak.relationship_changes) == 1
    rel_weak = rep_weak.relationship_changes[0]
    assert rel_weak.variables == ("a", "b")
    assert rel_weak.correlation_difference < -0.5

    rep_rev = monitor.assess(ref, cur_rev)
    assert rep_rev.status == "CHANGE_DETECTED"
    rel_rev = rep_rev.relationship_changes[0]
    assert rel_rev.direction_reversed is True
    assert rel_rev.reference_correlation > 0.7
    assert rel_rev.current_correlation < -0.7


def test_insufficient_observations_and_partially_missing_values() -> None:
    """Short windows return INSUFFICIENT_DATA; partial NaNs/infs are handled safely."""
    ref_small = _make_baseline_window(n_rows=10, seed=5)
    cur_small = _make_baseline_window(n_rows=10, seed=6)
    report_small = RegimeMonitor().assess(ref_small, cur_small)
    assert report_small.status == "INSUFFICIENT_DATA"

    ref = _make_baseline_window(n_rows=100, seed=7)
    cur = _make_baseline_window(n_rows=100, seed=8)
    cur.loc[0:5, "temperature"] = np.nan
    cur.loc[6:8, "pressure"] = np.inf
    report_partial = RegimeMonitor().assess(ref, cur)
    assert report_partial.status in {"STABLE", "CHANGE_DETECTED"}

    # If too few finite values remain in all columns, return INSUFFICIENT_DATA
    ref_mostly_nan = ref.copy()
    for col in ref_mostly_nan.columns:
        ref_mostly_nan.loc[10:, col] = np.nan
    report_nan = RegimeMonitor().assess(ref_mostly_nan, cur)
    assert report_nan.status == "INSUFFICIENT_DATA"


def test_non_numeric_columns_reproducibility_and_immutability() -> None:
    """Non-numeric columns are skipped safely; outputs are reproducible and inputs immutable."""
    ref = _make_baseline_window(n_rows=120, seed=12)
    cur = _make_baseline_window(n_rows=120, seed=13)
    ref["operator_note"] = "normal"
    cur["operator_note"] = "normal"
    ref["is_active"] = True
    cur["is_active"] = False

    ref_snap = ref.copy(deep=True)
    cur_snap = cur.copy(deep=True)

    monitor = RegimeMonitor(
        RegimeMonitorConfig(
            columns=tuple(ref.columns),
        )
    )
    rep_a = monitor.assess(ref, cur)
    rep_b = monitor.assess(ref, cur)

    assert rep_a == rep_b
    assert rep_a.to_dict() == rep_b.to_dict()
    assert set(rep_a.skipped_columns) == {"operator_note", "is_active"}
    pd.testing.assert_frame_equal(ref, ref_snap)
    pd.testing.assert_frame_equal(cur, cur_snap)


def test_cooling_efficiency_shift_detected_from_observable_telemetry() -> None:
    """Detect coolant_flow -> temperature relationship change using observable data only."""
    rng = np.random.default_rng(2026)
    n_rows = 1000

    def _obs_window(cooling_coeff: float) -> pd.DataFrame:
        load_sp = np.clip(rng.normal(0.60, 0.20, size=n_rows), 0.10, 1.00)
        load = np.clip(load_sp + rng.normal(0.0, 0.03, size=n_rows), 0.10, 1.00)
        coolant_sp = rng.uniform(10.0, 35.0, size=n_rows)
        coolant = np.clip(coolant_sp + rng.normal(0.0, 0.25, size=n_rows), 5.0, 40.0)
        temp = 45.0 + 65.0 * load - cooling_coeff * coolant + rng.normal(0.0, 0.75, size=n_rows)
        vib = 0.60 + 5.50 * load + rng.normal(0.0, 0.12, size=n_rows)
        press = 35.0 + 110.0 * load + rng.normal(0.0, 0.50, size=n_rows)
        return pd.DataFrame(
            {
                "machine_load_setpoint": load_sp,
                "machine_load": load,
                "coolant_setpoint": coolant_sp,
                "coolant_flow": coolant,
                "temperature": temp,
                "vibration": vib,
                "pressure": press,
            }
        )

    ref_obs = _obs_window(cooling_coeff=0.85)
    cur_obs = _obs_window(cooling_coeff=0.45)

    monitor = RegimeMonitor(RegimeMonitorConfig(correlation_change_threshold=0.12))
    report = monitor.assess(ref_obs, cur_obs)

    assert report.status == "CHANGE_DETECTED"
    cool_temp_rel = [
        rel
        for rel in report.relationship_changes
        if set(rel.variables) == {"coolant_flow", "temperature"}
    ]
    assert len(cool_temp_rel) == 1
    assert cool_temp_rel[0].reference_correlation < cool_temp_rel[0].current_correlation
    assert cool_temp_rel[0].correlation_difference > 0.12


def test_config_validation_rejects_invalid_and_non_finite_values() -> None:
    """Reject NaN, inf, out-of-range thresholds, and invalid min_observations."""
    with pytest.raises(ValueError):
        RegimeMonitorConfig(min_observations=2)
    with pytest.raises(ValueError):
        RegimeMonitorConfig(min_observations=True)  # type: ignore[arg-type]

    for bad in (float("nan"), float("inf"), float("-inf"), 0.0, -0.5):
        with pytest.raises(ValueError):
            RegimeMonitorConfig(mean_shift_threshold=bad)
        with pytest.raises(ValueError):
            RegimeMonitorConfig(std_change_threshold=bad)

    for bad_ks in (float("nan"), float("inf"), 0.0, 1.1):
        with pytest.raises(ValueError):
            RegimeMonitorConfig(ks_stat_threshold=bad_ks)

    for bad_corr in (float("nan"), float("inf"), 0.0, 2.1):
        with pytest.raises(ValueError):
            RegimeMonitorConfig(correlation_change_threshold=bad_corr)

    # Valid boundary values succeed
    cfg = RegimeMonitorConfig(
        min_observations=3,
        ks_stat_threshold=1.0,
        correlation_change_threshold=2.0,
    )
    assert cfg.min_observations == 3


def test_zero_variance_near_zero_variance_and_strict_json() -> None:
    """Zero-variance shifts remain JSON-safe with allow_nan=False and skip invalid correlations."""
    n_rows = 40
    # 1. Constant-to-constant shift + variable partner
    ref = pd.DataFrame(
        {
            "sensor_a": np.full(n_rows, 10.0),
            "sensor_b": np.linspace(1.0, 5.0, n_rows),
        }
    )
    cur_c2c = pd.DataFrame(
        {
            "sensor_a": np.full(n_rows, 12.0),
            "sensor_b": np.linspace(1.0, 5.0, n_rows),
        }
    )
    monitor = RegimeMonitor(RegimeMonitorConfig(columns=("sensor_a", "sensor_b")))
    rep_c2c = monitor.assess(ref, cur_c2c)
    assert rep_c2c.status == "CHANGE_DETECTED"
    assert len(rep_c2c.distribution_changes) == 1
    f_c2c = rep_c2c.distribution_changes[0]
    assert f_c2c.severity == "HIGH"
    assert f_c2c.effect_size is None
    assert f_c2c.evidence["standardized_mean_diff"] is None
    assert "zero_pooled_variance_mean_shift" in f_c2c.evidence["zero_variance_condition"]
    assert rep_c2c.relationship_changes == ()
    assert len(rep_c2c.skipped_relationships) == 1
    assert rep_c2c.skipped_relationships[0]["reason"] == "zero_variance_in_window"
    json.dumps(rep_c2c.to_dict(), allow_nan=False)

    # 2. Constant-to-variable shift
    cur_c2v = pd.DataFrame(
        {
            "sensor_a": np.linspace(8.0, 12.0, n_rows),
            "sensor_b": np.linspace(1.0, 5.0, n_rows),
        }
    )
    rep_c2v = monitor.assess(ref, cur_c2v)
    f_c2v = rep_c2v.distribution_changes[0]
    assert f_c2v.severity == "HIGH"
    assert f_c2v.effect_size is None
    assert f_c2v.evidence["rel_std_change"] is None
    assert "zero_reference_variance_std_expansion" in f_c2v.evidence["zero_variance_condition"]
    json.dumps(rep_c2v.to_dict(), allow_nan=False)

    # 3. Variable-to-constant shift preserves distribution finding and skips correlation
    rep_v2c = monitor.assess(cur_c2v, ref)
    assert rep_v2c.status == "CHANGE_DETECTED"
    assert any(f.variable == "sensor_a" and "std" in f.shift_types for f in rep_v2c.distribution_changes)
    assert rep_v2c.relationship_changes == ()
    assert len(rep_v2c.skipped_relationships) == 1
    json.dumps(rep_v2c.to_dict(), allow_nan=False)

    # 4. Near-zero variance (1e-13) treated as zero variance
    ref_nz = pd.DataFrame({"sensor_a": 10.0 + np.linspace(-1e-13, 1e-13, n_rows)})
    cur_nz = pd.DataFrame({"sensor_a": 10.0 + np.linspace(-1e-13, 1e-13, n_rows)})
    rep_nz = RegimeMonitor(RegimeMonitorConfig(columns=("sensor_a",))).assess(ref_nz, cur_nz)
    assert rep_nz.status == "STABLE"
    json.dumps(rep_nz.to_dict(), allow_nan=False)


def test_min_observations_boundary_and_effect_size_consistency() -> None:
    """Verify min_observations boundary and consistent effect_size/severity on variance shift."""
    cfg = RegimeMonitorConfig(columns=("x",), min_observations=30)
    monitor = RegimeMonitor(cfg)

    df_29 = pd.DataFrame({"x": np.arange(29, dtype=np.float64)})
    df_30 = pd.DataFrame({"x": np.arange(30, dtype=np.float64)})

    assert monitor.assess(df_29, df_30).status == "INSUFFICIENT_DATA"
    assert monitor.assess(df_30, df_29).status == "INSUFFICIENT_DATA"
    assert monitor.assess(df_30, df_30).status == "STABLE"

    # Pure variance shift: std doubles (rel_std_change = 1.0, ratio = 1.0 / 0.35 ≈ 2.857 -> HIGH)
    rng = np.random.default_rng(100)
    base = rng.normal(0.0, 1.0, size=500)
    base_centered = (base - np.mean(base)) / np.std(base, ddof=1)
    ref_var = pd.DataFrame({"x": base_centered})
    cur_var = pd.DataFrame({"x": base_centered * 2.0})

    rep = RegimeMonitor(RegimeMonitorConfig(columns=("x",), ks_stat_threshold=1.0)).assess(
        ref_var, cur_var
    )
    finding = rep.distribution_changes[0]
    assert finding.shift_types == ("std",)
    assert finding.severity == "HIGH"
    assert finding.effect_size == pytest.approx(1.0 / 0.35, rel=1e-6)


def test_analytical_calculations_and_deterministic_null_stability() -> None:
    """Verify exact analytical formulas and deterministic null behavior across all 7 columns."""
    ref = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0],
            "b": [2.0, 4.0, 6.0, 8.0, 10.0],
        }
    )
    cur = pd.DataFrame(
        {
            "a": [3.0, 4.0, 5.0, 6.0, 7.0],
            "b": [10.0, 8.0, 6.0, 4.0, 2.0],
        }
    )
    monitor = RegimeMonitor(RegimeMonitorConfig(columns=("a", "b"), min_observations=3))
    rep = monitor.assess(ref, cur)

    # Analytical values for a: ref_mean=3, cur_mean=5, ref_std=cur_std=sqrt(2.5), Cohen's d = 2/sqrt(2.5)
    f_a = next(f for f in rep.distribution_changes if f.variable == "a")
    expected_d = 2.0 / np.sqrt(2.5)
    assert f_a.evidence["mean_diff"] == pytest.approx(2.0)
    assert f_a.evidence["standardized_mean_diff"] == pytest.approx(expected_d)
    assert f_a.evidence["rel_std_change"] == pytest.approx(0.0)
    # Two-sample KS between {1,2,3,4,5} and {3,4,5,6,7}: at x=2, F_ref(2)=2/5=0.4, F_cur(2)=0 -> D=0.4
    assert f_a.evidence["ks_statistic"] == pytest.approx(0.4)

    rel_ab = rep.relationship_changes[0]
    assert rel_ab.reference_correlation == pytest.approx(1.0)
    assert rel_ab.current_correlation == pytest.approx(-1.0)
    assert rel_ab.correlation_difference == pytest.approx(-2.0)
    assert rel_ab.direction_reversed is True
    json.dumps(rep.to_dict(), allow_nan=False)

    # Deterministic null dataset across all 7 default columns
    null_ref = _make_baseline_window(n_rows=2000, seed=700)
    null_cur = _make_baseline_window(n_rows=2000, seed=701)
    null_rep = RegimeMonitor().assess(null_ref, null_cur)
    assert null_rep.status == "STABLE"
    assert null_rep.distribution_changes == ()
    assert null_rep.relationship_changes == ()
    json.dumps(null_rep.to_dict(), allow_nan=False)
