"""Focused unit tests for deterministic statistical regime monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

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
