"""Focused unit tests for deterministic telemetry data-quality monitoring."""

from __future__ import annotations

import numpy as np
import pandas as pd

from causaltwin.monitoring import (
    DataQualityConfig,
    TelemetryQualityMonitor,
)


def _make_clean_telemetry(n_rows: int = 60, seed: int = 7) -> pd.DataFrame:
    """Create a synthetic clean telemetry DataFrame matching the observable contract."""
    rng = np.random.default_rng(seed)
    index = pd.Index(np.arange(n_rows, dtype=np.int64), name="timestamp")
    return pd.DataFrame(
        {
            "machine_load_setpoint": rng.uniform(0.2, 0.9, size=n_rows),
            "machine_load": rng.uniform(0.2, 0.9, size=n_rows),
            "coolant_setpoint": rng.uniform(12.0, 32.0, size=n_rows),
            "coolant_flow": rng.uniform(12.0, 32.0, size=n_rows),
            "temperature": rng.uniform(40.0, 95.0, size=n_rows),
            "vibration": rng.uniform(1.0, 6.0, size=n_rows),
            "pressure": rng.uniform(50.0, 140.0, size=n_rows),
            "failure": rng.integers(0, 2, size=n_rows, dtype=np.int64),
        },
        index=index,
    )


def test_clean_telemetry_passes() -> None:
    """Clean synthetic telemetry produces PASS with zero issues."""
    df = _make_clean_telemetry()
    monitor = TelemetryQualityMonitor()
    report = monitor.assess(df)

    assert report.status == "PASS"
    assert report.n_rows == len(df)
    assert report.n_issues == 0
    assert report.issues == ()
    assert not report.has_failures
    assert not report.has_warnings


def test_missing_unexpected_and_duplicate_columns() -> None:
    """Missing or duplicate columns fail; unexpected extra columns warn."""
    df_missing = _make_clean_telemetry().drop(columns=["temperature", "pressure"])
    monitor = TelemetryQualityMonitor()
    report_missing = monitor.assess(df_missing)

    assert report_missing.status == "FAIL"
    codes = {issue.code for issue in report_missing.issues}
    assert "missing_columns" in codes
    missing_issue = next(i for i in report_missing.issues if i.code == "missing_columns")
    assert set(missing_issue.affected_columns) == {"temperature", "pressure"}

    df_extra = _make_clean_telemetry()
    df_extra["extra_metric"] = 1.0
    report_extra = monitor.assess(df_extra)
    assert report_extra.status == "WARNING"
    assert any(i.code == "unexpected_columns" for i in report_extra.issues)

    df_dup_col = _make_clean_telemetry()
    df_dup_col = pd.concat([df_dup_col, df_dup_col[["temperature"]]], axis=1)
    report_dup = monitor.assess(df_dup_col)
    assert report_dup.status == "FAIL"
    assert any(i.code == "duplicate_columns" for i in report_dup.issues)


def test_missing_and_non_finite_values() -> None:
    """NaN and infinite values fail with counts and example indices."""
    df = _make_clean_telemetry()
    df.loc[3, "temperature"] = np.nan
    df.loc[10, "vibration"] = np.inf
    df.loc[15, "pressure"] = -np.inf

    report = TelemetryQualityMonitor().assess(df)
    assert report.status == "FAIL"

    nan_issues = [i for i in report.issues if i.code == "missing_or_nan_values"]
    inf_issues = [i for i in report.issues if i.code == "infinite_values"]
    assert len(nan_issues) == 1
    assert nan_issues[0].affected_columns == ("temperature",)
    assert nan_issues[0].count == 1
    assert nan_issues[0].example_indices == (3,)
    assert len(inf_issues) == 2


def test_out_of_range_and_invalid_dtype() -> None:
    """Out-of-bounds sensor readings and non-numeric dtypes fail."""
    df = _make_clean_telemetry()
    df.loc[5, "temperature"] = 150.0
    df.loc[6, "machine_load"] = -0.2

    report = TelemetryQualityMonitor().assess(df)
    assert report.status == "FAIL"
    oor = [i for i in report.issues if i.code == "out_of_range"]
    assert {i.affected_columns[0] for i in oor} == {"temperature", "machine_load"}

    df_bad_dtype = _make_clean_telemetry()
    df_bad_dtype["pressure"] = df_bad_dtype["pressure"].astype(str)
    report_dtype = TelemetryQualityMonitor().assess(df_bad_dtype)
    assert report_dtype.status == "FAIL"
    assert any(
        i.code == "invalid_dtype" and i.affected_columns == ("pressure",)
        for i in report_dtype.issues
    )


def test_invalid_failure_values() -> None:
    """Non-binary values in failure column produce FAIL."""
    df = _make_clean_telemetry()
    df.loc[2, "failure"] = 2

    report = TelemetryQualityMonitor().assess(df)
    assert report.status == "FAIL"
    bad_bin = [i for i in report.issues if i.code == "invalid_binary_values"]
    assert len(bad_bin) == 1
    assert bad_bin[0].affected_columns == ("failure",)
    assert bad_bin[0].example_indices == (2,)


def test_duplicate_and_discontinuous_timestamps() -> None:
    """Duplicate or non-monotonic timestamps fail; timestamp gaps warn."""
    df_dup = _make_clean_telemetry()
    df_dup.index = pd.Index([0, 0] + list(range(2, len(df_dup))), name="timestamp")
    report_dup = TelemetryQualityMonitor().assess(df_dup)
    assert report_dup.status == "FAIL"
    assert any(i.code == "duplicate_timestamps" for i in report_dup.issues)

    df_gap = _make_clean_telemetry(n_rows=40)
    idx = list(range(40))
    idx[20:] = [x + 5 for x in idx[20:]]
    df_gap.index = pd.Index(idx, name="timestamp")
    report_gap = TelemetryQualityMonitor().assess(df_gap)
    assert report_gap.status == "WARNING"
    assert any(i.code == "discontinuous_timestamps" for i in report_gap.issues)


def test_constant_and_stale_sensors_produce_warnings() -> None:
    """Constant and stale sensor readings produce WARNING rather than FAIL."""
    df_const = _make_clean_telemetry(n_rows=50)
    df_const["vibration"] = 2.5

    monitor = TelemetryQualityMonitor(
        DataQualityConfig(min_observations=30, constant_window=20, stale_repeat_threshold=10)
    )
    report_const = monitor.assess(df_const)
    assert report_const.status == "WARNING"
    assert not report_const.has_failures
    assert any(
        i.code == "constant_sensor" and i.affected_columns == ("vibration",)
        for i in report_const.issues
    )

    df_stale = _make_clean_telemetry(n_rows=50)
    df_stale.iloc[10:22, df_stale.columns.get_loc("pressure")] = 99.0
    report_stale = monitor.assess(df_stale)
    assert report_stale.status == "WARNING"
    assert any(
        i.code == "stale_sensor" and i.affected_columns == ("pressure",)
        for i in report_stale.issues
    )


def test_empty_and_insufficient_datasets() -> None:
    """Empty datasets fail; small datasets below min_observations warn."""
    df_empty = _make_clean_telemetry(n_rows=10).iloc[0:0]
    monitor = TelemetryQualityMonitor()

    report_empty = monitor.assess(df_empty)
    assert report_empty.status == "FAIL"
    assert report_empty.n_rows == 0
    assert any(i.code == "empty_dataset" for i in report_empty.issues)

    df_small = _make_clean_telemetry(n_rows=10)
    report_small = monitor.assess(df_small)
    assert report_small.status == "WARNING"
    assert any(i.code == "insufficient_observations" for i in report_small.issues)


def test_reproducible_reports_and_input_immutability() -> None:
    """Identical inputs yield identical reports and the input DataFrame is never mutated."""
    df = _make_clean_telemetry(n_rows=50)
    df.loc[4, "temperature"] = np.nan
    df_snapshot = df.copy(deep=True)

    monitor = TelemetryQualityMonitor()
    report_a = monitor.assess(df)
    report_b = monitor.assess(df)

    assert report_a == report_b
    assert report_a.to_dict() == report_b.to_dict()
    pd.testing.assert_frame_equal(df, df_snapshot)
