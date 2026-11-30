"""Deterministic telemetry data-quality monitoring for CausalTwin."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd

from causaltwin.engine.simulator import OBSERVABLE_COLUMNS, OperatingLimitsConfig

IssueSeverity = Literal["WARNING", "FAIL"]
OverallStatus = Literal["PASS", "WARNING", "FAIL"]

SENSOR_COLUMNS: tuple[str, ...] = (
    "machine_load",
    "coolant_flow",
    "temperature",
    "vibration",
    "pressure",
)


def default_operating_limits() -> OperatingLimitsConfig:
    """Return default operating limits aligned with the factory telemetry contract."""
    return OperatingLimitsConfig(
        load_min=0.10,
        load_max=1.00,
        coolant_flow_min=5.0,
        coolant_flow_max=40.0,
        temperature_min=20.0,
        temperature_max=115.0,
        vibration_min=0.1,
        vibration_max=8.5,
        pressure_min=10.0,
        pressure_max=180.0,
    )


@dataclass(frozen=True)
class DataQualityConfig:
    """Configuration for deterministic telemetry quality assessment."""

    operating_limits: OperatingLimitsConfig = field(
        default_factory=default_operating_limits
    )
    required_columns: tuple[str, ...] = OBSERVABLE_COLUMNS
    min_observations: int = 30
    constant_window: int = 20
    stale_repeat_threshold: int = 10
    max_example_indices: int = 5

    def __post_init__(self) -> None:
        if self.min_observations <= 0:
            raise ValueError("min_observations must be positive.")
        if self.constant_window <= 1:
            raise ValueError("constant_window must be greater than 1.")
        if self.stale_repeat_threshold <= 1:
            raise ValueError("stale_repeat_threshold must be greater than 1.")
        if self.max_example_indices <= 0:
            raise ValueError("max_example_indices must be positive.")


@dataclass(frozen=True)
class DataQualityIssue:
    """Single structural, integrity, or reliability issue detected in telemetry."""

    code: str
    severity: IssueSeverity
    message: str
    affected_columns: tuple[str, ...]
    count: int
    example_indices: tuple[Any, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize the issue to a plain dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class DataQualityReport:
    """Structured report produced by TelemetryQualityMonitor.assess()."""

    status: OverallStatus
    n_rows: int
    n_issues: int
    issues: tuple[DataQualityIssue, ...]

    @property
    def has_failures(self) -> bool:
        """Return True if any FAIL-level issue was detected."""
        return any(issue.severity == "FAIL" for issue in self.issues)

    @property
    def has_warnings(self) -> bool:
        """Return True if any WARNING-level issue was detected."""
        return any(issue.severity == "WARNING" for issue in self.issues)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a plain dictionary."""
        return {
            "status": self.status,
            "n_rows": self.n_rows,
            "n_issues": self.n_issues,
            "issues": [issue.to_dict() for issue in self.issues],
        }


def _example_labels(
    index: pd.Index, mask: np.ndarray, limit: int
) -> tuple[Any, ...]:
    """Extract up to `limit` index labels where `mask` is True."""
    positions = np.flatnonzero(mask)[:limit]
    return tuple(index[pos].item() if hasattr(index[pos], "item") else index[pos] for pos in positions)


def _longest_constant_run(values: np.ndarray) -> tuple[int, int]:
    """Return (max_run_length, start_pos) for consecutive identical finite values."""
    if len(values) == 0:
        return 0, 0
    best_len = 0
    best_start = 0
    cur_len = 0
    cur_start = 0
    for idx, val in enumerate(values):
        if not np.isfinite(val):
            cur_len = 0
            continue
        if cur_len > 0 and val == values[idx - 1]:
            cur_len += 1
        else:
            cur_len = 1
            cur_start = idx
        if cur_len > best_len:
            best_len = cur_len
            best_start = cur_start
    return best_len, best_start


class TelemetryQualityMonitor:
    """Deterministic, read-only data-quality monitor for industrial telemetry."""

    def __init__(self, config: DataQualityConfig | None = None) -> None:
        self.config = config if config is not None else DataQualityConfig()

    def _column_bounds(self) -> dict[str, tuple[float, float]]:
        limits = self.config.operating_limits
        return {
            "machine_load_setpoint": (limits.load_min, limits.load_max),
            "machine_load": (limits.load_min, limits.load_max),
            "coolant_setpoint": (limits.coolant_flow_min, limits.coolant_flow_max),
            "coolant_flow": (limits.coolant_flow_min, limits.coolant_flow_max),
            "temperature": (limits.temperature_min, limits.temperature_max),
            "vibration": (limits.vibration_min, limits.vibration_max),
            "pressure": (limits.pressure_min, limits.pressure_max),
        }

    def assess(self, data: pd.DataFrame) -> DataQualityReport:
        """Assess telemetry DataFrame quality without modifying the input data."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")

        issues: list[DataQualityIssue] = []
        n_rows = int(len(data))
        max_ex = self.config.max_example_indices

        # 1. Structural checks: columns, emptiness, index continuity
        if data.columns.has_duplicates:
            dup_cols = tuple(
                dict.fromkeys(str(col) for col in data.columns[data.columns.duplicated()])
            )
            issues.append(
                DataQualityIssue(
                    code="duplicate_columns",
                    severity="FAIL",
                    message=f"Duplicate column names detected: {dup_cols}.",
                    affected_columns=dup_cols,
                    count=len(dup_cols),
                )
            )

        present_cols = set(data.columns)
        required_cols = set(self.config.required_columns)
        missing_cols = tuple(c for c in self.config.required_columns if c not in present_cols)
        if missing_cols:
            issues.append(
                DataQualityIssue(
                    code="missing_columns",
                    severity="FAIL",
                    message=f"Missing required telemetry columns: {missing_cols}.",
                    affected_columns=missing_cols,
                    count=len(missing_cols),
                )
            )

        unexpected_cols = tuple(str(c) for c in data.columns if c not in required_cols)
        if unexpected_cols:
            issues.append(
                DataQualityIssue(
                    code="unexpected_columns",
                    severity="WARNING",
                    message=f"Unexpected columns present: {unexpected_cols}.",
                    affected_columns=unexpected_cols,
                    count=len(unexpected_cols),
                )
            )

        if n_rows == 0:
            issues.append(
                DataQualityIssue(
                    code="empty_dataset",
                    severity="FAIL",
                    message="Telemetry dataset contains 0 rows.",
                    affected_columns=(),
                    count=0,
                )
            )
            return self._finalize_report(n_rows, issues)

        missing_idx_mask = np.asarray(data.index.isna(), dtype=bool)
        if np.any(missing_idx_mask):
            issues.append(
                DataQualityIssue(
                    code="missing_timestamps",
                    severity="FAIL",
                    message="Missing/NaN/NaT timestamp values detected in index.",
                    affected_columns=(),
                    count=int(np.sum(missing_idx_mask)),
                    example_indices=_example_labels(data.index, missing_idx_mask, max_ex),
                )
            )

        if data.index.has_duplicates:
            dup_mask = data.index.duplicated(keep="first")
            issues.append(
                DataQualityIssue(
                    code="duplicate_timestamps",
                    severity="FAIL",
                    message="Duplicate timestamp/index values detected.",
                    affected_columns=(),
                    count=int(np.sum(dup_mask)),
                    example_indices=_example_labels(data.index, dup_mask, max_ex),
                )
            )

        if n_rows > 1:
            is_int_idx = pd.api.types.is_integer_dtype(data.index.dtype)
            is_dt_idx = pd.api.types.is_datetime64_any_dtype(data.index.dtype)
            is_num_idx = (
                not pd.api.types.is_bool_dtype(data.index.dtype)
                and pd.api.types.is_numeric_dtype(data.index.dtype)
            )

            if is_int_idx and not np.any(missing_idx_mask):
                diffs = np.diff(data.index.to_numpy())
                neg_mask = np.concatenate(([False], diffs < 0))
                if np.any(neg_mask):
                    issues.append(
                        DataQualityIssue(
                            code="non_monotonic_timestamps",
                            severity="FAIL",
                            message="Timestamps are not monotonically increasing.",
                            affected_columns=(),
                            count=int(np.sum(neg_mask)),
                            example_indices=_example_labels(data.index, neg_mask, max_ex),
                        )
                    )
                gap_mask = np.concatenate(([False], diffs > 1))
                if np.any(gap_mask):
                    issues.append(
                        DataQualityIssue(
                            code="discontinuous_timestamps",
                            severity="WARNING",
                            message="Discontinuous integer timestamp gaps detected.",
                            affected_columns=(),
                            count=int(np.sum(gap_mask)),
                            example_indices=_example_labels(data.index, gap_mask, max_ex),
                        )
                    )
            elif is_dt_idx or is_num_idx:
                valid_positions = np.flatnonzero(~missing_idx_mask)
                if len(valid_positions) > 1:
                    valid_idx = data.index[valid_positions]
                    if not valid_idx.is_monotonic_increasing:
                        dec_mask = np.zeros(n_rows, dtype=bool)
                        for pos_i in range(1, len(valid_positions)):
                            if valid_idx[pos_i] < valid_idx[pos_i - 1]:
                                dec_mask[valid_positions[pos_i]] = True
                        issues.append(
                            DataQualityIssue(
                                code="non_monotonic_timestamps",
                                severity="FAIL",
                                message="Timestamps are not monotonically increasing.",
                                affected_columns=(),
                                count=int(np.sum(dec_mask)),
                                example_indices=_example_labels(
                                    data.index, dec_mask, max_ex
                                ),
                            )
                        )

        if n_rows < self.config.min_observations:
            issues.append(
                DataQualityIssue(
                    code="insufficient_observations",
                    severity="WARNING",
                    message=(
                        f"Only {n_rows} observations available; at least "
                        f"{self.config.min_observations} recommended."
                    ),
                    affected_columns=(),
                    count=n_rows,
                )
            )

        # 2. Value integrity checks per required column (skipping duplicate-named columns)
        bounds = self._column_bounds()
        numeric_arrays: dict[str, np.ndarray] = {}

        for col in self.config.required_columns:
            if col not in present_cols:
                continue
            series_or_df = data[col]
            if isinstance(series_or_df, pd.DataFrame):
                continue
            series = series_or_df

            if pd.api.types.is_bool_dtype(series.dtype) or not pd.api.types.is_numeric_dtype(
                series.dtype
            ):
                issues.append(
                    DataQualityIssue(
                        code="invalid_dtype",
                        severity="FAIL",
                        message=f"Column '{col}' has non-numeric dtype '{series.dtype}'.",
                        affected_columns=(col,),
                        count=n_rows,
                    )
                )
                continue

            arr = series.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            numeric_arrays[col] = arr
            missing_mask = np.isnan(arr)
            if np.any(missing_mask):
                issues.append(
                    DataQualityIssue(
                        code="missing_or_nan_values",
                        severity="FAIL",
                        message=f"Column '{col}' contains missing/NaN values.",
                        affected_columns=(col,),
                        count=int(np.sum(missing_mask)),
                        example_indices=_example_labels(data.index, missing_mask, max_ex),
                    )
                )

            inf_mask = np.isinf(arr)
            if np.any(inf_mask):
                issues.append(
                    DataQualityIssue(
                        code="infinite_values",
                        severity="FAIL",
                        message=f"Column '{col}' contains infinite values.",
                        affected_columns=(col,),
                        count=int(np.sum(inf_mask)),
                        example_indices=_example_labels(data.index, inf_mask, max_ex),
                    )
                )

            finite_mask = np.isfinite(arr)
            if col == "failure":
                invalid_bin = finite_mask & ~np.isin(arr, [0.0, 1.0])
                if np.any(invalid_bin):
                    issues.append(
                        DataQualityIssue(
                            code="invalid_binary_values",
                            severity="FAIL",
                            message="Column 'failure' contains values outside {0, 1}.",
                            affected_columns=("failure",),
                            count=int(np.sum(invalid_bin)),
                            example_indices=_example_labels(data.index, invalid_bin, max_ex),
                        )
                    )
            elif col in bounds:
                low, high = bounds[col]
                out_of_range = finite_mask & ((arr < low) | (arr > high))
                if np.any(out_of_range):
                    issues.append(
                        DataQualityIssue(
                            code="out_of_range",
                            severity="FAIL",
                            message=(
                                f"Column '{col}' has values outside permitted range "
                                f"[{low}, {high}]."
                            ),
                            affected_columns=(col,),
                            count=int(np.sum(out_of_range)),
                            example_indices=_example_labels(
                                data.index, out_of_range, max_ex
                            ),
                        )
                    )

        # 3. Sensor reliability checks (constant & stale readings)
        for col in SENSOR_COLUMNS:
            if col not in numeric_arrays:
                continue
            arr = numeric_arrays[col]
            finite_vals = arr[np.isfinite(arr)]
            max_run, run_start = _longest_constant_run(arr)
            is_all_finite_constant = (
                len(finite_vals) >= self.config.constant_window
                and float(np.ptp(finite_vals)) == 0.0
            )

            if (
                n_rows >= self.config.constant_window
                and max_run >= self.config.constant_window
            ) or is_all_finite_constant:
                count_val = (
                    max_run
                    if max_run >= self.config.constant_window
                    else len(finite_vals)
                )
                issues.append(
                    DataQualityIssue(
                        code="constant_sensor",
                        severity="WARNING",
                        message=(
                            f"Sensor '{col}' is constant across {count_val} finite "
                            f"observations (window >= {self.config.constant_window})."
                        ),
                        affected_columns=(col,),
                        count=count_val,
                        example_indices=(
                            data.index[run_start].item()
                            if hasattr(data.index[run_start], "item")
                            else data.index[run_start],
                        ),
                    )
                )
            elif max_run >= self.config.stale_repeat_threshold:
                issues.append(
                    DataQualityIssue(
                        code="stale_sensor",
                        severity="WARNING",
                        message=(
                            f"Sensor '{col}' has {max_run} consecutive repeated values "
                            f"(threshold >= {self.config.stale_repeat_threshold})."
                        ),
                        affected_columns=(col,),
                        count=max_run,
                        example_indices=(
                            data.index[run_start].item()
                            if hasattr(data.index[run_start], "item")
                            else data.index[run_start],
                        ),
                    )
                )

        return self._finalize_report(n_rows, issues)

    @staticmethod
    def _finalize_report(
        n_rows: int, issues: list[DataQualityIssue]
    ) -> DataQualityReport:
        if any(issue.severity == "FAIL" for issue in issues):
            status: OverallStatus = "FAIL"
        elif issues:
            status = "WARNING"
        else:
            status = "PASS"
        return DataQualityReport(
            status=status,
            n_rows=n_rows,
            n_issues=len(issues),
            issues=tuple(issues),
        )
