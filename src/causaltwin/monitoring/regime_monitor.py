"""Deterministic statistical regime-monitoring component for CausalTwin.

Statistical Interpretation
--------------------------
- Default thresholds detect heuristic effect-size changes between explicit
  reference and current windows.
- Threshold crossings do not establish formal statistical significance; no
  p-values or FWER/FDR multiple-comparison corrections are computed.
- Evaluating multiple variables and variable pairs simultaneously increases
  false-positive risk under the null hypothesis of no change.
- Pairwise Pearson correlation changes do not establish causal changes.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import math
from typing import Any, Literal

import numpy as np
import pandas as pd

from causaltwin.engine.simulator import OBSERVABLE_COLUMNS

RegimeStatus = Literal["STABLE", "CHANGE_DETECTED", "INSUFFICIENT_DATA"]
ShiftSeverity = Literal["LOW", "MEDIUM", "HIGH"]

DEFAULT_MONITORED_COLUMNS: tuple[str, ...] = tuple(
    col for col in OBSERVABLE_COLUMNS if col != "failure"
)


@dataclass(frozen=True)
class RegimeMonitorConfig:
    """Configuration thresholds and window rules for RegimeMonitor.

    Thresholds represent heuristic effect-size cutoffs rather than
    significance-level critical values.
    """

    columns: tuple[str, ...] | None = None
    min_observations: int = 30
    mean_shift_threshold: float = 0.50
    std_change_threshold: float = 0.35
    ks_stat_threshold: float = 0.15
    correlation_change_threshold: float = 0.20

    def __post_init__(self) -> None:
        if (
            isinstance(self.min_observations, bool)
            or not isinstance(self.min_observations, int)
            or self.min_observations < 3
        ):
            raise ValueError("min_observations must be an integer of at least 3.")

        for name, val in (
            ("mean_shift_threshold", self.mean_shift_threshold),
            ("std_change_threshold", self.std_change_threshold),
            ("ks_stat_threshold", self.ks_stat_threshold),
            ("correlation_change_threshold", self.correlation_change_threshold),
        ):
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite number.")

        if self.mean_shift_threshold <= 0.0:
            raise ValueError("mean_shift_threshold must be positive.")
        if self.std_change_threshold <= 0.0:
            raise ValueError("std_change_threshold must be positive.")
        if not 0.0 < self.ks_stat_threshold <= 1.0:
            raise ValueError("ks_stat_threshold must be in (0, 1].")
        if not 0.0 < self.correlation_change_threshold <= 2.0:
            raise ValueError("correlation_change_threshold must be in (0, 2].")


@dataclass(frozen=True)
class DistributionShiftFinding:
    """Detected univariate distribution change between reference and current windows.

    `effect_size` is the maximum threshold-normalized effect ratio across the
    triggered `shift_types`, or `None` when a triggered metric is mathematically
    infinite due to zero variance.
    """

    variable: str
    shift_types: tuple[str, ...]
    severity: ShiftSeverity
    effect_size: float | None
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the finding to a plain JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class RelationshipShiftFinding:
    """Detected pairwise correlation change between reference and current windows."""

    variables: tuple[str, str]
    severity: ShiftSeverity
    reference_correlation: float
    current_correlation: float
    correlation_difference: float
    direction_reversed: bool
    evidence: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the finding to a plain JSON-safe dictionary."""
        return asdict(self)


@dataclass(frozen=True)
class RegimeReport:
    """Structured report produced by RegimeMonitor.assess()."""

    status: RegimeStatus
    n_reference_rows: int
    n_current_rows: int
    monitored_columns: tuple[str, ...]
    skipped_columns: tuple[str, ...]
    distribution_changes: tuple[DistributionShiftFinding, ...]
    relationship_changes: tuple[RelationshipShiftFinding, ...]
    affected_variables: tuple[str, ...]
    skipped_relationships: tuple[dict[str, Any], ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the report to a plain JSON-safe dictionary."""
        return {
            "status": self.status,
            "n_reference_rows": self.n_reference_rows,
            "n_current_rows": self.n_current_rows,
            "monitored_columns": list(self.monitored_columns),
            "skipped_columns": list(self.skipped_columns),
            "distribution_changes": [item.to_dict() for item in self.distribution_changes],
            "relationship_changes": [item.to_dict() for item in self.relationship_changes],
            "skipped_relationships": list(self.skipped_relationships),
            "affected_variables": list(self.affected_variables),
        }


def _two_sample_ks_statistic(ref_vals: np.ndarray, cur_vals: np.ndarray) -> float:
    """Compute exact two-sample Kolmogorov-Smirnov statistic D in [0, 1]."""
    ref_sorted = np.sort(ref_vals)
    cur_sorted = np.sort(cur_vals)
    grid = np.concatenate((ref_sorted, cur_sorted))
    cdf_ref = np.searchsorted(ref_sorted, grid, side="right") / float(len(ref_sorted))
    cdf_cur = np.searchsorted(cur_sorted, grid, side="right") / float(len(cur_sorted))
    return float(np.max(np.abs(cdf_ref - cdf_cur)))


def _is_valid_numeric_series(series: pd.Series) -> bool:
    """Return True if series is numeric and not boolean."""
    return bool(
        not pd.api.types.is_bool_dtype(series.dtype)
        and pd.api.types.is_numeric_dtype(series.dtype)
    )


def _classify_severity(ratio: float | None) -> ShiftSeverity:
    """Map normalized threshold exceedance ratio (or None for infinite) to severity."""
    if ratio is None or ratio >= 2.5:
        return "HIGH"
    if ratio >= 1.5:
        return "MEDIUM"
    return "LOW"


class RegimeMonitor:
    """Deterministic, read-only statistical monitor comparing reference vs. current windows.

    Note: Threshold crossings indicate heuristic effect-size differences, not
    formal p-value significance or causal mechanism changes.
    """

    def __init__(self, config: RegimeMonitorConfig | None = None) -> None:
        self.config = config if config is not None else RegimeMonitorConfig()

    def _select_columns(
        self, reference: pd.DataFrame, current: pd.DataFrame
    ) -> tuple[tuple[str, ...], tuple[str, ...]]:
        """Identify shared numeric columns to monitor and non-numeric/missing columns to skip."""
        if self.config.columns is not None:
            candidates = list(self.config.columns)
        else:
            shared = [
                c
                for c in DEFAULT_MONITORED_COLUMNS
                if c in reference.columns and c in current.columns
            ]
            if not shared:
                shared = [c for c in reference.columns if c in current.columns]
            candidates = shared

        monitored: list[str] = []
        skipped: list[str] = []
        for col in candidates:
            if col not in reference.columns or col not in current.columns:
                skipped.append(str(col))
                continue
            ref_obj = reference[col]
            cur_obj = current[col]
            if isinstance(ref_obj, pd.DataFrame) or isinstance(cur_obj, pd.DataFrame):
                skipped.append(str(col))
                continue
            if _is_valid_numeric_series(ref_obj) and _is_valid_numeric_series(cur_obj):
                monitored.append(str(col))
            else:
                skipped.append(str(col))

        return tuple(monitored), tuple(skipped)

    def assess(self, reference: pd.DataFrame, current: pd.DataFrame) -> RegimeReport:
        """Compare current telemetry window against an explicit reference window."""
        if not isinstance(reference, pd.DataFrame) or not isinstance(current, pd.DataFrame):
            raise TypeError("reference and current must both be pandas DataFrames.")

        n_ref_rows = int(len(reference))
        n_cur_rows = int(len(current))
        monitored_cols, skipped_cols = self._select_columns(reference, current)

        if (
            n_ref_rows < self.config.min_observations
            or n_cur_rows < self.config.min_observations
            or not monitored_cols
        ):
            return RegimeReport(
                status="INSUFFICIENT_DATA",
                n_reference_rows=n_ref_rows,
                n_current_rows=n_cur_rows,
                monitored_columns=monitored_cols,
                skipped_columns=skipped_cols,
                distribution_changes=(),
                relationship_changes=(),
                affected_variables=(),
            )

        ref_arrays: dict[str, np.ndarray] = {}
        cur_arrays: dict[str, np.ndarray] = {}
        valid_cols: list[str] = []
        dist_changes: list[DistributionShiftFinding] = []

        for col in monitored_cols:
            ref_arr = reference[col].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            cur_arr = current[col].to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            ref_fin = ref_arr[np.isfinite(ref_arr)]
            cur_fin = cur_arr[np.isfinite(cur_arr)]

            if (
                len(ref_fin) < self.config.min_observations
                or len(cur_fin) < self.config.min_observations
            ):
                continue

            valid_cols.append(col)
            ref_arrays[col] = ref_arr
            cur_arrays[col] = cur_arr

            ref_mean = float(np.mean(ref_fin))
            cur_mean = float(np.mean(cur_fin))
            mean_diff = cur_mean - ref_mean

            ref_std = float(np.std(ref_fin, ddof=1))
            cur_std = float(np.std(cur_fin, ddof=1))
            pooled_var = (
                (len(ref_fin) - 1) * (ref_std ** 2)
                + (len(cur_fin) - 1) * (cur_std ** 2)
            ) / float(len(ref_fin) + len(cur_fin) - 2)
            pooled_std = float(np.sqrt(max(pooled_var, 0.0)))

            zero_var_notes: list[str] = []
            std_mean_diff: float | None
            if pooled_std > 1e-12:
                std_mean_diff = float(abs(mean_diff) / pooled_std)
            elif abs(mean_diff) <= 1e-12:
                std_mean_diff = 0.0
            else:
                std_mean_diff = None
                zero_var_notes.append("zero_pooled_variance_mean_shift")

            rel_std_change: float | None
            if ref_std > 1e-12:
                rel_std_change = float(abs(cur_std - ref_std) / ref_std)
            elif cur_std <= 1e-12:
                rel_std_change = 0.0
            else:
                rel_std_change = None
                zero_var_notes.append("zero_reference_variance_std_expansion")

            ks_stat = _two_sample_ks_statistic(ref_fin, cur_fin)

            shift_types: list[str] = []
            ratios: list[float] = []
            has_infinite_effect = False

            if std_mean_diff is None:
                shift_types.append("mean")
                has_infinite_effect = True
            elif std_mean_diff >= self.config.mean_shift_threshold:
                shift_types.append("mean")
                ratios.append(std_mean_diff / self.config.mean_shift_threshold)

            if rel_std_change is None:
                shift_types.append("std")
                has_infinite_effect = True
            elif rel_std_change >= self.config.std_change_threshold:
                shift_types.append("std")
                ratios.append(rel_std_change / self.config.std_change_threshold)

            if ks_stat >= self.config.ks_stat_threshold:
                shift_types.append("distribution_shape")
                ratios.append(ks_stat / self.config.ks_stat_threshold)

            if shift_types:
                max_ratio: float | None = None if has_infinite_effect else float(max(ratios))
                evidence: dict[str, Any] = {
                    "n_reference": int(len(ref_fin)),
                    "n_current": int(len(cur_fin)),
                    "ref_mean": ref_mean,
                    "cur_mean": cur_mean,
                    "mean_diff": mean_diff,
                    "standardized_mean_diff": std_mean_diff,
                    "ref_std": ref_std,
                    "cur_std": cur_std,
                    "rel_std_change": rel_std_change,
                    "ks_statistic": ks_stat,
                }
                if zero_var_notes:
                    evidence["zero_variance_condition"] = ",".join(zero_var_notes)

                dist_changes.append(
                    DistributionShiftFinding(
                        variable=col,
                        shift_types=tuple(shift_types),
                        severity=_classify_severity(max_ratio),
                        effect_size=max_ratio,
                        evidence=evidence,
                    )
                )

        if not valid_cols:
            return RegimeReport(
                status="INSUFFICIENT_DATA",
                n_reference_rows=n_ref_rows,
                n_current_rows=n_cur_rows,
                monitored_columns=monitored_cols,
                skipped_columns=skipped_cols,
                distribution_changes=(),
                relationship_changes=(),
                affected_variables=(),
            )

        rel_changes: list[RelationshipShiftFinding] = []
        skipped_rels: list[dict[str, Any]] = []
        for idx_a in range(len(valid_cols)):
            for idx_b in range(idx_a + 1, len(valid_cols)):
                col_a = valid_cols[idx_a]
                col_b = valid_cols[idx_b]

                ref_mask = np.isfinite(ref_arrays[col_a]) & np.isfinite(ref_arrays[col_b])
                cur_mask = np.isfinite(cur_arrays[col_a]) & np.isfinite(cur_arrays[col_b])

                n_pair_ref = int(np.sum(ref_mask))
                n_pair_cur = int(np.sum(cur_mask))
                if (
                    n_pair_ref < self.config.min_observations
                    or n_pair_cur < self.config.min_observations
                ):
                    skipped_rels.append(
                        {
                            "variables": [col_a, col_b],
                            "reason": "insufficient_pairwise_observations",
                            "n_reference": n_pair_ref,
                            "n_current": n_pair_cur,
                        }
                    )
                    continue

                ra_sub = ref_arrays[col_a][ref_mask]
                rb_sub = ref_arrays[col_b][ref_mask]
                ca_sub = cur_arrays[col_a][cur_mask]
                cb_sub = cur_arrays[col_b][cur_mask]

                zero_var_cols = [
                    name
                    for name, arr in (
                        (f"reference.{col_a}", ra_sub),
                        (f"reference.{col_b}", rb_sub),
                        (f"current.{col_a}", ca_sub),
                        (f"current.{col_b}", cb_sub),
                    )
                    if float(np.std(arr, ddof=1)) <= 1e-12
                ]
                if zero_var_cols:
                    skipped_rels.append(
                        {
                            "variables": [col_a, col_b],
                            "reason": "zero_variance_in_window",
                            "constant_series": zero_var_cols,
                        }
                    )
                    continue

                r_ref = float(np.corrcoef(ra_sub, rb_sub)[0, 1])
                r_cur = float(np.corrcoef(ca_sub, cb_sub)[0, 1])
                corr_diff = r_cur - r_ref
                abs_diff = abs(corr_diff)
                reversed_dir = (r_ref * r_cur) < 0.0

                if abs_diff >= self.config.correlation_change_threshold:
                    rel_changes.append(
                        RelationshipShiftFinding(
                            variables=(col_a, col_b),
                            severity=_classify_severity(
                                abs_diff / self.config.correlation_change_threshold
                            ),
                            reference_correlation=r_ref,
                            current_correlation=r_cur,
                            correlation_difference=corr_diff,
                            direction_reversed=reversed_dir,
                            evidence={
                                "n_reference": n_pair_ref,
                                "n_current": n_pair_cur,
                                "abs_difference": abs_diff,
                            },
                        )
                    )

        affected_set: set[str] = {item.variable for item in dist_changes}
        for rel in rel_changes:
            affected_set.update(rel.variables)

        status: RegimeStatus = (
            "CHANGE_DETECTED" if (dist_changes or rel_changes) else "STABLE"
        )
        return RegimeReport(
            status=status,
            n_reference_rows=n_ref_rows,
            n_current_rows=n_cur_rows,
            monitored_columns=monitored_cols,
            skipped_columns=skipped_cols,
            distribution_changes=tuple(dist_changes),
            relationship_changes=tuple(rel_changes),
            affected_variables=tuple(sorted(affected_set)),
            skipped_relationships=tuple(skipped_rels),
        )
