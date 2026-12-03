"""Offline causal-effect evaluation harness for CausalEffectEstimator."""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections import Counter
from collections.abc import Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from causaltwin._windows import assess_row_window_boundaries
from causaltwin.discovery import (
    DISCOVERY_COLUMNS,
    CausalDiscoveryEngine,
    DiscoveredEdge,
    DiscoveryConfig,
    DiscoveryReport,
)
from causaltwin.engine import FactorySimulator, SimulatorConfig
from causaltwin.monitoring import RegimeMonitor, TelemetryQualityMonitor
from causaltwin.scm import (
    CausalEffectEstimate,
    CausalEffectEstimator,
    EffectEstimatorConfig,
    InterventionIdentificationResult,
    InterventionIdentifier,
    PartialSCM,
    SCMBuilder,
)

ORACLE_DELTA_COLUMNS: dict[str, str] = {
    "temperature": "delta_temperature_mean",
    "failure": "delta_failure_rate",
}
EXPECTED_ABSTENTION_CATEGORIES = (
    "data_quality",
    "discovery",
    "identification",
    "orientation",
    "graph_support",
    "support",
    "stationarity",
    "insufficient_data",
)


@dataclass(frozen=True)
class InterventionEvalSpec:
    """Single intervention-outcome pair to evaluate against the simulator oracle."""

    treatment: str
    target_value: float
    outcome: str
    expected_abstention_category: str | None = None

    def __post_init__(self) -> None:
        if self.outcome not in ORACLE_DELTA_COLUMNS:
            raise ValueError(
                f"Unsupported outcome {self.outcome!r}; expected one of {sorted(ORACLE_DELTA_COLUMNS)}."
            )
        if not math.isfinite(self.target_value):
            raise ValueError("target_value must be finite.")
        if (
            self.expected_abstention_category is not None
            and self.expected_abstention_category
            not in EXPECTED_ABSTENTION_CATEGORIES
        ):
            raise ValueError(
                "Unsupported expected_abstention_category; expected one of "
                f"{EXPECTED_ABSTENTION_CATEGORIES}."
            )


DEFAULT_INTERVENTION_SPECS: tuple[InterventionEvalSpec, ...] = (
    InterventionEvalSpec("machine_load_setpoint", 0.25, "temperature"),
    InterventionEvalSpec("machine_load_setpoint", 0.25, "failure"),
    InterventionEvalSpec(
        "coolant_setpoint", 38.0, "temperature", expected_abstention_category="support"
    ),
    InterventionEvalSpec("coolant_setpoint", 38.0, "failure"),
)


def _single_regime_oracle_config(
    sim_config: SimulatorConfig,
    regime_label: str,
    n_samples: int,
) -> SimulatorConfig:
    """Build the simulator configuration matching the selected evaluation window."""
    if regime_label == "pre_shift":
        return replace(
            sim_config,
            n_observations=n_samples,
            regime_shift_timestep=n_samples,
        )
    if regime_label == "post_shift":
        return replace(
            sim_config,
            n_observations=n_samples,
            regime_shift_timestep=0,
        )
    if regime_label == "full_transition":
        if n_samples != sim_config.n_observations:
            raise ValueError(
                "A full-transition oracle requires the configured full observation count."
            )
        return sim_config
    raise ValueError(f"Unsupported regime_label {regime_label!r}.")


def _compare_conditional_cooling_slopes(
    pre_shift: pd.DataFrame,
    post_shift: pd.DataFrame,
    *,
    block_length: int = 100,
    n_bootstrap: int = 500,
    confidence_level: float = 0.95,
    min_observations: int = 30,
    max_condition_number: float = 1e10,
    min_bootstrap_success_rate: float = 0.8,
    seed: int = 42,
) -> dict[str, Any]:
    """Compare conditional observational coolant-flow/temperature associations.

    The coolant-flow coefficient comes from an OLS model of temperature on an
    intercept, observed machine load, and coolant flow. Moving-block bootstrap
    intervals preserve short-range ordering within each regime window. These
    are descriptive conditional associations, not causal effects.
    """
    if (
        isinstance(block_length, bool)
        or not isinstance(block_length, int)
        or block_length < 1
    ):
        raise ValueError("block_length must be a positive integer.")
    if (
        isinstance(n_bootstrap, bool)
        or not isinstance(n_bootstrap, int)
        or n_bootstrap < 20
    ):
        raise ValueError("n_bootstrap must be an integer of at least 20.")
    if (
        isinstance(min_observations, bool)
        or not isinstance(min_observations, int)
        or min_observations < 4
    ):
        raise ValueError("min_observations must be an integer of at least 4.")
    if (
        isinstance(confidence_level, bool)
        or not isinstance(confidence_level, (int, float))
        or not math.isfinite(float(confidence_level))
        or not 0.0 < confidence_level < 1.0
    ):
        raise ValueError("confidence_level must be finite and between 0 and 1.")
    if (
        isinstance(max_condition_number, bool)
        or not isinstance(max_condition_number, (int, float))
        or not math.isfinite(float(max_condition_number))
        or max_condition_number <= 1.0
    ):
        raise ValueError("max_condition_number must be finite and greater than 1.")
    if (
        isinstance(min_bootstrap_success_rate, bool)
        or not isinstance(min_bootstrap_success_rate, (int, float))
        or not math.isfinite(float(min_bootstrap_success_rate))
        or not 0.0 < min_bootstrap_success_rate <= 1.0
    ):
        raise ValueError("min_bootstrap_success_rate must be in (0, 1].")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer.")

    required_columns = ("machine_load", "coolant_flow", "temperature")
    for window_name, window in (("pre_shift", pre_shift), ("post_shift", post_shift)):
        if not isinstance(window, pd.DataFrame):
            raise TypeError(f"{window_name} must be a pandas DataFrame.")
        if not window.columns.is_unique:
            raise ValueError(f"{window_name} must have unique column names.")
        missing = [
            column for column in required_columns if column not in window.columns
        ]
        if missing:
            raise ValueError(f"{window_name} is missing required columns: {missing}.")
        for column in required_columns:
            series = window[column]
            if (
                not pd.api.types.is_numeric_dtype(series.dtype)
                or pd.api.types.is_bool_dtype(series.dtype)
                or pd.api.types.is_complex_dtype(series.dtype)
            ):
                raise ValueError(
                    f"{window_name}.{column} must contain real numeric values."
                )

    def numeric_window(window: pd.DataFrame) -> tuple[dict[str, np.ndarray], int]:
        values = {
            column: window[column].to_numpy(
                dtype=np.float64, na_value=np.nan, copy=False
            )
            for column in required_columns
        }
        finite_mask = np.ones(len(window), dtype=bool)
        for array in values.values():
            finite_mask &= np.isfinite(array)
        return values, int(np.sum(finite_mask))

    pre_values, pre_n_valid = numeric_window(pre_shift)
    post_values, post_n_valid = numeric_window(post_shift)
    result: dict[str, Any] = {
        "diagnostic": "conditional_observational_association",
        "interpretation": (
            "Conditional observational associations are descriptive and do not "
            "establish causality."
        ),
        "method": "ols_adjusted_for_machine_load_with_moving_block_bootstrap",
        "status": "INSUFFICIENT_DATA",
        "pre_shift": {
            "n_rows": len(pre_shift),
            "n_valid": pre_n_valid,
            "coolant_flow_coefficient": None,
            "confidence_interval": None,
        },
        "post_shift": {
            "n_rows": len(post_shift),
            "n_valid": post_n_valid,
            "coolant_flow_coefficient": None,
            "confidence_interval": None,
        },
        "coefficient_difference": None,
        "coefficient_difference_definition": "post_shift_minus_pre_shift",
        "coefficient_difference_interval": None,
        "confidence_level": float(confidence_level),
        "block_length": block_length,
        "replicate_count": n_bootstrap,
        "successful_replicate_count": 0,
        "reason": None,
    }

    if min(pre_n_valid, post_n_valid) < min_observations:
        result["reason"] = "insufficient_finite_observations"
        return result
    if min(pre_n_valid, post_n_valid) < block_length:
        result["reason"] = "block_length_exceeds_valid_observations"
        return result

    def fit_coefficient(
        values: dict[str, np.ndarray],
    ) -> tuple[float | None, str | None]:
        finite_mask = np.ones(len(values["temperature"]), dtype=bool)
        for array in values.values():
            finite_mask &= np.isfinite(array)
        if int(np.sum(finite_mask)) < min_observations:
            return None, "insufficient_finite_observations"
        finite_values = {
            column: array[finite_mask] for column, array in values.items()
        }
        design = np.column_stack(
            (
                np.ones(len(finite_values["temperature"]), dtype=np.float64),
                finite_values["machine_load"],
                finite_values["coolant_flow"],
            )
        )
        try:
            if np.linalg.matrix_rank(design) < design.shape[1]:
                return None, "rank_deficient_regression"
            condition_number = float(np.linalg.cond(design))
            if (
                not math.isfinite(condition_number)
                or condition_number > max_condition_number
            ):
                return None, "ill_conditioned_regression"
            coefficients = np.linalg.lstsq(
                design, finite_values["temperature"], rcond=None
            )[0]
        except np.linalg.LinAlgError:
            return None, "regression_linear_algebra_failure"
        if not np.all(np.isfinite(coefficients)):
            return None, "non_finite_regression_coefficients"
        return float(coefficients[2]), None

    pre_coefficient, pre_error = fit_coefficient(pre_values)
    post_coefficient, post_error = fit_coefficient(post_values)
    result["pre_shift"]["coolant_flow_coefficient"] = pre_coefficient
    result["post_shift"]["coolant_flow_coefficient"] = post_coefficient
    if pre_error is not None or post_error is not None:
        result["status"] = "UNSTABLE_REGRESSION"
        result["reason"] = {
            "pre_shift": pre_error,
            "post_shift": post_error,
        }
        return result

    if pre_coefficient is None or post_coefficient is None:
        result["status"] = "UNSTABLE_REGRESSION"
        result["reason"] = "regression_coefficient_unavailable"
        return result
    coefficient_difference = post_coefficient - pre_coefficient
    result["coefficient_difference"] = coefficient_difference

    rng = np.random.default_rng(seed)

    def resample_blocks(values: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        n_rows = len(values["temperature"])
        n_blocks = math.ceil(n_rows / block_length)
        starts = rng.integers(0, n_rows - block_length + 1, size=n_blocks)
        indices = np.concatenate(
            [np.arange(start, start + block_length) for start in starts]
        )[:n_rows]
        return {column: array[indices] for column, array in values.items()}

    pre_bootstrap: list[float] = []
    post_bootstrap: list[float] = []
    for _ in range(n_bootstrap):
        pre_sample, pre_sample_error = fit_coefficient(resample_blocks(pre_values))
        post_sample, post_sample_error = fit_coefficient(resample_blocks(post_values))
        if (
            pre_sample_error is not None
            or post_sample_error is not None
            or pre_sample is None
            or post_sample is None
        ):
            continue
        pre_bootstrap.append(pre_sample)
        post_bootstrap.append(post_sample)

    successful_replicates = len(pre_bootstrap)
    result["successful_replicate_count"] = successful_replicates
    required_successes = math.ceil(n_bootstrap * min_bootstrap_success_rate)
    if successful_replicates < required_successes:
        result["status"] = "UNSTABLE_BOOTSTRAP"
        result["reason"] = "minimum_bootstrap_success_rate_not_met"
        return result

    alpha = (1.0 - confidence_level) / 2.0
    quantiles = (alpha, 1.0 - alpha)
    difference_samples = np.asarray(post_bootstrap) - np.asarray(pre_bootstrap)
    result["pre_shift"]["confidence_interval"] = [
        float(value) for value in np.quantile(pre_bootstrap, quantiles)
    ]
    result["post_shift"]["confidence_interval"] = [
        float(value) for value in np.quantile(post_bootstrap, quantiles)
    ]
    result["coefficient_difference_interval"] = [
        float(value) for value in np.quantile(difference_samples, quantiles)
    ]
    result["status"] = "ESTIMATED"
    return result


def _compute_paired_oracle_contrast_df(
    sim_config: SimulatorConfig,
    *,
    regime_label: str,
    treatment: str,
    target_value: float,
    baseline_value: float,
    n_samples: int,
    n_repeats: int,
    base_seed: int,
    window_start_row: int | None = None,
    window_end_row: int | None = None,
) -> pd.DataFrame:
    """Run paired interventions and return selected-window outcome contrasts."""
    if (window_start_row is None) != (window_end_row is None):
        raise ValueError("Both oracle window bounds must be supplied together.")
    if window_start_row is None:
        ora_cfg = _single_regime_oracle_config(sim_config, regime_label, n_samples)
        run_count = n_samples
        start_row, end_row = 0, n_samples
    else:
        assert window_end_row is not None
        if not (
            0 <= window_start_row < window_end_row <= sim_config.n_observations
        ):
            raise ValueError("Oracle row bounds are outside the configured dataset.")
        if window_end_row - window_start_row != n_samples:
            raise ValueError(
                "Oracle sample count must match the selected window length."
            )
        ora_cfg = sim_config
        run_count = sim_config.n_observations
        start_row, end_row = window_start_row, window_end_row
    ora_sim = FactorySimulator(ora_cfg, seed=base_seed)

    rows: list[dict[str, float | int]] = []
    for idx in range(n_repeats):
        run_seed = base_seed + idx
        target_obs = ora_sim.run_paired(
            n_samples=run_count,
            interventions={treatment: target_value},
            seed=run_seed,
        )
        baseline_obs = ora_sim.run_paired(
            n_samples=run_count,
            interventions={treatment: baseline_value},
            seed=run_seed,
        )
        target_window = target_obs.iloc[start_row:end_row]
        baseline_window = baseline_obs.iloc[start_row:end_row]
        rows.append(
            {
                "repeat": idx,
                "seed": run_seed,
                "delta_temperature_mean": float(
                    target_window["temperature"].mean()
                    - baseline_window["temperature"].mean()
                ),
                "delta_failure_rate": float(
                    target_window["failure"].mean()
                    - baseline_window["failure"].mean()
                ),
            }
        )
    return pd.DataFrame(rows)


def _selected_window(
    data: pd.DataFrame, discovery_report: DiscoveryReport
) -> pd.DataFrame:
    start = discovery_report.window_start_row
    end = discovery_report.window_end_row
    if start is None and end is None:
        return data
    if start is None or end is None or not 0 <= start < end <= len(data):
        raise ValueError("Discovery report contains invalid evaluation window bounds.")
    return data.iloc[start:end]


def _identification_abstention_category(
    identification: InterventionIdentificationResult,
) -> str:
    if identification.status == "IDENTIFIED" and identification.rigour == "FORMAL":
        return "identification"
    text = " ".join(identification.reasoning).lower()
    if any(token in text for token in ("orientation", "oriented", "amenable", "visible")):
        return "orientation"
    return "identification"


def _estimator_abstention_category(estimate: CausalEffectEstimate) -> str:
    text = " ".join(estimate.reasoning).lower()
    if "support" in text or "outside observed treatment range" in text:
        return "support"
    if "no possibly directed path" in text or "missing adjacency" in text:
        return "graph_support"
    if "stationarity" in text or "single-regime" in text:
        return "stationarity"
    if (
        "insufficient" in text
        or "missing data" in text
        or "missing values" in text
        or "constant" in text
        or "rank-deficient" in text
        or "singular" in text
    ):
        return "insufficient_data"
    return "other"


def evaluate_single_intervention(
    window_df: pd.DataFrame,
    *,
    regime_label: str,
    discovery_report: DiscoveryReport,
    scm: PartialSCM,
    spec: InterventionEvalSpec,
    oracle_obs_df: pd.DataFrame,
    identifier: InterventionIdentifier,
    estimator: CausalEffectEstimator,
    estimand_alignment: str = "ALIGNED_DO_CONTRAST",
    single_regime_confirmed: bool = True,
    temporal_continuity_confirmed: bool = True,
    graph_source: str = "constructed_pag_fixture",
    discovery_stage_status: str = "SKIPPED",
) -> dict[str, Any]:
    """Evaluate one case using the same preflight order as production orchestration."""
    if spec.outcome not in ORACLE_DELTA_COLUMNS:
        raise ValueError(f"Unsupported oracle outcome {spec.outcome!r}.")

    selected_window = _selected_window(window_df, discovery_report)
    started = time.perf_counter()
    identification: InterventionIdentificationResult = identifier.identify(
        scm, discovery_report, spec.treatment, spec.outcome, effect_type="total"
    )
    identification_runtime = float(time.perf_counter() - started)

    oracle_col = ORACLE_DELTA_COLUMNS[spec.outcome]
    oracle_vals = oracle_obs_df[oracle_col].to_numpy(dtype=np.float64)
    oracle_effect = float(np.mean(oracle_vals))
    oracle_std = float(np.std(oracle_vals, ddof=1)) if len(oracle_vals) > 1 else 0.0

    failure_count = (
        int(np.sum(selected_window["failure"].to_numpy() == 1))
        if "failure" in selected_window.columns
        else 0
    )

    expected_categories: set[str] = set()
    if spec.expected_abstention_category is not None:
        expected_categories.add(spec.expected_abstention_category)
    if not single_regime_confirmed:
        expected_categories.add("stationarity")

    estimate: CausalEffectEstimate | None = None
    first_blocking_stage: str | None = None
    first_blocking_reason: str | None = None
    path_status = "NOT_REACHED"
    stationarity_status = "NOT_REACHED"
    estimation_status = "SKIPPED"

    if identification.status != "IDENTIFIED":
        first_blocking_stage = "identification"
        first_blocking_reason = "; ".join(identification.reasoning)
    elif identification.rigour != "FORMAL":
        first_blocking_stage = "identification_preflight"
        first_blocking_reason = "Formal identification is required."
    elif identification.effect_type != "total":
        first_blocking_stage = "identification_preflight"
        first_blocking_reason = "Only total effects are supported."
    elif identification.adjustment_set is None:
        first_blocking_stage = "identification_preflight"
        first_blocking_reason = "No valid adjustment set was returned."
    else:
        if identification.possibly_directed_path_exists is False:
            path_status = "ABSTAINED"
            first_blocking_stage = "path_preflight"
            first_blocking_reason = (
                "The PAG has no possibly directed treatment-to-outcome path."
            )
        else:
            path_status = "PASSED"
            if not single_regime_confirmed:
                stationarity_status = "ABSTAINED"
                first_blocking_stage = "stationarity_preflight"
                first_blocking_reason = (
                    "Single-regime stationarity was not explicitly confirmed."
                )
            else:
                stationarity_status = "PASSED"
                estimation_started = time.perf_counter()
                estimate = estimator.estimate(
                    window_df,
                    identification,
                    scm,
                    target_value=spec.target_value,
                    baseline_value=None,
                    single_regime_confirmed=single_regime_confirmed,
                    temporal_continuity_confirmed=temporal_continuity_confirmed,
                    discovery_report=discovery_report,
                )
                identification_runtime += float(
                    time.perf_counter() - estimation_started
                )
                if estimate.status == "ESTIMATED" and estimate.estimated_effect is not None:
                    estimation_status = "ESTIMATED"
                else:
                    estimation_status = "ABSTAINED"
                    first_blocking_stage = "estimator"
                    first_blocking_reason = "; ".join(estimate.reasoning)

    case_status = (
        "ESTIMATED" if estimation_status == "ESTIMATED" else "ABSTAINED"
    )
    estimate_reached = estimate is not None
    actual_abstention_category: str | None = None
    if first_blocking_stage == "identification":
        actual_abstention_category = _identification_abstention_category(
            identification
        )
    elif first_blocking_stage == "identification_preflight":
        actual_abstention_category = "identification"
    elif first_blocking_stage == "path_preflight":
        actual_abstention_category = "graph_support"
    elif first_blocking_stage == "stationarity_preflight":
        actual_abstention_category = "stationarity"
    elif first_blocking_stage == "estimator" and estimate is not None:
        actual_abstention_category = _estimator_abstention_category(estimate)

    est_effect: float | None = (
        float(estimate.estimated_effect)
        if estimate is not None and estimate.status == "ESTIMATED"
        and estimate.estimated_effect is not None
        else None
    )
    if est_effect is not None:
        if estimand_alignment == "ALIGNED_DO_CONTRAST":
            abs_error: float | None = float(abs(est_effect - oracle_effect))
            signed_error: float | None = float(est_effect - oracle_effect)
            if estimate.ci_lower is not None and estimate.ci_upper is not None:
                ci_contains: bool | None = bool(
                    estimate.ci_lower <= oracle_effect <= estimate.ci_upper
                )
                ci_width: float | None = float(estimate.ci_upper - estimate.ci_lower)
            else:
                ci_contains = None
                ci_width = None
        else:
            abs_error = None
            signed_error = None
            ci_contains = None
            ci_width = (
                float(estimate.ci_upper - estimate.ci_lower)
                if estimate is not None
                and estimate.ci_lower is not None
                and estimate.ci_upper is not None
                else None
            )
    else:
        abs_error = None
        signed_error = None
        ci_contains = None
        ci_width = None

    estimand_note = (
        "The observational estimator (baseline_value=None) and oracle target the contrast "
        "E[Y | do(X=target_value)] - E[Y | do(X=mean_observed_X)] over the same "
        "selected-window population and simulator regime configuration. This case uses "
        f"graph source {graph_source!r}; constructed PAG results are gate-isolation evidence, "
        "not evidence of discovery recovery. Oracle replicates use common stage-specific "
        "random streams; Monte Carlo uncertainty is separate from the estimator interval."
        if estimand_alignment == "ALIGNED_DO_CONTRAST"
        else "Estimator and oracle contrasts are marked non-aligned; error and CI coverage are suppressed."
    )

    identification_blocked = first_blocking_stage in (
        "identification",
        "identification_preflight",
    )
    if not expected_categories:
        scoring_status = "NOT_APPLICABLE"
        unscored_reason = None
    elif (
        case_status == "ESTIMATED"
        or actual_abstention_category in expected_categories
    ):
        scoring_status = "SCORED"
        unscored_reason = None
    else:
        scoring_status = "UNSCORED"
        unscored_reason = (
            "The expected gate was not reached; first blocking stage was "
            f"{first_blocking_stage or 'none'}."
        )
    stages = {
        "data_quality": {"status": "PASSED", "result_status": "PASS"},
        "discovery": {
            "status": discovery_stage_status,
            "result_status": (
                "NOT_RUN"
                if discovery_stage_status == "SKIPPED"
                else discovery_report.status
            ),
            "graph_source": graph_source,
        },
        "partial_scm": {"status": "COMPLETED", "result_status": scm.status},
        "identification": {
            "status": (
                "ABSTAINED" if identification_blocked else "COMPLETED"
            ),
            "result_status": identification.status,
            "rigour": identification.rigour,
        },
        "path_preflight": {
            "status": path_status,
            "possibly_directed_path_exists": identification.possibly_directed_path_exists,
        },
        "stationarity_preflight": {
            "status": stationarity_status,
            "single_regime_confirmed": single_regime_confirmed,
        },
        "estimation": {
            "status": estimation_status,
            "result_status": estimate.status if estimate is not None else None,
            "estimator_invoked": estimate_reached,
            "reason": (
                "; ".join(estimate.reasoning)
                if estimate is not None and estimation_status == "ABSTAINED"
                else None
            ),
        },
    }

    # Keep the legacy result fields above for compatibility, while providing a
    # single explicit gate summary whose statuses describe whether each gate
    # actually ran. The ordered checks are: identification, formal/total-effect
    # preflight, possible path, stationarity confirmation, then estimator.
    identification_ok = (
        identification.status == "IDENTIFIED"
        and identification.rigour == "FORMAL"
        and identification.effect_type == "total"
        and identification.adjustment_set is not None
    )
    if identification.status != "IDENTIFIED":
        identification_gate_status = "FAILED"
        identification_gate_reason = "; ".join(identification.reasoning) or identification.status
    elif not identification_ok:
        identification_gate_status = "FAILED"
        identification_gate_reason = (
            "Formal total-effect identification with a valid adjustment set is required."
        )
    else:
        identification_gate_status = "PASSED"
        identification_gate_reason = None

    if not identification_ok:
        path_gate_status = "NOT_REACHED"
        path_gate_reason = None
    elif identification.possibly_directed_path_exists is False:
        path_gate_status = "FAILED"
        path_gate_reason = "The PAG has no possibly directed treatment-to-outcome path."
    elif identification.possibly_directed_path_exists is True:
        path_gate_status = "PASSED"
        path_gate_reason = None
    else:
        path_gate_status = "NOT_APPLICABLE"
        path_gate_reason = "The identifier did not report possible-path status."

    if path_gate_status != "PASSED":
        stationarity_gate_status = "NOT_REACHED"
        stationarity_gate_reason = None
    elif not single_regime_confirmed:
        stationarity_gate_status = "FAILED"
        stationarity_gate_reason = (
            "Single-regime stationarity was not explicitly confirmed."
        )
    else:
        stationarity_gate_status = "PASSED"
        stationarity_gate_reason = None

    if stationarity_gate_status != "PASSED":
        eligibility_status = "NOT_REACHED"
        eligibility_reason = None
        execution_status = "NOT_REACHED"
        execution_result = None
        execution_reason = None
    elif estimate is None:
        eligibility_status = "FAILED"
        eligibility_reason = "Estimator execution was eligible but no estimator result was returned."
        execution_status = "FAILED"
        execution_result = None
        execution_reason = eligibility_reason
    elif estimation_status == "ESTIMATED":
        eligibility_status = "PASSED"
        eligibility_reason = None
        execution_status = "PASSED"
        execution_result = "ESTIMATED"
        execution_reason = None
    else:
        eligibility_status = "FAILED"
        eligibility_reason = "; ".join(estimate.reasoning) or estimate.status
        execution_status = "PASSED"
        execution_result = "ABSTAINED"
        execution_reason = eligibility_reason

    explicit_outcomes = {
        "identification": {
            "status": identification_gate_status,
            "result_status": identification.status,
            "rigour": identification.rigour,
            "reason": identification_gate_reason,
            "reasoning": list(identification.reasoning),
            "adjustment_set": (
                list(identification.adjustment_set)
                if identification.adjustment_set is not None
                else None
            ),
        },
        "possible_path_preflight": {
            "status": path_gate_status,
            "possibly_directed_path_exists": identification.possibly_directed_path_exists,
            "reason": path_gate_reason,
        },
        "stationarity_preflight": {
            "status": stationarity_gate_status,
            "single_regime_confirmed": (
                single_regime_confirmed if path_gate_status == "PASSED" else None
            ),
            "confirmation_input": single_regime_confirmed,
            "reason": stationarity_gate_reason,
        },
        "estimator_eligibility": {
            "status": eligibility_status,
            "reason": eligibility_reason,
        },
        "estimator_execution": {
            "status": execution_status,
            "result_status": execution_result,
            "estimator_invoked": estimate is not None,
            "reason": execution_reason,
        },
        "final_case_outcome": {
            "status": "ESTIMATED" if estimation_status == "ESTIMATED" else "ABSTAINED",
            "first_stopping_stage": first_blocking_stage,
            "reason": first_blocking_reason,
            "estimated_effect": est_effect,
        },
    }

    return {
        "case_id": None,
        "track": "end_to_end" if graph_source == "discovered_from_telemetry" else "gate_isolation",
        "case_status": case_status,
        "first_blocking_stage": first_blocking_stage,
        "first_blocking_reason": first_blocking_reason,
        "stages": stages,
        "outcomes": explicit_outcomes,
        "graph_source": graph_source,
        "regime_label": regime_label,
        "window_bounds": [
            discovery_report.window_start_row or 0,
            discovery_report.window_end_row or len(window_df),
        ],
        "window_row_count": len(selected_window),
        "treatment": spec.treatment,
        "target_value": spec.target_value,
        "outcome": spec.outcome,
        "expected_abstention_category": spec.expected_abstention_category,
        "expected_abstention_categories": sorted(expected_categories),
        "scoring_status": scoring_status,
        "unscored_reason": unscored_reason,
        "identification_status": identification.status,
        "identification_rigour": identification.rigour,
        "possibly_directed_path_exists": identification.possibly_directed_path_exists,
        "estimation_status": estimation_status,
        "estimator_result_status": estimate.status if estimate is not None else None,
        "estimator_invoked": estimate_reached,
        "abstention_category": actual_abstention_category,
        "abstention_reason": (
            [first_blocking_reason] if first_blocking_reason is not None else []
        ),
        "correct_abstention": (
            case_status == "ABSTAINED"
            and actual_abstention_category is not None
            and actual_abstention_category in expected_categories
        ),
        "incorrect_estimate": (
            case_status == "ESTIMATED" and bool(expected_categories)
        ),
        "adjustment_set": (
            list(identification.adjustment_set)
            if identification.adjustment_set is not None
            else None
        ),
        "discovery_algorithm": discovery_report.algorithm,
        "ci_test": discovery_report.ci_test,
        "estimator_name": estimate.estimator_name if estimate is not None else None,
        "sample_count": (
            estimate.n_rows_used if estimate is not None else len(selected_window)
        ),
        "oracle_sample_count": len(selected_window),
        "failure_event_count": failure_count,
        "baseline_value": estimate.baseline_value if estimate is not None else None,
        "oracle_baseline_value": float(selected_window[spec.treatment].mean()),
        "estimated_effect": est_effect,
        "oracle_effect": oracle_effect,
        "oracle_repeat_std": oracle_std,
        "absolute_estimation_error": abs_error,
        "signed_estimation_error": signed_error,
        "ci_lower": estimate.ci_lower if estimate is not None else None,
        "ci_upper": estimate.ci_upper if estimate is not None else None,
        "confidence_interval_width": ci_width,
        "ci_contains_oracle": ci_contains,
        "oracle_comparison_status": (
            "COMPARABLE_ESTIMATE"
            if case_status == "ESTIMATED"
            and estimand_alignment == "ALIGNED_DO_CONTRAST"
            else (
                "ORACLE_REFERENCE_ONLY"
                if estimand_alignment == "ALIGNED_DO_CONTRAST"
                else "NON_COMPARABLE"
            )
        ),
        "bootstrap_method": estimate.bootstrap_method if estimate is not None else "none",
        "bootstrap_success_rate": estimate.bootstrap_success_rate if estimate is not None else None,
        "runtime_seconds": identification_runtime,
        "estimand_alignment": estimand_alignment,
        "estimand_note": estimand_note,
    }


def _summarize_effect_evaluations(results: Sequence[dict[str, Any]]) -> dict[str, Any]:
    attempted = len(results)
    estimated = [row for row in results if row["case_status"] == "ESTIMATED"]
    abstained = [row for row in results if row["case_status"] == "ABSTAINED"]
    skipped = [row for row in results if row["case_status"] == "SKIPPED"]
    errors = [
        float(row["absolute_estimation_error"])
        for row in estimated
        if row["absolute_estimation_error"] is not None
    ]
    signed_errors = [
        float(row["signed_estimation_error"])
        for row in estimated
        if row["signed_estimation_error"] is not None
    ]
    ci_rows = [
        row
        for row in estimated
        if row["ci_contains_oracle"] is not None
    ]
    ci_widths = [
        float(row["confidence_interval_width"])
        for row in estimated
        if row["confidence_interval_width"] is not None
    ]
    expected_cases = [
        row for row in results if row["expected_abstention_categories"]
    ]
    scored_expected_cases = [
        row
        for row in expected_cases
        if row["case_status"] == "ESTIMATED"
        or row["abstention_category"] in row["expected_abstention_categories"]
    ]
    correct_abstentions = sum(
        bool(row["correct_abstention"]) for row in scored_expected_cases
    )
    incorrect_estimates = sum(
        bool(row["incorrect_estimate"]) for row in scored_expected_cases
    )
    abstention_reasons = Counter(
        row["abstention_category"] or "unclassified"
        for row in abstained
    )
    abstention_details: dict[str, set[str]] = {}
    for row in abstained:
        category = row["abstention_category"] or "unclassified"
        abstention_details.setdefault(category, set()).update(
            str(reason) for reason in row["abstention_reason"]
        )

    def percentage(count: int, denominator: int) -> float | None:
        return float(100.0 * count / denominator) if denominator else None

    return {
        "attempted_evaluations": attempted,
        "estimated": len(estimated),
        "estimated_percentage": percentage(len(estimated), attempted),
        "abstained": len(abstained),
        "abstained_percentage": percentage(len(abstained), attempted),
        "skipped_cases": len(skipped),
        "skipped_estimations": sum(
            row.get("estimation_status") == "SKIPPED" for row in results
        ),
        "preflight_skipped_cases": sum(
            row.get("estimation_status") == "SKIPPED" for row in results
        ),
        "not_reached_estimations": sum(
            row.get("estimation_status") == "NOT_REACHED" for row in results
        ),
        "not_reached_cases": sum(
            row.get("estimation_status") == "NOT_REACHED" for row in results
        ),
        "first_blocking_stages": dict(
            sorted(
                Counter(
                    row["first_blocking_stage"]
                    for row in results
                    if row.get("first_blocking_stage") is not None
                ).items()
            )
        ),
        "comparable_estimate_count": len(errors),
        "mean_absolute_error": float(np.mean(errors)) if errors else None,
        "root_mean_squared_error": (
            float(np.sqrt(np.mean(np.square(signed_errors))))
            if signed_errors
            else None
        ),
        "confidence_interval_coverage_count": len(ci_rows),
        "confidence_interval_coverage": (
            float(np.mean([bool(row["ci_contains_oracle"]) for row in ci_rows]))
            if ci_rows
            else None
        ),
        "mean_confidence_interval_width": (
            float(np.mean(ci_widths)) if ci_widths else None
        ),
        "confidence_interval_width_count": len(ci_widths),
        "expected_abstention_case_count": len(expected_cases),
        "scored_expected_abstention_case_count": len(scored_expected_cases),
        "unscored_expected_abstention_case_count": (
            len(expected_cases) - len(scored_expected_cases)
        ),
        "unscored_expected_cases": [
            {
                "case_id": row.get("case_id"),
                "expected_gates": row["expected_abstention_categories"],
                "first_blocking_stage": row.get("first_blocking_stage"),
                "reason": row.get("unscored_reason"),
            }
            for row in expected_cases
            if row["case_status"] != "ESTIMATED"
            and row["abstention_category"]
            not in row["expected_abstention_categories"]
        ],
        "correct_abstention_count": correct_abstentions,
        "correct_abstention_rate": (
            float(correct_abstentions / len(scored_expected_cases))
            if scored_expected_cases
            else None
        ),
        "incorrect_estimate_count": incorrect_estimates,
        "incorrect_estimate_rate": (
            float(incorrect_estimates / len(scored_expected_cases))
            if scored_expected_cases
            else None
        ),
        "abstention_reasons_by_category": {
            category: {
                "count": abstention_reasons[category],
                "reasons": sorted(abstention_details.get(category, set())),
            }
            for category in sorted(abstention_reasons)
        },
        "mean_evaluation_pipeline_runtime_seconds": (
            float(np.mean([row["runtime_seconds"] for row in results]))
            if results
            else None
        ),
        "mean_discovery_runtime_seconds": (
            float(
                np.mean(
                    [
                        float(row["discovery_runtime_seconds"])
                        for row in results
                        if row.get("discovery_runtime_seconds") is not None
                    ]
                )
            )
            if any(row.get("discovery_runtime_seconds") is not None for row in results)
            else None
        ),
    }


def _data_quality_abstention(
    spec: InterventionEvalSpec,
    *,
    regime_label: str,
    start_row: int,
    end_row: int,
    quality_reason: str,
    runtime_seconds: float,
) -> dict[str, Any]:
    row = {
        "case_id": None,
        "track": "end_to_end",
        "case_status": "ABSTAINED",
        "first_blocking_stage": "data_quality",
        "first_blocking_reason": quality_reason,
        "stages": {
            "data_quality": {"status": "ABSTAINED", "result_status": "FAIL"},
            "discovery": {"status": "NOT_REACHED", "result_status": "NOT_RUN"},
            "partial_scm": {"status": "NOT_REACHED", "result_status": "NOT_RUN"},
            "identification": {"status": "NOT_REACHED", "result_status": "NOT_RUN"},
            "path_preflight": {"status": "NOT_REACHED"},
            "stationarity_preflight": {"status": "NOT_REACHED"},
            "estimation": {
                "status": "NOT_REACHED",
                "result_status": None,
                "estimator_invoked": False,
            },
        },
        "graph_source": "none",
        "regime_label": regime_label,
        "window_bounds": [start_row, end_row],
        "window_row_count": end_row - start_row,
        "treatment": spec.treatment,
        "target_value": spec.target_value,
        "outcome": spec.outcome,
        "expected_abstention_category": spec.expected_abstention_category,
        "expected_abstention_categories": ["data_quality"],
        "scoring_status": "SCORED",
        "unscored_reason": None,
        "identification_status": "NOT_REACHED",
        "identification_rigour": "NOT_RUN",
        "possibly_directed_path_exists": None,
        "estimation_status": "NOT_REACHED",
        "estimator_result_status": None,
        "estimator_invoked": False,
        "abstention_category": "data_quality",
        "abstention_reason": [quality_reason],
        "correct_abstention": True,
        "incorrect_estimate": False,
        "adjustment_set": None,
        "discovery_algorithm": None,
        "ci_test": None,
        "estimator_name": None,
        "sample_count": end_row - start_row,
        "oracle_sample_count": None,
        "failure_event_count": None,
        "baseline_value": None,
        "oracle_baseline_value": None,
        "estimated_effect": None,
        "oracle_effect": None,
        "oracle_repeat_std": None,
        "absolute_estimation_error": None,
        "signed_estimation_error": None,
        "ci_lower": None,
        "ci_upper": None,
        "confidence_interval_width": None,
        "ci_contains_oracle": None,
        "oracle_comparison_status": "NOT_COMPUTED",
        "bootstrap_method": "none",
        "bootstrap_success_rate": None,
        "runtime_seconds": runtime_seconds,
        "discovery_runtime_seconds": None,
        "estimand_alignment": "NOT_COMPUTED",
        "estimand_note": "Oracle comparison was skipped because telemetry quality failed.",
    }
    row["outcomes"] = {
        "identification": {"status": "NOT_REACHED", "result_status": "NOT_REACHED", "reason": None, "adjustment_set": None},
        "possible_path_preflight": {"status": "NOT_REACHED", "possibly_directed_path_exists": None, "reason": None},
        "stationarity_preflight": {"status": "NOT_REACHED", "single_regime_confirmed": None, "confirmation_input": None, "reason": None},
        "estimator_eligibility": {"status": "NOT_REACHED", "reason": None},
        "estimator_execution": {"status": "NOT_REACHED", "result_status": None, "estimator_invoked": False, "reason": None},
        "final_case_outcome": {"status": "ABSTAINED", "first_stopping_stage": "data_quality", "reason": quality_reason, "estimated_effect": None},
    }
    return row


def _discovery_or_scm_abstention(
    spec: InterventionEvalSpec,
    *,
    regime_label: str,
    start_row: int,
    end_row: int,
    discovery_report: DiscoveryReport,
    scm: PartialSCM,
    discovery_runtime_seconds: float,
    discovery_seed: int,
    estimator_seed: int,
    simulation_seed: int,
    oracle_seed: int,
    oracle_repeats: int,
    data_quality_status: str,
    within_window_regime_status: str,
    known_boundary_evidence: dict[str, Any],
    single_regime_confirmed: bool,
) -> dict[str, Any]:
    """Record discovery/SCM failure without entering identification or estimation."""
    discovery_failed = discovery_report.status != "SUCCESS"
    first_stage = "discovery" if discovery_failed else "partial_scm"
    first_reason = (
        f"Discovery did not succeed (status={discovery_report.status})."
        if discovery_failed
        else f"Partial SCM was unavailable (status={scm.status})."
    )
    row = _data_quality_abstention(
        spec,
        regime_label=regime_label,
        start_row=start_row,
        end_row=end_row,
        quality_reason=first_reason,
        runtime_seconds=discovery_runtime_seconds,
    )
    expected = set()
    if spec.expected_abstention_category is not None:
        expected.add(spec.expected_abstention_category)
    if not single_regime_confirmed:
        expected.add("stationarity")
    row.update(
        {
            "first_blocking_stage": first_stage,
            "first_blocking_reason": first_reason,
            "stages": {
                "data_quality": {
                    "status": "PASSED",
                    "result_status": data_quality_status,
                },
                "discovery": {
                    "status": "ABSTAINED" if discovery_failed else "COMPLETED",
                    "result_status": discovery_report.status,
                },
                "partial_scm": {
                    "status": "SKIPPED" if discovery_failed else "ABSTAINED",
                    "result_status": (
                        "NOT_REACHED" if discovery_failed else scm.status
                    ),
                },
                "identification": {
                    "status": "SKIPPED",
                    "result_status": "NOT_REACHED",
                },
                "path_preflight": {"status": "SKIPPED"},
                "stationarity_preflight": {"status": "SKIPPED"},
                "estimation": {
                    "status": "SKIPPED",
                    "result_status": None,
                    "estimator_invoked": False,
                },
            },
            "data_quality_status": data_quality_status,
            "within_window_regime_status": within_window_regime_status,
            "known_boundary_evidence": known_boundary_evidence,
            "case_status": "ABSTAINED",
            "track": "end_to_end",
            "graph_source": "discovered_from_telemetry",
            "expected_abstention_categories": sorted(expected),
            "scoring_status": "UNSCORED" if expected else "NOT_APPLICABLE",
            "unscored_reason": (
                "The expected gate was not reached; discovery/SCM prerequisites failed."
                if expected
                else None
            ),
            "identification_status": "SKIPPED",
            "identification_rigour": "NOT_REACHED",
            "estimation_status": "SKIPPED",
            "estimator_result_status": None,
            "estimator_invoked": False,
            "outcomes": {
                "identification": {"status": "NOT_REACHED", "result_status": "NOT_REACHED", "reason": None, "adjustment_set": None},
                "possible_path_preflight": {"status": "NOT_REACHED", "possibly_directed_path_exists": None, "reason": None},
                "stationarity_preflight": {"status": "NOT_REACHED", "single_regime_confirmed": None, "confirmation_input": None, "reason": None},
                "estimator_eligibility": {"status": "NOT_REACHED", "reason": None},
                "estimator_execution": {"status": "NOT_REACHED", "result_status": None, "estimator_invoked": False, "reason": None},
                "final_case_outcome": {"status": "ABSTAINED", "first_stopping_stage": first_stage, "reason": first_reason, "estimated_effect": None},
            },
            "abstention_category": "discovery",
            "abstention_reason": [first_reason],
            "correct_abstention": False,
            "discovery_algorithm": discovery_report.algorithm,
            "ci_test": discovery_report.ci_test,
            "discovery_runtime_seconds": discovery_runtime_seconds,
            "simulation_seed": simulation_seed,
            "oracle_seed": oracle_seed,
            "oracle_repeats": oracle_repeats,
            "discovery_seed": discovery_seed,
            "estimator_seed": estimator_seed,
            "oracle_comparison_status": "NOT_COMPUTED",
            "estimand_note": "Oracle comparison was skipped because discovery/SCM prerequisites failed.",
        }
    )
    row["outcomes"]["final_case_outcome"] = {
        "status": "ABSTAINED",
        "first_stopping_stage": first_stage,
        "reason": first_reason,
        "estimated_effect": None,
    }
    return row


def _run_gate_isolation_track(
    sim_config: SimulatorConfig,
    *,
    estimator_config: EffectEstimatorConfig,
    seed: int,
    oracle_repeats: int,
) -> dict[str, Any]:
    """Exercise estimator gates with constructed PAGs, separate from discovery results."""
    n_samples = 500
    gate_config = replace(
        sim_config,
        n_observations=n_samples,
        regime_shift_timestep=n_samples,
        random_seed=seed,
    )
    observed = FactorySimulator(gate_config, seed=seed).run_paired(seed=seed)

    load_edges = (
        DiscoveredEdge(
            "machine_load_setpoint",
            "machine_load",
            "TAIL",
            "ARROW",
            "machine_load_setpoint --> machine_load",
        ),
        DiscoveredEdge(
            "machine_load",
            "temperature",
            "TAIL",
            "ARROW",
            "machine_load --> temperature",
        ),
        DiscoveredEdge(
            "coolant_flow",
            "machine_load_setpoint",
            "CIRCLE",
            "ARROW",
            "coolant_flow o-> machine_load_setpoint",
        ),
    )
    coolant_edges = (
        DiscoveredEdge(
            "coolant_setpoint",
            "coolant_flow",
            "TAIL",
            "ARROW",
            "coolant_setpoint --> coolant_flow",
        ),
        DiscoveredEdge(
            "coolant_flow",
            "temperature",
            "TAIL",
            "ARROW",
            "coolant_flow --> temperature",
        ),
        DiscoveredEdge(
            "machine_load_setpoint",
            "coolant_setpoint",
            "CIRCLE",
            "ARROW",
            "machine_load_setpoint o-> coolant_setpoint",
        ),
    )

    def fixture_report(edges: tuple[DiscoveredEdge, ...]) -> DiscoveryReport:
        return DiscoveryReport(
            status="SUCCESS",
            algorithm="constructed_pag_fixture",
            ci_test="not_run",
            alpha=0.05,
            n_rows_input=n_samples,
            n_rows_used=n_samples,
            variables=DISCOVERY_COLUMNS,
            edges=edges,
            sampling_strategy="constructed_fixture",
            subsampled=False,
            regime_label="pre_shift",
            enforce_setpoint_tiers=False,
            assumptions=("Hand-constructed PAG supplied for gate isolation.",),
            limitations=(
                "This fixture is not a graph discovered from telemetry.",
            ),
        )

    load_report = fixture_report(load_edges)
    coolant_report = fixture_report(coolant_edges)
    builder = SCMBuilder()
    load_scm = builder.fit(observed, load_report)
    coolant_scm = builder.fit(observed, coolant_report)
    identifier = InterventionIdentifier()
    estimator = CausalEffectEstimator(estimator_config)
    cases: list[dict[str, Any]] = []
    gate_specs = (
        (
            "gate_valid_estimate_machine_load_to_temperature",
            load_report,
            load_scm,
            InterventionEvalSpec("machine_load_setpoint", 0.25, "temperature"),
            True,
        ),
        (
            "gate_support_abstention_coolant_to_temperature",
            coolant_report,
            coolant_scm,
            InterventionEvalSpec(
                "coolant_setpoint",
                38.0,
                "temperature",
                expected_abstention_category="support",
            ),
            True,
        ),
        (
            "gate_stationarity_preflight_machine_load_to_temperature",
            load_report,
            load_scm,
            InterventionEvalSpec(
                "machine_load_setpoint",
                0.25,
                "temperature",
                expected_abstention_category="stationarity",
            ),
            False,
        ),
    )
    for case_id, report, scm, spec, stationarity_confirmed in gate_specs:
        baseline = float(observed[spec.treatment].mean())
        oracle_df = _compute_paired_oracle_contrast_df(
            gate_config,
            regime_label="pre_shift",
            treatment=spec.treatment,
            target_value=spec.target_value,
            baseline_value=baseline,
            n_samples=n_samples,
            n_repeats=oracle_repeats,
            base_seed=seed,
        )
        row = evaluate_single_intervention(
            observed,
            regime_label="pre_shift",
            discovery_report=report,
            scm=scm,
            spec=spec,
            oracle_obs_df=oracle_df,
            identifier=identifier,
            estimator=estimator,
            estimand_alignment="ALIGNED_DO_CONTRAST",
            single_regime_confirmed=stationarity_confirmed,
            temporal_continuity_confirmed=True,
            graph_source="constructed_pag_fixture",
            discovery_stage_status="SKIPPED",
        )
        row["case_id"] = case_id
        row["track"] = "gate_isolation"
        row["simulation_seed"] = seed
        row["oracle_seed"] = seed
        row["oracle_repeats"] = oracle_repeats
        row["estimator_seed"] = estimator_config.seed
        row["discovery_seed"] = None
        row["data_quality_status"] = "PASS"
        row["discovery_runtime_seconds"] = None
        row["constructed_pag_edges"] = [
            edge.to_dict() for edge in report.edges
        ]
        row["fixture_description"] = (
            "Hand-constructed amenable PAG; this is not evidence that FCI/KCI "
            "recovered the fixture graph."
        )
        cases.append(row)

    return {
        "track_type": "constructed_pag_gate_isolation",
        "metadata": {
            "sample_count": n_samples,
            "window": "pre_shift",
            "window_bounds": [0, n_samples],
            "simulation_seed": seed,
            "oracle_seed": seed,
            "oracle_repeats": oracle_repeats,
            "estimator_config": asdict(estimator_config),
            "discovery": "not run; supplied PAG fixtures are used directly",
            "limits": [
                "Constructed-PAG cases test stage and estimator-gate behavior only.",
                "They do not demonstrate graph recovery by FCI/KCI.",
                "Only a numerical estimate with an aligned simulator do-contrast contributes accuracy metrics.",
                "The stationarity confirmation is withheld by design; production preflight skips the estimator.",
            ],
        },
        "summary": _summarize_effect_evaluations(cases),
        "cases": cases,
    }


def run_effect_evaluation(
    sim_config: SimulatorConfig,
    *,
    specs: Sequence[InterventionEvalSpec] = DEFAULT_INTERVENTION_SPECS,
    discovery_config: DiscoveryConfig | None = None,
    estimator_config: EffectEstimatorConfig | None = None,
    regimes: tuple[str, ...] = ("pre_shift", "post_shift", "full_transition"),
    oracle_repeats: int = 10,
    obs_seed: int | None = None,
    oracle_base_seed: int | None = None,
) -> dict[str, Any]:
    """Run the observable-only estimator and compare eligible cases to paired oracle effects."""
    if not specs:
        raise ValueError("specs must be non-empty.")
    if any(not isinstance(spec, InterventionEvalSpec) for spec in specs):
        raise TypeError("specs must contain only InterventionEvalSpec values.")
    if isinstance(oracle_repeats, bool) or not isinstance(oracle_repeats, int) or oracle_repeats <= 0:
        raise ValueError("oracle_repeats must be a positive integer.")

    shift_t = sim_config.regime_shift_timestep
    if not 0 < shift_t < sim_config.n_observations:
        raise ValueError(
            "Simulator n_observations must exceed regime_shift_timestep, and the shift must be > 0."
        )

    if obs_seed is not None and (
        isinstance(obs_seed, bool) or not isinstance(obs_seed, int) or obs_seed < 0
    ):
        raise ValueError("obs_seed must be a non-negative integer.")
    if oracle_base_seed is not None and (
        isinstance(oracle_base_seed, bool)
        or not isinstance(oracle_base_seed, int)
        or oracle_base_seed < 0
    ):
        raise ValueError("oracle_base_seed must be a non-negative integer.")
    sim_seed = sim_config.random_seed if obs_seed is None else obs_seed
    ora_seed = sim_seed if oracle_base_seed is None else oracle_base_seed

    supported_regimes = {"pre_shift", "post_shift", "full_transition"}
    unknown_regimes = [reg for reg in regimes if reg not in supported_regimes]
    if unknown_regimes:
        raise ValueError(
            f"Unknown regime(s) {unknown_regimes}; expected {sorted(supported_regimes)}."
        )
    if not regimes:
        raise ValueError("regimes must be non-empty.")

    sim = FactorySimulator(sim_config, seed=sim_seed)
    obs_df = sim.run_paired(seed=sim_seed)

    windows: dict[str, tuple[int, int]] = {
        "pre_shift": (0, shift_t),
        "post_shift": (shift_t, sim_config.n_observations),
        "full_transition": (0, sim_config.n_observations),
    }
    for spec in specs:
        if spec.treatment not in sim.actionable_control_ranges:
            raise ValueError(
                f"Unsupported evaluation treatment {spec.treatment!r}; supported controls are "
                f"{sorted(sim.actionable_control_ranges)}."
            )
        lower, upper = sim.actionable_control_ranges[spec.treatment]
        if not lower <= spec.target_value <= upper:
            raise ValueError(
                f"Target value {spec.target_value} for {spec.treatment!r} is outside "
                f"the simulator's permitted range [{lower}, {upper}]."
            )

    d_cfg = (
        discovery_config
        if discovery_config is not None
        else DiscoveryConfig(algorithm="fci", ci_test="kci", seed=sim_seed + 100)
    )
    e_cfg = estimator_config if estimator_config is not None else EffectEstimatorConfig()

    quality_monitor = TelemetryQualityMonitor()
    regime_monitor = RegimeMonitor()
    discovery_engine = CausalDiscoveryEngine(d_cfg)
    scm_builder = SCMBuilder()
    identifier = InterventionIdentifier()
    estimator = CausalEffectEstimator(e_cfg)

    # Cache paired oracle runs per (regime_label, treatment, target_value, baseline_mean)
    oracle_cache: dict[tuple[str, str, float, float], pd.DataFrame] = {}
    results: list[dict[str, Any]] = []
    regime_summaries: dict[str, dict[str, Any]] = {}

    for reg in regimes:
        reg_ora_seed = ora_seed
        start_row, end_row = windows[reg]
        window_df = obs_df.iloc[start_row:end_row]
        quality_started = time.perf_counter()
        dq_report = quality_monitor.assess(window_df)
        quality_runtime_seconds = float(time.perf_counter() - quality_started)
        mid = len(window_df) // 2
        within_regime_report = (
            regime_monitor.assess(window_df.iloc[:mid], window_df.iloc[mid:])
            if mid > 0 and mid < len(window_df)
            else None
        )
        boundary_evidence = assess_row_window_boundaries(
            len(obs_df),
            start_row=start_row,
            end_row=end_row,
            boundary_positions=(shift_t,),
        )

        quality_reason = None
        if dq_report.has_failures:
            quality_reason = (
                "Telemetry quality failed; discovery, identification, and estimation "
                "were skipped for this window."
            )

        disc_report = None
        scm = None
        discovery_runtime_seconds: float | None = None
        if quality_reason is None:
            # Keep full-source provenance while selecting the exact evaluation window.
            discovery_started = time.perf_counter()
            disc_report = discovery_engine.discover(
                obs_df,
                regime_label=reg,
                start_row=start_row,
                end_row=end_row,
                known_boundary_positions=(shift_t,),
            )
            discovery_runtime_seconds = float(
                time.perf_counter() - discovery_started
            )
            scm = scm_builder.fit(obs_df, disc_report)

        regime_summaries[reg] = {
            "window_bounds": [start_row, end_row],
            "n_rows": len(window_df),
            "data_quality_status": dq_report.status,
            "within_window_regime_status": (
                within_regime_report.status if within_regime_report is not None else "UNAVAILABLE"
            ),
            "within_window_distribution_changes_count": len(
                within_regime_report.distribution_changes
                if within_regime_report is not None
                else ()
            ),
            "within_window_relationship_changes_count": len(
                within_regime_report.relationship_changes
                if within_regime_report is not None
                else ()
            ),
            "single_regime_confirmed": reg in ("pre_shift", "post_shift"),
            "single_regime_confirmation_source": (
                "configured_simulator_boundary"
                if reg in ("pre_shift", "post_shift")
                else "not_confirmed_full_transition_crosses_boundary"
            ),
            "known_boundary_evidence": boundary_evidence.to_dict(),
            "discovery_status": (
                disc_report.status if disc_report is not None else "SKIPPED"
            ),
            "scm_status": scm.status if scm is not None else "SKIPPED",
            "n_discovered_edges": len(disc_report.edges) if disc_report is not None else 0,
            "discovered_edges": (
                [edge.to_dict() for edge in disc_report.edges]
                if disc_report is not None
                else []
            ),
            "discovery_assumptions": (
                list(disc_report.assumptions) if disc_report is not None else []
            ),
            "discovery_limitations": (
                list(disc_report.limitations) if disc_report is not None else []
            ),
            "discovery_reason": (
                disc_report.reason if disc_report is not None else None
            ),
        }

        for spec in specs:
            if quality_reason is not None:
                results.append(
                    _data_quality_abstention(
                        spec,
                        regime_label=reg,
                        start_row=start_row,
                        end_row=end_row,
                        quality_reason=quality_reason,
                        runtime_seconds=quality_runtime_seconds,
                    )
                )
                results[-1].update(
                    {
                        "case_id": f"{reg}__{spec.treatment}__{spec.outcome}",
                        "simulation_seed": sim_seed,
                        "oracle_seed": reg_ora_seed,
                        "oracle_repeats": oracle_repeats,
                        "discovery_seed": d_cfg.seed,
                        "estimator_seed": e_cfg.seed,
                        "data_quality_status": dq_report.status,
                        "within_window_regime_status": (
                            within_regime_report.status
                            if within_regime_report is not None
                            else "UNAVAILABLE"
                        ),
                        "known_boundary_evidence": boundary_evidence.to_dict(),
                    }
                )
                continue
            if disc_report is None or scm is None:
                raise RuntimeError("Discovery artifacts were not created for a usable window.")
            if (
                disc_report.status != "SUCCESS"
                or scm.status == "INSUFFICIENT_DATA"
            ):
                row = _discovery_or_scm_abstention(
                    spec,
                    regime_label=reg,
                    start_row=start_row,
                    end_row=end_row,
                    discovery_report=disc_report,
                    scm=scm,
                    discovery_runtime_seconds=discovery_runtime_seconds or 0.0,
                    discovery_seed=d_cfg.seed,
                    estimator_seed=e_cfg.seed,
                    simulation_seed=sim_seed,
                    oracle_seed=reg_ora_seed,
                    oracle_repeats=oracle_repeats,
                    data_quality_status=dq_report.status,
                    within_window_regime_status=(
                        within_regime_report.status
                        if within_regime_report is not None
                        else "UNAVAILABLE"
                    ),
                    known_boundary_evidence=boundary_evidence.to_dict(),
                    single_regime_confirmed=reg in ("pre_shift", "post_shift"),
                )
                row["case_id"] = f"{reg}__{spec.treatment}__{spec.outcome}"
                results.append(row)
                continue

            observed_mean_treatment = float(window_df[spec.treatment].mean())
            cache_key = (reg, spec.treatment, spec.target_value, observed_mean_treatment)
            if cache_key not in oracle_cache:
                oracle_cache[cache_key] = _compute_paired_oracle_contrast_df(
                    sim_config,
                    regime_label=reg,
                    treatment=spec.treatment,
                    target_value=spec.target_value,
                    baseline_value=observed_mean_treatment,
                    n_samples=len(window_df),
                    n_repeats=oracle_repeats,
                    base_seed=reg_ora_seed,
                    window_start_row=start_row,
                    window_end_row=end_row,
                )

            row = evaluate_single_intervention(
                obs_df,
                regime_label=reg,
                discovery_report=disc_report,
                scm=scm,
                spec=spec,
                oracle_obs_df=oracle_cache[cache_key],
                identifier=identifier,
                estimator=estimator,
                estimand_alignment="ALIGNED_DO_CONTRAST",
                single_regime_confirmed=reg in ("pre_shift", "post_shift"),
                temporal_continuity_confirmed=True,
                graph_source="discovered_from_telemetry",
                discovery_stage_status="COMPLETED",
            )
            row.update(
                {
                    "case_id": f"{reg}__{spec.treatment}__{spec.outcome}",
                    "track": "end_to_end",
                    "simulation_seed": sim_seed,
                    "oracle_seed": reg_ora_seed,
                    "oracle_repeats": oracle_repeats,
                    "discovery_seed": d_cfg.seed,
                    "estimator_seed": e_cfg.seed,
                    "data_quality_status": dq_report.status,
                    "discovery_runtime_seconds": discovery_runtime_seconds,
                    "within_window_regime_status": (
                        within_regime_report.status
                        if within_regime_report is not None
                        else "UNAVAILABLE"
                    ),
                    "known_boundary_evidence": boundary_evidence.to_dict(),
                }
            )
            results.append(row)

    summary = _summarize_effect_evaluations(results)
    n_id_abstain = sum(
        row["first_blocking_stage"] in ("identification", "identification_preflight")
        for row in results
    )
    n_est_abstain = sum(
        row["estimation_status"] == "ABSTAINED" for row in results
    )
    n_quality_abstain = sum(
        row["first_blocking_stage"] == "data_quality" for row in results
    )
    by_regime = {
        reg: _summarize_effect_evaluations(
            [row for row in results if row["regime_label"] == reg]
        )
        for reg in regimes
    }
    gate_isolation = _run_gate_isolation_track(
        sim_config,
        estimator_config=e_cfg,
        seed=sim_seed,
        oracle_repeats=oracle_repeats,
    )

    payload: dict[str, Any] = {
        "case_outcome_schema_version": 1,
        "evaluation_metadata": {
            "evaluation": "offline_synthetic_causal_effect_estimation",
            "simulator_config": sim_config.to_dict(),
            "obs_seed": sim_seed,
            "oracle_base_seed": ora_seed,
            "oracle_repeats": oracle_repeats,
            "discovery_config": asdict(d_cfg),
            "estimator_config": asdict(e_cfg),
            "regimes_evaluated": list(regimes),
            "estimand": (
                "Total-effect contrast E[Y | do(X=target_value)] - "
                "E[Y | do(X=mean_observed_X)] within each selected window."
            ),
            "oracle_method": (
                "Matched target/baseline simulator runs use the full configured source "
                "scenario and same seed with stage-specific common random streams; "
                "the selected half-open window is sliced afterward. By default the "
                "first oracle seed matches the observed-data seed."
            ),
            "oracle_matches_observation_random_streams": ora_seed == sim_seed,
            "stationarity_policy": (
                "Pre/post single-regime confirmation is based on the configured simulator "
                "boundary, not a stable observational monitor result. Full-transition "
                "windows are not confirmed single-regime, so the existing estimator "
                "must abstain."
            ),
            "error_metric_policy": (
                "MAE, RMSE, and CI coverage use only estimated cases with aligned oracle "
                "estimands. Abstentions are excluded, not treated as zero error."
            ),
            "status_semantics": {
                "case_status": {
                    "ESTIMATED": "The estimator returned a numeric effect.",
                    "ABSTAINED": "A required stage blocked a numeric effect.",
                    "SKIPPED": "The case was intentionally not scheduled.",
                },
                "estimation_status": {
                    "ESTIMATED": "The estimator returned a numeric effect.",
                    "ABSTAINED": "The estimator ran and returned no numeric effect.",
                    "SKIPPED": "A production preflight blocked the estimator.",
                    "NOT_REACHED": "An earlier data-quality gate prevented discovery.",
                },
            },
            "production_preflight_order": [
                "data_quality",
                "discovery",
                "partial_scm",
                "identification",
                "identification_preflight",
                "path_preflight",
                "stationarity_preflight",
                "estimator",
            ],
            "abstention_scoring_policy": (
                "Only explicitly designated expected-abstention cases and the known "
                "full-transition stationarity condition are scored. A different upstream "
                "abstention is reported as unscored rather than counted as correct."
            ),
            "runtime_scope": (
                "Per-evaluation runtime covers the executed causal-evaluation stages "
                "(quality assessment for a quality-gated skip, otherwise identification "
                "and estimation); shared discovery runtime is separate, and oracle "
                "reference generation is excluded."
            ),
            "limitations": [
                "Oracle effects are Monte Carlo paired sample contrasts; their repeat standard deviation is reported but not included in estimator confidence intervals.",
                "When oracle_base_seed differs from obs_seed, the oracle shares the configured source population and window but not the observed realization's random streams.",
                "Estimator confidence intervals inherit the estimator's bootstrap assumptions and do not establish model correctness.",
                "Discovery/identification abstentions without an independently designated expected-abstention condition are reported but not scored as correct.",
                "End-to-end FCI/KCI results are reported as discovered, including upstream path/orientation blocks; no numerical estimate is inferred from a constructed PAG.",
                "Gate-isolation estimates use constructed PAG fixtures and are separate from discovery results.",
                "Results are synthetic and do not establish real-world industrial validity.",
                "Observational regime-monitor findings are descriptive and are not used as causal evidence.",
            ],
        },
        "end_to_end": {
            "track_type": "telemetry_discovery_to_estimation",
            "regime_summaries": regime_summaries,
            "metrics_by_regime": by_regime,
            "summary_counts": {
                "total_evaluations": len(results),
                "estimated": summary["estimated"],
                "abstained": summary["abstained"],
                "identification_preflight_abstentions": n_id_abstain,
                "estimator_abstentions": n_est_abstain,
                "data_quality_abstentions": n_quality_abstain,
                "skipped_estimations": summary["skipped_estimations"],
                "not_reached_estimations": summary["not_reached_estimations"],
            },
            "metrics": summary,
            "cases": results,
        },
        "gate_isolation": gate_isolation,
    }
    json.dumps(payload, allow_nan=False)
    return payload


def write_effect_evaluation_json(
    report: dict[str, Any],
    output_path: Path,
) -> Path:
    """Validate strict JSON (no NaN/Inf) and write atomically to `output_path`."""
    serialized = json.dumps(report, indent=2, allow_nan=False, sort_keys=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(output_path.parent),
        prefix=f".{output_path.name}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, output_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise
    return output_path
