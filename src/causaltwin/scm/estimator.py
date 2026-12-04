"""Conservative outcome-regression g-computation causal effect estimator."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
import json
import math
from typing import Any, Literal

import numpy as np
import pandas as pd

from causaltwin.discovery.models import DiscoveryReport
from causaltwin.scm.consistency import (
    validate_discovery_scm_consistency,
    validate_partial_scm_integrity,
)
from causaltwin.scm.builder import compute_dataset_fingerprint
from causaltwin.scm.identifier import InterventionIdentificationResult
from causaltwin.scm.models import (
    PartialSCM,
    _freeze_value,
    _resolve_discovery_window,
    _unfreeze_to_json,
)

EstimationStatus = Literal["ESTIMATED", "INSUFFICIENT_DATA", "UNSUPPORTED"]
OutcomeType = Literal["continuous", "binary", "unknown"]

FORBIDDEN_HIDDEN_COLUMNS: frozenset[str] = frozenset(
    {
        "internal_stress",
        "failure_probability",
        "coolant_coefficient",
        "regime",
        "timestep",
    }
)


def _require_finite_float(name: str, val: object) -> float:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    fval = float(val)
    if not math.isfinite(fval):
        raise ValueError(f"{name} must be finite.")
    return fval


def _require_int(name: str, val: object, minimum: int | None = None) -> int:
    if isinstance(val, bool) or not isinstance(val, int):
        raise ValueError(f"{name} must be an integer.")
    if minimum is not None and val < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return val


@dataclass(frozen=True)
class EffectEstimatorConfig:
    """Configuration for CausalEffectEstimator."""

    l2_reg: float = 1e-4
    irls_max_iter: int = 100
    irls_tol: float = 1e-6
    max_coef_norm: float = 25.0
    max_extrapolation_fraction: float = 0.25
    warn_condition_number: float = 30.0
    max_condition_number: float = 1e6
    n_bootstrap: int = 200
    block_size: int = 50
    allow_row_bootstrap_fallback: bool = True
    min_bootstrap_success_rate: float = 0.80
    min_observations: int = 30
    seed: int = 42

    def __post_init__(self) -> None:
        l2 = _require_finite_float("l2_reg", self.l2_reg)
        if l2 < 0.0:
            raise ValueError("l2_reg must be >= 0.")
        _require_int("irls_max_iter", self.irls_max_iter, minimum=10)
        tol = _require_finite_float("irls_tol", self.irls_tol)
        if tol <= 0.0:
            raise ValueError("irls_tol must be > 0.")
        mcn = _require_finite_float("max_coef_norm", self.max_coef_norm)
        if mcn <= 0.0:
            raise ValueError("max_coef_norm must be > 0.")
        mef = _require_finite_float(
            "max_extrapolation_fraction", self.max_extrapolation_fraction
        )
        if not (0.0 < mef <= 1.0):
            raise ValueError("max_extrapolation_fraction must be in (0, 1].")
        wcond = _require_finite_float("warn_condition_number", self.warn_condition_number)
        mcond = _require_finite_float("max_condition_number", self.max_condition_number)
        if wcond <= 1.0 or mcond < wcond:
            raise ValueError("Condition number thresholds must satisfy 1 < warn <= max.")
        _require_int("n_bootstrap", self.n_bootstrap, minimum=0)
        _require_int("block_size", self.block_size, minimum=2)
        if not isinstance(self.allow_row_bootstrap_fallback, bool):
            raise ValueError("allow_row_bootstrap_fallback must be a boolean.")
        mbsr = _require_finite_float(
            "min_bootstrap_success_rate", self.min_bootstrap_success_rate
        )
        if not (0.0 < mbsr <= 1.0):
            raise ValueError("min_bootstrap_success_rate must be in (0, 1].")
        _require_int("min_observations", self.min_observations, minimum=10)
        _require_int("seed", self.seed)


@dataclass(frozen=True)
class CausalEffectEstimate:
    """Immutable result of g-computation causal effect estimation."""

    treatment: str
    outcome: str
    target_value: float
    baseline_value: float | None
    adjustment_set: tuple[str, ...]
    outcome_type: OutcomeType
    estimator_name: str
    status: EstimationStatus
    estimated_target_mean: float | None
    estimated_baseline_mean: float | None
    estimated_effect: float | None
    ci_lower: float | None
    ci_upper: float | None
    bootstrap_method: str
    bootstrap_success_count: int
    bootstrap_requested_count: int
    bootstrap_success_rate: float | None
    n_rows_used: int
    diagnostics: Mapping[str, Any]
    assumptions: tuple[str, ...]
    limitations: tuple[str, ...]
    reasoning: tuple[str, ...]
    model_id: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "diagnostics", _freeze_value(dict(self.diagnostics)))
        if self.status != "ESTIMATED" and self.estimated_effect is not None:
            raise ValueError("Abstention statuses must not return an estimated_effect.")

    def to_dict(self) -> dict[str, Any]:
        """Return a fresh, strictly JSON-safe dictionary representation."""
        return {
            "treatment": self.treatment,
            "outcome": self.outcome,
            "target_value": self.target_value,
            "baseline_value": self.baseline_value,
            "adjustment_set": list(self.adjustment_set),
            "outcome_type": self.outcome_type,
            "estimator_name": self.estimator_name,
            "status": self.status,
            "estimated_target_mean": self.estimated_target_mean,
            "estimated_baseline_mean": self.estimated_baseline_mean,
            "estimated_effect": self.estimated_effect,
            "ci_lower": self.ci_lower,
            "ci_upper": self.ci_upper,
            "bootstrap_method": self.bootstrap_method,
            "bootstrap_success_count": self.bootstrap_success_count,
            "bootstrap_requested_count": self.bootstrap_requested_count,
            "bootstrap_success_rate": self.bootstrap_success_rate,
            "n_rows_used": self.n_rows_used,
            "diagnostics": _unfreeze_to_json(self.diagnostics),
            "assumptions": list(self.assumptions),
            "limitations": list(self.limitations),
            "reasoning": list(self.reasoning),
            "model_id": self.model_id,
        }


def _fit_ols_g_computation(
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    target_val: float,
    baseline_val: float,
) -> tuple[float, float, float] | None:
    """Fit additive OLS and return (target_mean, baseline_mean, contrast) or None on failure."""
    n = len(y)
    ones = np.ones((n, 1), dtype=np.float64)
    design = (
        np.hstack([ones, x[:, None], z])
        if z.shape[1] > 0
        else np.hstack([ones, x[:, None]])
    )
    if np.linalg.matrix_rank(design) < design.shape[1]:
        return None
    beta, _, rank, _ = np.linalg.lstsq(design, y, rcond=None)
    if rank < design.shape[1] or not np.all(np.isfinite(beta)):
        return None

    d_target = design.copy()
    d_target[:, 1] = target_val
    d_base = design.copy()
    d_base[:, 1] = baseline_val
    pred_t = d_target @ beta
    pred_b = d_base @ beta
    if not (np.all(np.isfinite(pred_t)) and np.all(np.isfinite(pred_b))):
        return None

    t_mean = float(np.mean(pred_t))
    b_mean = float(np.mean(pred_b))
    return t_mean, b_mean, t_mean - b_mean


def _fit_logistic_irls_g_computation(
    x: np.ndarray,
    z: np.ndarray,
    y: np.ndarray,
    target_val: float,
    baseline_val: float,
    *,
    l2_reg: float,
    max_iter: int,
    tol: float,
    max_coef_norm: float,
) -> tuple[float, float, float] | None:
    """Fit additive logistic regression via NumPy IRLS on standardized predictors with weak L2."""
    n = len(y)
    ones = np.ones((n, 1), dtype=np.float64)
    xz_raw = np.hstack([x[:, None], z]) if z.shape[1] > 0 else x[:, None]
    xz_mean = np.mean(xz_raw, axis=0)
    xz_std = np.std(xz_raw, axis=0, ddof=1)
    if not (
        np.all(np.isfinite(xz_mean))
        and np.all(np.isfinite(xz_std))
        and np.all(xz_std > 1e-12)
    ):
        return None
    xz_scaled = (xz_raw - xz_mean) / xz_std
    design = np.hstack([ones, xz_scaled])
    p_dim = design.shape[1]
    if np.linalg.matrix_rank(design) < p_dim:
        return None

    reg_diag = np.zeros((p_dim, p_dim), dtype=np.float64)
    if l2_reg > 0.0:
        idx = np.arange(1, p_dim)
        reg_diag[idx, idx] = l2_reg

    beta = np.zeros(p_dim, dtype=np.float64)
    converged = False
    for _ in range(max_iter):
        eta = np.clip(design @ beta, -30.0, 30.0)
        probs = 1.0 / (1.0 + np.exp(-eta))
        weights = np.clip(probs * (1.0 - probs), 1e-9, None)
        z_resp = eta + (y - probs) / weights

        hessian = (design.T * weights) @ design + reg_diag
        rhs = (design.T * weights) @ z_resp
        try:
            beta_new = np.linalg.solve(hessian, rhs)
        except np.linalg.LinAlgError:
            return None

        if not np.all(np.isfinite(beta_new)):
            return None
        if np.max(np.abs(beta_new[1:])) > max_coef_norm:
            return None
        if np.max(np.abs(beta_new - beta)) < tol:
            beta = beta_new
            converged = True
            break
        beta = beta_new

    if not converged:
        return None

    t_scaled = (target_val - xz_mean[0]) / xz_std[0]
    b_scaled = (baseline_val - xz_mean[0]) / xz_std[0]
    d_target = design.copy()
    d_target[:, 1] = t_scaled
    d_base = design.copy()
    d_base[:, 1] = b_scaled
    prob_t = 1.0 / (1.0 + np.exp(-np.clip(d_target @ beta, -30.0, 30.0)))
    prob_b = 1.0 / (1.0 + np.exp(-np.clip(d_base @ beta, -30.0, 30.0)))
    if not (np.all(np.isfinite(prob_t)) and np.all(np.isfinite(prob_b))):
        return None

    t_mean = float(np.mean(prob_t))
    b_mean = float(np.mean(prob_b))
    return t_mean, b_mean, t_mean - b_mean


class CausalEffectEstimator:
    """Conservative g-computation estimator gated on formal PAG GAC identification."""

    def __init__(self, config: EffectEstimatorConfig | None = None) -> None:
        self.config = config if config is not None else EffectEstimatorConfig()

    def _abstain(
        self,
        *,
        treatment: str,
        outcome: str,
        target_value: float,
        baseline_value: float | None,
        adjustment_set: tuple[str, ...],
        outcome_type: OutcomeType,
        status: Literal["INSUFFICIENT_DATA", "UNSUPPORTED"],
        n_rows_used: int,
        model_id: str,
        assumptions: tuple[str, ...],
        limitations: tuple[str, ...],
        reasoning: tuple[str, ...],
        diagnostics: dict[str, Any] | None = None,
    ) -> CausalEffectEstimate:
        res = CausalEffectEstimate(
            treatment=treatment,
            outcome=outcome,
            target_value=target_value,
            baseline_value=baseline_value,
            adjustment_set=adjustment_set,
            outcome_type=outcome_type,
            estimator_name="none",
            status=status,
            estimated_target_mean=None,
            estimated_baseline_mean=None,
            estimated_effect=None,
            ci_lower=None,
            ci_upper=None,
            bootstrap_method="none",
            bootstrap_success_count=0,
            bootstrap_requested_count=0,
            bootstrap_success_rate=None,
            n_rows_used=n_rows_used,
            diagnostics=diagnostics or {},
            assumptions=assumptions,
            limitations=limitations,
            reasoning=reasoning,
            model_id=model_id,
        )
        json.dumps(res.to_dict(), allow_nan=False)
        return res

    def estimate(
        self,
        data: pd.DataFrame,
        identification: InterventionIdentificationResult,
        scm: PartialSCM,
        *,
        target_value: float,
        baseline_value: float | None = None,
        single_regime_confirmed: bool = False,
        temporal_continuity_confirmed: bool = False,
        discovery_report: DiscoveryReport | None = None,
        outcome_type: Literal["continuous", "binary"] | None = None,
        treatment_type: Literal["continuous", "binary"] | None = None,
    ) -> CausalEffectEstimate:
        """Estimate total causal contrast Delta(target, baseline) under formal GAC."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        if not isinstance(identification, InterventionIdentificationResult):
            raise TypeError("identification must be an InterventionIdentificationResult.")
        if not isinstance(scm, PartialSCM):
            raise TypeError("scm must be a PartialSCM.")

        validate_partial_scm_integrity(scm)
        if discovery_report is not None:
            validate_discovery_scm_consistency(discovery_report, scm)

        t_val = _require_finite_float("target_value", target_value)
        b_val_arg = (
            _require_finite_float("baseline_value", baseline_value)
            if baseline_value is not None
            else None
        )

        hidden_present = sorted(FORBIDDEN_HIDDEN_COLUMNS & set(data.columns))
        if hidden_present:
            raise ValueError(
                f"Forbidden hidden/ground-truth columns in estimator input: {hidden_present}."
            )

        if scm.model_id != identification.model_id:
            raise ValueError(
                "PartialSCM.model_id does not match InterventionIdentificationResult.model_id."
            )
        if compute_dataset_fingerprint(data) != scm.data_provenance.dataset_fingerprint:
            raise ValueError(
                "Input data fingerprint does not match PartialSCM.data_provenance.dataset_fingerprint."
            )
        if scm.data_provenance.n_rows != len(data):
            raise ValueError(
                "Input data row count does not match PartialSCM.data_provenance.n_rows."
            )

        window_start, window_end = _resolve_discovery_window(
            row_count=len(data),
            n_rows_input=scm.discovery_metadata.n_rows_input,
            n_rows_used=scm.discovery_metadata.n_rows_used,
            n_rows_window=scm.discovery_metadata.n_rows_window,
            window_start_row=scm.discovery_metadata.window_start_row,
            window_end_row=scm.discovery_metadata.window_end_row,
        )
        data = data.iloc[window_start:window_end]

        treatment = identification.treatment
        outcome = identification.outcome
        adj_set = identification.adjustment_set or ()
        base_assumptions = tuple(identification.assumptions) + (
            "Additive outcome-regression g-computation without interaction or spline terms.",
        )
        base_limitations = (
            "Additive functional form may be misspecified under nonlinearities, interactions, or clipping.",
            "Linear conditional-support diagnostic does not prove nonlinear positivity.",
        )

        if (
            identification.status == "INSUFFICIENT_INFORMATION"
            or scm.status == "INSUFFICIENT_DATA"
        ):
            return self._abstain(
                treatment=treatment,
                outcome=outcome,
                target_value=t_val,
                baseline_value=b_val_arg,
                adjustment_set=adj_set,
                outcome_type="unknown",
                status="INSUFFICIENT_DATA",
                n_rows_used=int(len(data)),
                model_id=scm.model_id,
                assumptions=base_assumptions,
                limitations=base_limitations,
                reasoning=identification.reasoning,
            )

        if (
            identification.status == "IDENTIFIED"
            and identification.rigour == "FORMAL"
            and identification.possibly_directed_path_exists is False
        ):
            return self._abstain(
                treatment=treatment,
                outcome=outcome,
                target_value=t_val,
                baseline_value=b_val_arg,
                adjustment_set=adj_set,
                outcome_type="unknown",
                status="UNSUPPORTED",
                n_rows_used=int(len(data)),
                model_id=scm.model_id,
                assumptions=tuple(identification.assumptions),
                limitations=(
                    "No outcome regression or confidence interval was computed because the learned PAG has no possibly directed treatment-to-outcome path.",
                ),
                reasoning=(
                    "The discovered PAG contains no possibly directed path from treatment to outcome.",
                    "A learned graph's missing adjacency is not proof of a true zero effect.",
                ),
            )

        if (
            identification.status != "IDENTIFIED"
            or identification.rigour != "FORMAL"
            or identification.effect_type != "total"
            or identification.adjustment_set is None
        ):
            return self._abstain(
                treatment=treatment,
                outcome=outcome,
                target_value=t_val,
                baseline_value=b_val_arg,
                adjustment_set=adj_set,
                outcome_type="unknown",
                status="UNSUPPORTED",
                n_rows_used=int(len(data)),
                model_id=scm.model_id,
                assumptions=base_assumptions,
                limitations=base_limitations,
                reasoning=identification.reasoning
                + ("Formal total-effect PAG GAC identification is required before estimation.",),
            )

        if not single_regime_confirmed:
            return self._abstain(
                treatment=treatment,
                outcome=outcome,
                target_value=t_val,
                baseline_value=b_val_arg,
                adjustment_set=adj_set,
                outcome_type="unknown",
                status="UNSUPPORTED",
                n_rows_used=int(len(data)),
                model_id=scm.model_id,
                assumptions=base_assumptions,
                limitations=base_limitations,
                reasoning=(
                    "Single-regime stationarity must be explicitly confirmed (single_regime_confirmed=True).",
                ),
            )

        required_cols = (treatment, outcome) + adj_set
        missing_cols = [c for c in required_cols if c not in data.columns]
        if missing_cols:
            return self._abstain(
                treatment=treatment,
                outcome=outcome,
                target_value=t_val,
                baseline_value=b_val_arg,
                adjustment_set=adj_set,
                outcome_type="unknown",
                status="INSUFFICIENT_DATA",
                n_rows_used=int(len(data)),
                model_id=scm.model_id,
                assumptions=base_assumptions,
                limitations=base_limitations,
                reasoning=(f"Missing required column(s): {missing_cols}.",),
            )

        arrays: dict[str, np.ndarray] = {}
        for col in required_cols:
            ser = data[col]
            if (
                isinstance(ser, pd.DataFrame)
                or pd.api.types.is_bool_dtype(ser.dtype)
                or not pd.api.types.is_numeric_dtype(ser.dtype)
            ):
                raise ValueError(f"Column {col!r} must be a single numeric non-boolean column.")
            arr = ser.to_numpy(dtype=np.float64, na_value=np.nan, copy=False)
            if not np.all(np.isfinite(arr)):
                return self._abstain(
                    treatment=treatment,
                    outcome=outcome,
                    target_value=t_val,
                    baseline_value=b_val_arg,
                    adjustment_set=adj_set,
                    outcome_type="unknown",
                    status="INSUFFICIENT_DATA",
                    n_rows_used=int(len(data)),
                    model_id=scm.model_id,
                    assumptions=base_assumptions,
                    limitations=base_limitations,
                    reasoning=(f"Column {col!r} contains missing or non-finite values.",),
                )
            arrays[col] = arr

        n_rows = int(len(data))
        min_req = max(len(adj_set) + 10, self.config.min_observations)
        if n_rows < min_req:
            return self._abstain(
                treatment=treatment,
                outcome=outcome,
                target_value=t_val,
                baseline_value=b_val_arg,
                adjustment_set=adj_set,
                outcome_type="unknown",
                status="INSUFFICIENT_DATA",
                n_rows_used=n_rows,
                model_id=scm.model_id,
                assumptions=base_assumptions,
                limitations=base_limitations,
                reasoning=(f"Insufficient observations ({n_rows} < {min_req}).",),
            )

        x_arr = arrays[treatment]
        y_arr = arrays[outcome]
        z_mat = (
            np.column_stack([arrays[c] for c in adj_set])
            if adj_set
            else np.empty((n_rows, 0), dtype=np.float64)
        )

        # Generic callers may supply declared types. The historical inference
        # remains only for callers that omit them, preserving factory behavior.
        if outcome_type is not None and outcome_type not in {"continuous", "binary"}:
            raise ValueError("outcome_type must be 'continuous' or 'binary' when supplied.")
        if treatment_type is not None and treatment_type not in {"continuous", "binary"}:
            raise ValueError("treatment_type must be 'continuous' or 'binary' when supplied.")
        is_binary_outcome = (
            outcome_type == "binary"
            if outcome_type is not None
            else outcome == "failure"
            or (
                pd.api.types.is_integer_dtype(data[outcome].dtype)
                and bool(np.all(np.isin(y_arr, [0.0, 1.0])))
            )
        )
        outcome_type: OutcomeType = "binary" if is_binary_outcome else "continuous"
        if outcome_type == "binary" and not np.all(np.isin(y_arr, [0.0, 1.0])):
            raise ValueError(f"Binary outcome {outcome!r} contains values outside {{0, 1}}.")

        if treatment_type == "binary":
            if not np.all(np.isin(x_arr, [0.0, 1.0])):
                raise ValueError(f"Binary treatment {treatment!r} contains values outside {{0, 1}}.")
            if t_val not in (0.0, 1.0) or b_val_arg not in (0.0, 1.0):
                raise ValueError(
                    "A binary treatment requires explicit target_value and baseline_value in {0, 1}."
                )

        if float(np.std(x_arr, ddof=1)) <= 1e-12:
            return self._abstain(
                treatment=treatment,
                outcome=outcome,
                target_value=t_val,
                baseline_value=b_val_arg,
                adjustment_set=adj_set,
                outcome_type=outcome_type,
                status="INSUFFICIENT_DATA",
                n_rows_used=n_rows,
                model_id=scm.model_id,
                assumptions=base_assumptions,
                limitations=base_limitations,
                reasoning=(f"Treatment {treatment!r} has zero variance.",),
            )

        for idx_z, z_col in enumerate(adj_set):
            if float(np.std(z_mat[:, idx_z], ddof=1)) <= 1e-12:
                return self._abstain(
                    treatment=treatment,
                    outcome=outcome,
                    target_value=t_val,
                    baseline_value=b_val_arg,
                    adjustment_set=adj_set,
                    outcome_type=outcome_type,
                    status="INSUFFICIENT_DATA",
                    n_rows_used=n_rows,
                    model_id=scm.model_id,
                    assumptions=base_assumptions,
                    limitations=base_limitations,
                    reasoning=(f"Adjustment variable {z_col!r} is constant.",),
                )

        # Design rank and standardized condition number
        xz_mat = np.hstack([x_arr[:, None], z_mat])
        design_full = np.hstack([np.ones((n_rows, 1), dtype=np.float64), xz_mat])
        if np.linalg.matrix_rank(design_full) < design_full.shape[1]:
            return self._abstain(
                treatment=treatment,
                outcome=outcome,
                target_value=t_val,
                baseline_value=b_val_arg,
                adjustment_set=adj_set,
                outcome_type=outcome_type,
                status="INSUFFICIENT_DATA",
                n_rows_used=n_rows,
                model_id=scm.model_id,
                assumptions=base_assumptions,
                limitations=base_limitations,
                reasoning=("Design matrix [1, X, Z] is rank-deficient.",),
            )

        xz_std = (xz_mat - np.mean(xz_mat, axis=0)) / np.std(xz_mat, axis=0, ddof=1)
        cond_num = float(np.linalg.cond(xz_std))
        if not math.isfinite(cond_num) or cond_num > self.config.max_condition_number:
            return self._abstain(
                treatment=treatment,
                outcome=outcome,
                target_value=t_val,
                baseline_value=b_val_arg,
                adjustment_set=adj_set,
                outcome_type=outcome_type,
                status="INSUFFICIENT_DATA",
                n_rows_used=n_rows,
                model_id=scm.model_id,
                assumptions=base_assumptions,
                limitations=base_limitations,
                reasoning=(
                    f"Standardized condition number ({cond_num:.2f}) exceeds max_condition_number.",
                ),
                diagnostics={
                    "standardized_condition_number": (
                        cond_num if math.isfinite(cond_num) else None
                    )
                },
            )

        limitations_list = list(base_limitations)
        if cond_num > self.config.warn_condition_number:
            limitations_list.append(
                f"High multicollinearity in [X, Z]: standardized condition number = {cond_num:.2f}."
            )

        # Treatment marginal and conditional support checks
        x_min, x_max = float(np.min(x_arr)), float(np.max(x_arr))
        b_val = float(np.mean(x_arr)) if b_val_arg is None else b_val_arg
        if not (x_min <= t_val <= x_max) or not (x_min <= b_val <= x_max):
            return self._abstain(
                treatment=treatment,
                outcome=outcome,
                target_value=t_val,
                baseline_value=b_val,
                adjustment_set=adj_set,
                outcome_type=outcome_type,
                status="UNSUPPORTED",
                n_rows_used=n_rows,
                model_id=scm.model_id,
                assumptions=base_assumptions,
                limitations=tuple(limitations_list),
                reasoning=(
                    f"Target ({t_val}) or baseline ({b_val}) is outside observed treatment range [{x_min}, {x_max}].",
                ),
                diagnostics={"treatment_min": x_min, "treatment_max": x_max},
            )

        diagnostics: dict[str, Any] = {
            "treatment_min": x_min,
            "treatment_max": x_max,
            "standardized_condition_number": cond_num,
        }

        if adj_set:
            z_design = np.hstack([np.ones((n_rows, 1), dtype=np.float64), z_mat])
            if np.linalg.matrix_rank(z_design) < z_design.shape[1]:
                return self._abstain(
                    treatment=treatment,
                    outcome=outcome,
                    target_value=t_val,
                    baseline_value=b_val,
                    adjustment_set=adj_set,
                    outcome_type=outcome_type,
                    status="INSUFFICIENT_DATA",
                    n_rows_used=n_rows,
                    model_id=scm.model_id,
                    assumptions=base_assumptions,
                    limitations=tuple(limitations_list),
                    reasoning=("Conditional-support design [1, Z] is rank-deficient.",),
                    diagnostics=diagnostics,
                )
            gamma, _, _, _ = np.linalg.lstsq(z_design, x_arr, rcond=None)
            x_hat = z_design @ gamma
            resid = x_arr - x_hat
            df_resid = max(n_rows - z_design.shape[1], 1)
            resid_std = float(np.sqrt(np.sum(resid ** 2) / float(df_resid)))
            if not math.isfinite(resid_std) or resid_std <= 1e-12:
                return self._abstain(
                    treatment=treatment,
                    outcome=outcome,
                    target_value=t_val,
                    baseline_value=b_val,
                    adjustment_set=adj_set,
                    outcome_type=outcome_type,
                    status="INSUFFICIENT_DATA",
                    n_rows_used=n_rows,
                    model_id=scm.model_id,
                    assumptions=base_assumptions,
                    limitations=tuple(limitations_list),
                    reasoning=(
                        "Conditional treatment residual std is near zero; treatment is deterministic in Z.",
                    ),
                    diagnostics=diagnostics,
                )
            t_extrap = float(np.mean(np.abs(t_val - x_hat) / resid_std > 3.0))
            b_extrap = float(np.mean(np.abs(b_val - x_hat) / resid_std > 3.0))
            diagnostics["conditional_support_residual_std"] = resid_std
            diagnostics["target_extrapolation_fraction"] = t_extrap
            diagnostics["baseline_extrapolation_fraction"] = b_extrap
            if (
                t_extrap > self.config.max_extrapolation_fraction
                or b_extrap > self.config.max_extrapolation_fraction
            ):
                return self._abstain(
                    treatment=treatment,
                    outcome=outcome,
                    target_value=t_val,
                    baseline_value=b_val,
                    adjustment_set=adj_set,
                    outcome_type=outcome_type,
                    status="UNSUPPORTED",
                    n_rows_used=n_rows,
                    model_id=scm.model_id,
                    assumptions=base_assumptions,
                    limitations=tuple(limitations_list),
                    reasoning=(
                        f"Conditional-support extrapolation fraction exceeded threshold {self.config.max_extrapolation_fraction} "
                        f"(target={t_extrap:.3f}, baseline={b_extrap:.3f}).",
                    ),
                    diagnostics=diagnostics,
                )

        # Binary event-count check
        if outcome_type == "binary":
            n_pos = int(np.sum(y_arr == 1.0))
            n_neg = int(np.sum(y_arr == 0.0))
            min_events = max(15, 10 * (len(adj_set) + 2))
            diagnostics["n_outcome_positive"] = n_pos
            diagnostics["n_outcome_negative"] = n_neg
            diagnostics["min_outcome_events_required"] = min_events
            if n_pos < min_events or n_neg < min_events:
                return self._abstain(
                    treatment=treatment,
                    outcome=outcome,
                    target_value=t_val,
                    baseline_value=b_val,
                    adjustment_set=adj_set,
                    outcome_type=outcome_type,
                    status="INSUFFICIENT_DATA",
                    n_rows_used=n_rows,
                    model_id=scm.model_id,
                    assumptions=base_assumptions,
                    limitations=tuple(limitations_list),
                    reasoning=(
                        f"Insufficient binary outcome events: positive={n_pos}, negative={n_neg}, required>={min_events}.",
                    ),
                    diagnostics=diagnostics,
                )

        def _fit_once(
            x_sub: np.ndarray, z_sub: np.ndarray, y_sub: np.ndarray
        ) -> tuple[float, float, float] | None:
            if outcome_type == "continuous":
                return _fit_ols_g_computation(x_sub, z_sub, y_sub, t_val, b_val)
            return _fit_logistic_irls_g_computation(
                x_sub,
                z_sub,
                y_sub,
                t_val,
                b_val,
                l2_reg=self.config.l2_reg,
                max_iter=self.config.irls_max_iter,
                tol=self.config.irls_tol,
                max_coef_norm=self.config.max_coef_norm,
            )

        point = _fit_once(x_arr, z_mat, y_arr)
        if point is None:
            return self._abstain(
                treatment=treatment,
                outcome=outcome,
                target_value=t_val,
                baseline_value=b_val,
                adjustment_set=adj_set,
                outcome_type=outcome_type,
                status="INSUFFICIENT_DATA",
                n_rows_used=n_rows,
                model_id=scm.model_id,
                assumptions=base_assumptions,
                limitations=tuple(limitations_list),
                reasoning=("Outcome model failed to fit or did not converge (e.g., separation/rank deficiency).",),
                diagnostics=diagnostics,
            )

        t_mean, b_mean, contrast = point
        est_name = (
            "ols_g_computation" if outcome_type == "continuous" else "logistic_g_computation"
        )

        # Bootstrap uncertainty
        is_explicit_consecutive_int = (
            temporal_continuity_confirmed
            and not isinstance(data.index, pd.RangeIndex)
            and pd.api.types.is_integer_dtype(data.index.dtype)
            and n_rows >= 2 * self.config.block_size
            and bool(np.all(np.diff(data.index.to_numpy()) == 1))
        )

        n_req = self.config.n_bootstrap
        boot_effects: list[float] = []
        if n_req == 0:
            boot_method = "none"
        elif is_explicit_consecutive_int:
            boot_method = "moving_block_bootstrap"
        elif self.config.allow_row_bootstrap_fallback:
            boot_method = "iid_bootstrap_uncalibrated_under_temporal_dependence"
            limitations_list.append(
                "Row bootstrap used without confirmed consecutive integer timestamps; interval is uncalibrated under temporal dependence."
            )
        else:
            boot_method = "none"
            limitations_list.append(
                "Bootstrap interval omitted because temporal index continuity was not confirmed and row fallback is disabled."
            )

        if boot_method != "none":
            rng = np.random.default_rng(self.config.seed)
            block_len = self.config.block_size
            n_blocks = int(math.ceil(n_rows / block_len))
            max_start = n_rows - block_len

            for _ in range(n_req):
                if boot_method == "moving_block_bootstrap":
                    starts = rng.integers(0, max_start + 1, size=n_blocks)
                    idx = np.concatenate(
                        [np.arange(s, s + block_len) for s in starts]
                    )[:n_rows]
                else:
                    idx = rng.integers(0, n_rows, size=n_rows)

                xb = x_arr[idx]
                zb = z_mat[idx]
                yb = y_arr[idx]
                if float(np.std(xb, ddof=1)) <= 1e-12:
                    continue
                if outcome_type == "binary" and (
                    int(np.sum(yb == 1.0)) < 2 or int(np.sum(yb == 0.0)) < 2
                ):
                    continue
                rep = _fit_once(xb, zb, yb)
                if rep is not None and math.isfinite(rep[2]):
                    boot_effects.append(rep[2])

        n_succ = len(boot_effects)
        succ_rate = float(n_succ / n_req) if n_req > 0 else None
        if boot_method != "none" and n_req > 0 and succ_rate is not None and succ_rate >= self.config.min_bootstrap_success_rate:
            ci_lo = float(np.percentile(boot_effects, 2.5))
            ci_hi = float(np.percentile(boot_effects, 97.5))
        else:
            ci_lo = None
            ci_hi = None
            if boot_method != "none" and n_req > 0:
                limitations_list.append(
                    f"Bootstrap CI suppressed: only {n_succ}/{n_req} replicates succeeded "
                    f"(below {self.config.min_bootstrap_success_rate:.0%} threshold)."
                )

        res = CausalEffectEstimate(
            treatment=treatment,
            outcome=outcome,
            target_value=t_val,
            baseline_value=b_val,
            adjustment_set=adj_set,
            outcome_type=outcome_type,
            estimator_name=est_name,
            status="ESTIMATED",
            estimated_target_mean=t_mean,
            estimated_baseline_mean=b_mean,
            estimated_effect=contrast,
            ci_lower=ci_lo,
            ci_upper=ci_hi,
            bootstrap_method=boot_method,
            bootstrap_success_count=n_succ,
            bootstrap_requested_count=n_req,
            bootstrap_success_rate=succ_rate,
            n_rows_used=n_rows,
            diagnostics=diagnostics,
            assumptions=tuple(base_assumptions),
            limitations=tuple(limitations_list),
            reasoning=(
                f"Estimated {outcome_type} total causal contrast via {est_name} using formal GAC adjustment set {list(adj_set)}.",
            ),
            model_id=scm.model_id,
        )
        json.dumps(res.to_dict(), allow_nan=False)
        return res
