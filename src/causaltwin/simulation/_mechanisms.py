"""Private fitted-mechanism primitives shared by DAG simulation providers."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any
from collections.abc import Mapping

import numpy as np
import pandas as pd

from causaltwin.specification import VariableSpecification


@dataclass(frozen=True)
class _FittedMechanism:
    variable: str
    data_type: str
    parents: tuple[str, ...]
    method: str
    coefficients: tuple[float, ...] = ()
    residuals: np.ndarray | None = None
    diagnostics: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        names = ("intercept",) + self.parents
        return {
            "variable": self.variable,
            "data_type": self.data_type,
            "parents": list(self.parents),
            "method": self.method,
            "coefficients": dict(zip(names, self.coefficients, strict=True)) if self.coefficients else {},
            "diagnostics": dict(self.diagnostics or {}),
            "noise_assumption": (
                "Centered empirical residual resampling; homoscedastic and independent innovations are assumed."
                if self.data_type == "continuous" and self.parents
                else "Bernoulli draws from fitted logistic probabilities."
                if self.data_type == "binary" and self.parents
                else "Observed empirical root distribution; no causal parent mechanism was fitted."
            ),
        }


class _MechanismFitError(ValueError):
    pass


def _design(data: pd.DataFrame, parents: tuple[str, ...]) -> np.ndarray:
    if not parents:
        return np.ones((len(data), 1), dtype=np.float64)
    return np.column_stack(
        [np.ones(len(data), dtype=np.float64)]
        + [data[parent].to_numpy(dtype=np.float64, copy=False) for parent in parents]
    )


def _fit_continuous(
    data: pd.DataFrame, variable: VariableSpecification, parents: tuple[str, ...]
) -> _FittedMechanism:
    target = data[variable.identifier].to_numpy(dtype=np.float64, copy=False)
    if not parents:
        return _FittedMechanism(
            variable=variable.identifier,
            data_type="continuous",
            parents=(),
            method="empirical_root_distribution",
            diagnostics={
                "n_rows": int(len(target)),
                "mean": float(np.mean(target)),
                "std": float(np.std(target, ddof=1)) if len(target) > 1 else 0.0,
            },
        )
    matrix = _design(data, parents)
    rank = int(np.linalg.matrix_rank(matrix))
    if rank < matrix.shape[1]:
        raise _MechanismFitError(
            f"Continuous mechanism for {variable.identifier!r} is rank-deficient (rank {rank}/{matrix.shape[1]})."
        )
    coefficients, _, _, _ = np.linalg.lstsq(matrix, target, rcond=None)
    residuals = target - matrix @ coefficients
    if not np.isfinite(coefficients).all() or not np.isfinite(residuals).all():
        raise _MechanismFitError(f"Continuous mechanism for {variable.identifier!r} produced non-finite fit values.")
    residuals = residuals - float(np.mean(residuals))
    condition = float(np.linalg.cond(matrix))
    if not math.isfinite(condition) or condition > 1e8:
        raise _MechanismFitError(
            f"Continuous mechanism for {variable.identifier!r} is ill-conditioned (condition number {condition:.3g})."
        )
    return _FittedMechanism(
        variable=variable.identifier,
        data_type="continuous",
        parents=parents,
        method="additive_ols_with_empirical_residual_resampling" if parents else "empirical_root_distribution",
        coefficients=tuple(float(value) for value in coefficients),
        residuals=residuals,
        diagnostics={
            "n_rows": int(len(target)),
            "design_rank": rank,
            "design_columns": int(matrix.shape[1]),
            "condition_number": condition,
            "residual_std": float(np.std(residuals, ddof=1)) if len(residuals) > 1 else 0.0,
        },
    )


def _fit_binary(
    data: pd.DataFrame, variable: VariableSpecification, parents: tuple[str, ...]
) -> _FittedMechanism:
    target = data[variable.identifier].to_numpy(dtype=np.float64, copy=False)
    positives = int(np.sum(target == 1.0))
    negatives = int(np.sum(target == 0.0))
    if not parents:
        return _FittedMechanism(
            variable=variable.identifier,
            data_type="binary",
            parents=(),
            method="empirical_root_distribution",
            diagnostics={
                "n_rows": int(len(target)),
                "n_positive": positives,
                "n_negative": negatives,
                "prevalence": float(np.mean(target)),
            },
        )
    min_events = max(15, 10 * (len(parents) + 2))
    if positives < min_events or negatives < min_events:
        raise _MechanismFitError(
            f"Binary mechanism for {variable.identifier!r} has insufficient events: positive={positives}, negative={negatives}, required>={min_events}."
        )
    matrix = _design(data, parents)
    rank = int(np.linalg.matrix_rank(matrix))
    if rank < matrix.shape[1]:
        raise _MechanismFitError(
            f"Binary mechanism for {variable.identifier!r} is rank-deficient (rank {rank}/{matrix.shape[1]})."
        )
    beta = np.zeros(matrix.shape[1], dtype=np.float64)
    penalty = np.eye(matrix.shape[1], dtype=np.float64) * 1e-6
    penalty[0, 0] = 0.0
    converged = False
    max_iter = 100
    for iteration in range(1, max_iter + 1):
        eta = np.clip(matrix @ beta, -30.0, 30.0)
        probabilities = 1.0 / (1.0 + np.exp(-eta))
        weights = np.maximum(probabilities * (1.0 - probabilities), 1e-8)
        hessian = matrix.T @ (weights[:, None] * matrix) + penalty
        gradient = matrix.T @ (target - probabilities) - penalty @ beta
        try:
            step = np.linalg.solve(hessian, gradient)
        except np.linalg.LinAlgError as exc:
            raise _MechanismFitError(f"Binary mechanism for {variable.identifier!r} has a singular IRLS update.") from exc
        beta += step
        if not np.isfinite(beta).all() or float(np.linalg.norm(beta)) > 25.0:
            raise _MechanismFitError(f"Binary mechanism for {variable.identifier!r} exceeded the coefficient norm limit.")
        if float(np.max(np.abs(step))) < 1e-6:
            converged = True
            break
    if not converged:
        raise _MechanismFitError(f"Binary mechanism for {variable.identifier!r} did not converge in {max_iter} IRLS iterations.")
    condition = float(np.linalg.cond(matrix))
    if not math.isfinite(condition) or condition > 1e8:
        raise _MechanismFitError(
            f"Binary mechanism for {variable.identifier!r} is ill-conditioned (condition number {condition:.3g})."
        )
    return _FittedMechanism(
        variable=variable.identifier,
        data_type="binary",
        parents=parents,
        method="logistic_irls_bernoulli" if parents else "empirical_root_distribution",
        coefficients=tuple(float(value) for value in beta),
        diagnostics={
            "n_rows": int(len(target)),
            "n_positive": positives,
            "n_negative": negatives,
            "minimum_events_required": min_events,
            "design_rank": rank,
            "design_columns": int(matrix.shape[1]),
            "condition_number": condition,
            "converged": converged,
            "iterations": iteration,
            "ridge_penalty": 1e-6,
        },
    )
