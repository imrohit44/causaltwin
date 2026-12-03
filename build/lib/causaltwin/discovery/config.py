"""Configuration schema for the CausalTwin causal discovery engine."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

AlgorithmType = Literal["fci", "pc"]
CITestType = Literal["kci", "fisherz"]
SubsamplingStrategy = Literal["uniform_random"]

VALID_ALGORITHMS: tuple[str, ...] = ("fci", "pc")
VALID_CI_TESTS: tuple[str, ...] = ("kci", "fisherz")
VALID_SUBSAMPLING_STRATEGIES: tuple[str, ...] = ("uniform_random",)
SUPPORTED_COMBINATIONS: tuple[tuple[str, str], ...] = (
    ("fci", "kci"),
    ("pc", "fisherz"),
)


def _require_int(name: str, value: object, minimum: int | None = None) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer.")
    if minimum is not None and value < minimum:
        raise ValueError(f"{name} must be >= {minimum}.")
    return value


def _require_finite_float(name: str, value: object) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number.")
    num = float(value)
    if not math.isfinite(num):
        raise ValueError(f"{name} must be finite.")
    return num


@dataclass(frozen=True)
class DiscoveryConfig:
    """Validated configuration for CausalDiscoveryEngine."""

    algorithm: AlgorithmType = "fci"
    ci_test: CITestType = "kci"
    alpha: float = 0.05
    max_samples: int = 400
    seed: int = 42
    enforce_setpoint_tiers: bool = False
    min_failure_events: int = 15
    subsampling_strategy: SubsamplingStrategy = "uniform_random"

    def __post_init__(self) -> None:
        if self.algorithm not in VALID_ALGORITHMS:
            raise ValueError(
                f"Unsupported algorithm '{self.algorithm}'. Expected one of {VALID_ALGORITHMS}."
            )
        if self.ci_test not in VALID_CI_TESTS:
            raise ValueError(
                f"Unsupported ci_test '{self.ci_test}'. Expected one of {VALID_CI_TESTS}."
            )
        if (self.algorithm, self.ci_test) not in SUPPORTED_COMBINATIONS:
            raise ValueError(
                f"Unsupported algorithm/ci_test combination ({self.algorithm!r}, {self.ci_test!r}). "
                f"Supported combinations: {SUPPORTED_COMBINATIONS}."
            )
        if self.subsampling_strategy not in VALID_SUBSAMPLING_STRATEGIES:
            raise ValueError(
                f"Unsupported subsampling_strategy '{self.subsampling_strategy}'. "
                f"Expected one of {VALID_SUBSAMPLING_STRATEGIES}."
            )

        alpha_val = _require_finite_float("alpha", self.alpha)
        if not (0.0 < alpha_val < 1.0):
            raise ValueError("alpha must be strictly between 0 and 1.")

        _require_int("max_samples", self.max_samples, minimum=10)
        _require_int("seed", self.seed)
        _require_int("min_failure_events", self.min_failure_events, minimum=1)

        if not isinstance(self.enforce_setpoint_tiers, bool):
            raise ValueError("enforce_setpoint_tiers must be a boolean.")
