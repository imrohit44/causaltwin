"""Immutable report model for predictions conditional on declared DAGs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
import math
import re
from types import MappingProxyType
from typing import Any, Literal

ConditionalPredictionStatus = Literal[
    "CONDITIONALLY_PREDICTED", "ABSTAINED", "UNSUPPORTED"
]

_EVIDENCE_CLASSIFICATION = (
    "model_based_prediction_conditional_on_engineer_declared_graph_and_observationally_fitted_mechanisms"
)


def _freeze_mapping(value: Mapping[str, Any], label: str) -> Mapping[str, Any]:
    def freeze(item: Any, path: str) -> Any:
        if isinstance(item, Mapping):
            return MappingProxyType({str(key): freeze(child, f"{path}.{key}") for key, child in item.items()})
        if isinstance(item, (list, tuple)):
            return tuple(freeze(child, f"{path}[]") for child in item)
        if isinstance(item, bool) or item is None or isinstance(item, (str, int)):
            return item
        if isinstance(item, float):
            if not math.isfinite(item):
                raise ValueError(f"{path} must contain only finite numbers.")
            return item
        raise TypeError(f"{path} contains unsupported value type {type(item).__name__}.")

    return freeze(value, label)


def _thaw(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw(item) for item in value]
    return value


@dataclass(frozen=True)
class PredictionReason:
    code: str
    message: str
    variable: str | None = None
    details: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.code, str) or not self.code.strip():
            raise ValueError("reason code must be a non-empty string.")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("reason message must be a non-empty string.")
        if self.variable is not None and (not isinstance(self.variable, str) or not self.variable.strip()):
            raise ValueError("reason variable must be a non-empty string or None.")
        if not isinstance(self.details, Mapping):
            raise TypeError("reason details must be a mapping.")
        object.__setattr__(self, "details", _freeze_mapping(self.details, "reason details"))

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "variable": self.variable, "details": _thaw(self.details)}


@dataclass(frozen=True)
class MechanismDiagnostic:
    variable: str
    mechanism_type: Literal["continuous", "binary"]
    fitting_method: str
    diagnostics: Mapping[str, Any]

    def __post_init__(self) -> None:
        for label, value in (("variable", self.variable), ("fitting_method", self.fitting_method)):
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{label} must be a non-empty string.")
        if self.mechanism_type not in {"continuous", "binary"}:
            raise ValueError("mechanism_type must be 'continuous' or 'binary'.")
        if not isinstance(self.diagnostics, Mapping):
            raise TypeError("diagnostics must be a mapping.")
        object.__setattr__(self, "diagnostics", _freeze_mapping(self.diagnostics, "mechanism diagnostics"))

    def to_dict(self) -> dict[str, Any]:
        return {
            "variable": self.variable,
            "mechanism_type": self.mechanism_type,
            "fitting_method": self.fitting_method,
            "diagnostics": _thaw(self.diagnostics),
        }


@dataclass(frozen=True)
class ConditionalPredictionReport:
    """Prediction record that never represents formal causal identification."""

    status: ConditionalPredictionStatus
    dataset_id: str
    dataset_fingerprint: str
    specification_id: str
    specification_version: str
    engineer_graph_id: str
    engineer_graph_version: str
    engineer_graph_fingerprint: str
    treatment: str | None
    outcome: str | None
    baseline_value: float | None
    target_value: float | None
    row_window: tuple[int, int] | None
    row_count: int | None
    reasons: tuple[PredictionReason, ...] = ()
    mechanism_diagnostics: tuple[MechanismDiagnostic, ...] = ()
    baseline_outcome: Mapping[str, Any] | None = None
    target_outcome: Mapping[str, Any] | None = None
    paired_difference: float | None = None
    intervention_assigned_nodes: tuple[str, ...] = ()
    regime_diagnostic: Mapping[str, Any] | None = None
    engineer_assumptions: tuple[str, ...] = ()
    model_assumptions: tuple[str, ...] = ()
    limitations: tuple[str, ...] = ()
    graph_origin: Literal["ENGINEER_DECLARED"] = field(default="ENGINEER_DECLARED", init=False)
    evidence_classification: str = field(default=_EVIDENCE_CLASSIFICATION, init=False)
    actual_intervention_executed: bool = field(default=False, init=False)
    parameter_uncertainty_quantified: bool = field(default=False, init=False)
    graph_uncertainty_quantified: bool = field(default=False, init=False)
    residual_spread_is_confidence_interval: bool = field(default=False, init=False)

    def __post_init__(self) -> None:
        if self.status not in {"CONDITIONALLY_PREDICTED", "ABSTAINED", "UNSUPPORTED"}:
            raise ValueError("status must be CONDITIONALLY_PREDICTED, ABSTAINED, or UNSUPPORTED.")
        for name in (
            "dataset_id", "specification_id", "specification_version", "engineer_graph_id",
            "engineer_graph_version",
        ):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string.")
        for name in ("treatment", "outcome"):
            value = getattr(self, name)
            if value is None and self.status != "CONDITIONALLY_PREDICTED":
                continue
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string for a prediction, or None for an abstention.")
        for name in ("dataset_fingerprint", "engineer_graph_fingerprint"):
            value = getattr(self, name)
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError(f"{name} must be a lowercase SHA-256 hex digest.")
        for name in ("baseline_value", "target_value"):
            value = getattr(self, name)
            if value is None:
                if self.status == "CONDITIONALLY_PREDICTED":
                    raise ValueError(f"{name} must be a finite number for a successful prediction.")
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
                if self.status == "CONDITIONALLY_PREDICTED":
                    raise ValueError(f"{name} must be a finite number for a successful prediction.")
                raise ValueError(f"{name} must be finite or None.")
            object.__setattr__(self, name, float(value))
        if self.row_window is None:
            if self.row_count is not None:
                raise ValueError("row_count must be None when row_window is unavailable.")
        else:
            if (
                not isinstance(self.row_window, Sequence)
                or isinstance(self.row_window, (str, bytes))
                or len(self.row_window) != 2
            ):
                raise ValueError("row_window must contain start and end row indices.")
            start, end = self.row_window
            if any(isinstance(value, bool) or not isinstance(value, int) for value in (start, end)) or start < 0 or end <= start:
                raise ValueError("row_window must be a non-empty half-open range of non-negative integer rows.")
            object.__setattr__(self, "row_window", (start, end))
            if isinstance(self.row_count, bool) or not isinstance(self.row_count, int) or self.row_count != end - start:
                raise ValueError("row_count must equal the number of rows in row_window.")
        if self.status == "CONDITIONALLY_PREDICTED" and self.row_window is None:
            raise ValueError("CONDITIONALLY_PREDICTED requires a resolved row window.")

        reasons = tuple(self.reasons)
        diagnostics = tuple(self.mechanism_diagnostics)
        engineer_assumptions = tuple(self.engineer_assumptions)
        model_assumptions = tuple(self.model_assumptions)
        limitations = tuple(self.limitations)
        intervention_assigned_nodes = tuple(self.intervention_assigned_nodes)
        if any(not isinstance(reason, PredictionReason) for reason in reasons):
            raise TypeError("reasons must contain PredictionReason values.")
        if any(not isinstance(item, MechanismDiagnostic) for item in diagnostics):
            raise TypeError("mechanism_diagnostics must contain MechanismDiagnostic values.")
        for label, values in (("engineer_assumptions", engineer_assumptions), ("model_assumptions", model_assumptions), ("limitations", limitations)):
            if any(not isinstance(value, str) or not value.strip() for value in values):
                raise ValueError(f"{label} must contain non-empty strings.")
        object.__setattr__(self, "reasons", reasons)
        object.__setattr__(self, "mechanism_diagnostics", diagnostics)
        object.__setattr__(self, "engineer_assumptions", engineer_assumptions)
        object.__setattr__(self, "model_assumptions", model_assumptions)
        object.__setattr__(self, "limitations", limitations)
        if any(not isinstance(name, str) or not name.strip() for name in intervention_assigned_nodes):
            raise ValueError("intervention_assigned_nodes must contain non-empty strings.")
        object.__setattr__(self, "intervention_assigned_nodes", intervention_assigned_nodes)
        if self.regime_diagnostic is not None:
            if not isinstance(self.regime_diagnostic, Mapping):
                raise TypeError("regime_diagnostic must be a mapping or None.")
            object.__setattr__(self, "regime_diagnostic", _freeze_mapping(self.regime_diagnostic, "regime_diagnostic"))

        successful = self.status == "CONDITIONALLY_PREDICTED"
        outputs_present = self.baseline_outcome is not None or self.target_outcome is not None or self.paired_difference is not None
        if successful:
            if self.baseline_outcome is None or self.target_outcome is None or self.paired_difference is None:
                raise ValueError("CONDITIONALLY_PREDICTED requires both outcome summaries and a paired difference.")
            if reasons:
                raise ValueError("CONDITIONALLY_PREDICTED cannot contain abstention reasons.")
            if isinstance(self.paired_difference, bool) or not isinstance(self.paired_difference, (int, float)) or not math.isfinite(float(self.paired_difference)):
                raise ValueError("paired_difference must be finite for a successful prediction.")
            object.__setattr__(self, "paired_difference", float(self.paired_difference))
            object.__setattr__(self, "baseline_outcome", _freeze_mapping(self.baseline_outcome, "baseline_outcome"))
            object.__setattr__(self, "target_outcome", _freeze_mapping(self.target_outcome, "target_outcome"))
        else:
            if outputs_present:
                raise ValueError("ABSTAINED and UNSUPPORTED reports must not contain prediction outputs.")
            if not reasons:
                raise ValueError("ABSTAINED and UNSUPPORTED reports require structured reasons.")
            if self.baseline_outcome is not None or self.target_outcome is not None or self.paired_difference is not None:
                raise ValueError("Abstention outputs must be None.")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "provenance": {
                "dataset_id": self.dataset_id,
                "dataset_fingerprint": self.dataset_fingerprint,
                "specification_id": self.specification_id,
                "specification_version": self.specification_version,
                "engineer_graph_id": self.engineer_graph_id,
                "engineer_graph_version": self.engineer_graph_version,
                "engineer_graph_fingerprint": self.engineer_graph_fingerprint,
                "graph_origin": self.graph_origin,
            },
            "treatment": self.treatment,
            "outcome": self.outcome,
            "baseline_value": self.baseline_value,
            "target_value": self.target_value,
            "row_window": (
                {"start_row": self.row_window[0], "end_row": self.row_window[1]}
                if self.row_window is not None else None
            ),
            "row_count": self.row_count,
            "mechanism_diagnostics": [item.to_dict() for item in self.mechanism_diagnostics],
            "intervention_assigned_nodes": list(self.intervention_assigned_nodes),
            "regime_diagnostic": _thaw(self.regime_diagnostic) if self.regime_diagnostic is not None else None,
            "baseline_outcome": _thaw(self.baseline_outcome) if self.baseline_outcome is not None else None,
            "target_outcome": _thaw(self.target_outcome) if self.target_outcome is not None else None,
            "paired_difference": self.paired_difference,
            "evidence_classification": self.evidence_classification,
            "actual_intervention_executed": self.actual_intervention_executed,
            "uncertainty": {
                "parameter_uncertainty_quantified": self.parameter_uncertainty_quantified,
                "graph_uncertainty_quantified": self.graph_uncertainty_quantified,
                "residual_spread_is_confidence_interval": self.residual_spread_is_confidence_interval,
            },
            "reasons": [item.to_dict() for item in self.reasons],
            "engineer_assumptions": list(self.engineer_assumptions),
            "model_assumptions": list(self.model_assumptions),
            "limitations": list(self.limitations),
        }
