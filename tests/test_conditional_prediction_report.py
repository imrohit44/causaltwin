from __future__ import annotations

from dataclasses import FrozenInstanceError

import pytest

from causaltwin.simulation.conditional_prediction import (
    ConditionalPredictionReport,
    MechanismDiagnostic,
    PredictionReason,
)


def _report(**changes) -> ConditionalPredictionReport:
    fields = {
        "status": "CONDITIONALLY_PREDICTED",
        "dataset_id": "ds_example",
        "dataset_fingerprint": "a" * 64,
        "specification_id": "process_data",
        "specification_version": "1",
        "engineer_graph_id": "process_graph",
        "engineer_graph_version": "3",
        "engineer_graph_fingerprint": "b" * 64,
        "treatment": "control",
        "outcome": "failure",
        "baseline_value": 1.0,
        "target_value": 2.0,
        "row_window": (10, 110),
        "row_count": 100,
        "mechanism_diagnostics": (
            MechanismDiagnostic(
                variable="failure", mechanism_type="binary", fitting_method="logistic_irls_bernoulli",
                diagnostics={"n_rows": 100, "converged": True, "events": {"positive": 20, "negative": 80}},
            ),
        ),
        "baseline_outcome": {"mean": 0.2, "n_simulations": 100},
        "target_outcome": {"mean": 0.35, "n_simulations": 100},
        "paired_difference": 0.15,
        "engineer_assumptions": ("The declared graph reflects reviewed process knowledge.",),
        "model_assumptions": ("Conditional mechanisms use the declared graph parents.",),
        "limitations": ("Parameter and graph uncertainty are not quantified.",),
    }
    fields.update(changes)
    return ConditionalPredictionReport(**fields)


def test_successful_conditional_prediction_serializes_provenance_and_boundaries() -> None:
    report = _report()
    payload = report.to_dict()
    assert payload["status"] == "CONDITIONALLY_PREDICTED"
    assert payload["provenance"] == {
        "dataset_id": "ds_example",
        "dataset_fingerprint": "a" * 64,
        "specification_id": "process_data",
        "specification_version": "1",
        "engineer_graph_id": "process_graph",
        "engineer_graph_version": "3",
        "engineer_graph_fingerprint": "b" * 64,
        "graph_origin": "ENGINEER_DECLARED",
    }
    assert "identified" not in payload["evidence_classification"].lower()
    assert payload["actual_intervention_executed"] is False
    assert payload["uncertainty"] == {
        "parameter_uncertainty_quantified": False,
        "graph_uncertainty_quantified": False,
        "residual_spread_is_confidence_interval": False,
    }
    assert payload["row_window"] == {"start_row": 10, "end_row": 110}
    assert payload["mechanism_diagnostics"][0]["diagnostics"]["events"]["positive"] == 20
    assert payload["engineer_assumptions"] == ["The declared graph reflects reviewed process knowledge."]
    assert payload["model_assumptions"] == ["Conditional mechanisms use the declared graph parents."]


@pytest.mark.parametrize("status", ["ABSTAINED", "UNSUPPORTED"])
def test_non_prediction_status_requires_reason_and_null_outputs(status: str) -> None:
    report = _report(
        status=status,
        baseline_outcome=None,
        target_outcome=None,
        paired_difference=None,
        reasons=(PredictionReason("validation_failed", "Dataset did not pass compatibility validation."),),
    )
    payload = report.to_dict()
    assert payload["baseline_outcome"] is None
    assert payload["target_outcome"] is None
    assert payload["paired_difference"] is None
    assert payload["reasons"][0]["code"] == "validation_failed"


def test_nested_report_values_are_immutable_and_serialization_is_fresh() -> None:
    report = _report()
    with pytest.raises(TypeError):
        report.baseline_outcome["mean"] = 9.0  # type: ignore[index]
    payload = report.to_dict()
    payload["baseline_outcome"]["mean"] = 9.0
    assert report.to_dict()["baseline_outcome"]["mean"] == 0.2
    with pytest.raises(FrozenInstanceError):
        report.status = "ABSTAINED"  # type: ignore[misc]


@pytest.mark.parametrize(
    "changes",
    [
        {"status": "IDENTIFIED"},
        {"baseline_outcome": None},
        {"target_outcome": None},
        {"paired_difference": None},
        {"reasons": (PredictionReason("bad", "Cannot provide prediction."),)},
    ],
)
def test_success_status_rejects_invalid_output_combinations(changes) -> None:
    with pytest.raises(ValueError):
        _report(**changes)


@pytest.mark.parametrize("changes", [{"baseline_outcome": {"mean": float("nan")}}, {"paired_difference": float("inf")}])
def test_non_finite_prediction_outputs_are_rejected(changes) -> None:
    with pytest.raises(ValueError):
        _report(**changes)


def test_abstention_rejects_any_numeric_prediction() -> None:
    with pytest.raises(ValueError, match="must not contain prediction outputs"):
        _report(
            status="ABSTAINED",
            reasons=(PredictionReason("unsupported", "Mechanism is unsupported."),),
        )


def test_invalid_provenance_and_row_window_are_rejected() -> None:
    with pytest.raises(ValueError, match="dataset_fingerprint"):
        _report(dataset_fingerprint="not-a-digest")
    with pytest.raises(ValueError, match="row_count"):
        _report(row_count=99)

