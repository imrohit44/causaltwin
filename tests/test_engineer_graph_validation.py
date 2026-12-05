from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.engineer_graph import EngineerDeclaredDAG, EngineerDeclaredEdge
from causaltwin.engineer_graph_validation import validate_engineer_dag_compatibility
from causaltwin.specification import DatasetSpecification, VariableSpecification, VariableValidation


DATASET_ID = "ds_validation_01"


def _specification(
    *,
    treatment_roles: tuple[str, ...] = ("observed", "actionable"),
    treatment_intervention_eligible: bool = True,
    outcome_roles: tuple[str, ...] = ("observed", "outcome"),
    outcome_type: str = "binary",
    context_roles: tuple[str, ...] = ("observed",),
    context_discovery: bool = True,
    context_estimation: bool = True,
    treatment_validation: VariableValidation | None = VariableValidation(0, 10),
) -> DatasetSpecification:
    return DatasetSpecification(
        identifier="test_domain",
        version="2",
        domain_identifier="test",
        variables=(
            VariableSpecification(
                "treatment", "Treatment", treatment_roles, "continuous",
                validation=treatment_validation, discovery_eligible=True,
                estimation_eligible=True, intervention_eligible=treatment_intervention_eligible,
            ),
            VariableSpecification(
                "outcome", "Outcome", outcome_roles, outcome_type,
                discovery_eligible=True, estimation_eligible=True,
            ),
            VariableSpecification(
                "context", "Context", context_roles, "continuous",
                discovery_eligible=context_discovery, estimation_eligible=context_estimation,
            ),
        ),
    )


def _data() -> pd.DataFrame:
    return pd.DataFrame({
        "treatment": [1.0, 2.0, 3.0],
        "outcome": [0, 1, 0],
        "context": [3.0, 4.0, 5.0],
    })


def _graph(data: pd.DataFrame | None = None, *, dataset_id: str = DATASET_ID,
           specification: DatasetSpecification | None = None) -> EngineerDeclaredDAG:
    data = _data() if data is None else data
    specification = _specification() if specification is None else specification
    return EngineerDeclaredDAG(
        graph_id="declared_graph",
        version="1",
        dataset_id=dataset_id,
        variables=("treatment", "outcome", "context"),
        edges=(EngineerDeclaredEdge("treatment", "outcome"),),
        dataset_fingerprint=compute_dataset_fingerprint(data),
        specification_identifier=specification.identifier,
        specification_version=specification.version,
        author="Engineering review",
        source_reference="review-001",
        declared_at=datetime(2026, 12, 5, tzinfo=timezone.utc),
        assumptions=("The declared arrows are an engineering assumption.",),
    )


def _validate(data=None, specification=None, graph=None, **kwargs):
    data = _data() if data is None else data
    specification = _specification() if specification is None else specification
    graph = _graph(data, specification=specification) if graph is None else graph
    return validate_engineer_dag_compatibility(
        graph, dataset_id=DATASET_ID, data=data, specification=specification,
        treatment="treatment", outcome="outcome", **kwargs,
    )


def test_matching_registered_dataset_and_specification_are_compatible() -> None:
    report = _validate()
    assert report.compatible
    assert report.issues == ()
    assert report.checked_variables == ("treatment", "outcome", "context")


def test_dataset_id_and_fingerprint_mismatches_are_reported() -> None:
    data = _data()
    graph = _graph(data)
    report = validate_engineer_dag_compatibility(
        graph, dataset_id="ds_other", data=data, specification=_specification(),
    )
    assert {issue.code for issue in report.issues} == {"dataset_id_mismatch"}

    altered = data.copy()
    altered.loc[0, "treatment"] = 1.5
    report = _validate(data=altered, graph=graph)
    assert "dataset_fingerprint_mismatch" in {issue.code for issue in report.issues}
    fingerprint_issue = next(issue for issue in report.issues if issue.code == "dataset_fingerprint_mismatch")
    assert set(dict(fingerprint_issue.details)) == {"actual", "expected"}


def test_specification_identifier_and_version_mismatches_are_reported() -> None:
    data = _data()
    graph = _graph(data)
    changed = replace(_specification(), version="3")
    report = _validate(data=data, graph=graph, specification=changed)
    assert "specification_version_mismatch" in {issue.code for issue in report.issues}

    other_id = replace(_specification(), identifier="other_domain")
    report = _validate(data=data, graph=graph, specification=other_id)
    assert "specification_id_mismatch" in {issue.code for issue in report.issues}


def test_same_columns_with_different_values_do_not_match() -> None:
    original = _data()
    graph = _graph(original)
    changed = original.assign(context=[30.0, 40.0, 50.0])
    report = _validate(data=changed, graph=graph)
    assert "dataset_fingerprint_mismatch" in {issue.code for issue in report.issues}


def test_missing_variable_in_specification_and_data_has_variable_details() -> None:
    data = _data()
    spec = _specification()
    graph = _graph(data)
    without_data_column = data.drop(columns="context")
    report = _validate(data=without_data_column, graph=graph)
    assert any(issue.code == "variable_missing_from_data" and issue.variable == "context" for issue in report.issues)

    reduced = replace(spec, variables=spec.variables[:2])
    report = _validate(data=data, specification=reduced, graph=graph)
    assert any(issue.code == "variable_not_in_specification" and issue.variable == "context" for issue in report.issues)


@pytest.mark.parametrize(
    ("specification", "expected"),
    [
        (_specification(context_roles=("ignored",), context_discovery=False, context_estimation=False), "variable_ignored"),
        (_specification(context_roles=("ignored",), context_discovery=False, context_estimation=False), "variable_not_observed"),
        (_specification(context_discovery=False), "variable_not_discovery_eligible"),
        (_specification(context_estimation=False), "variable_not_estimation_eligible"),
        (_specification(outcome_type="categorical"), "unsupported_variable_type"),
    ],
)
def test_role_eligibility_and_unsupported_types_are_reported(specification, expected: str) -> None:
    report = _validate(specification=specification)
    assert any(issue.code == expected for issue in report.issues)
    assert any(issue.variable in {"context", "outcome"} for issue in report.issues)


@pytest.mark.parametrize(
    ("column", "values", "expected"),
    [
        ("context", [1.0, np.nan, 3.0], "null_values"),
        ("context", [1.0, np.inf, 3.0], "non_finite_values"),
        ("context", ["1", "2", "3"], "variable_not_numeric"),
        ("context", [True, False, True], "variable_not_numeric"),
        ("outcome", [0, 2, 1], "invalid_binary_values"),
    ],
)
def test_invalid_observed_values_are_rejected(column: str, values, expected: str) -> None:
    data = _data()
    data[column] = values
    report = _validate(data=data)
    assert any(issue.code == expected and issue.variable == column for issue in report.issues)


def test_treatment_must_be_actionable_intervention_eligible_and_within_bounds() -> None:
    no_intervention = _specification(treatment_roles=("observed",), treatment_intervention_eligible=False)
    report = _validate(specification=no_intervention)
    assert "treatment_role_missing" in {issue.code for issue in report.issues}
    assert "treatment_not_intervention_eligible" in {issue.code for issue in report.issues}

    data = _data()
    data.loc[2, "treatment"] = 12
    report = _validate(data=data)
    assert any(issue.code == "above_declared_maximum" and issue.variable == "treatment" for issue in report.issues)


def test_outcome_must_have_explicit_outcome_role_and_be_in_graph() -> None:
    no_outcome_role = _specification(outcome_roles=("observed",))
    report = _validate(specification=no_outcome_role)
    assert "outcome_role_missing" in {issue.code for issue in report.issues}
    report = validate_engineer_dag_compatibility(
        _graph(), dataset_id=DATASET_ID, data=_data(), specification=_specification(),
        treatment="missing_treatment", outcome="missing_outcome",
    )
    assert "treatment_not_in_graph" in {issue.code for issue in report.issues}
    assert "outcome_not_in_graph" in {issue.code for issue in report.issues}


def test_report_contains_structured_reason_codes_and_variable_details() -> None:
    data = _data()
    data.loc[1, "context"] = np.nan
    report = _validate(data=data)
    issue = next(issue for issue in report.issues if issue.code == "null_values")
    assert issue.variable == "context"
    assert dict(issue.details) == {"count": 1}
    assert report.compatible is False
