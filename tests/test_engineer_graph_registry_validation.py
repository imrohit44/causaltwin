from __future__ import annotations

from datetime import datetime, timezone

import pandas as pd

from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.engineer_graph import EngineerDeclaredDAG, EngineerDeclaredEdge
from causaltwin.engineer_graph_validation import validate_registered_engineer_dag
from causaltwin.mcp.session import SessionRegistry
from causaltwin.specification import DatasetSpecification, VariableSpecification, VariableValidation


def _data(*, changed: bool = False) -> pd.DataFrame:
    offset = 10.0 if changed else 0.0
    return pd.DataFrame({
        "control": [1.0 + offset, 2.0 + offset, 3.0 + offset],
        "result": [0, 1, 0],
    })


def _spec(*, actionable: bool = True, outcome: bool = True) -> DatasetSpecification:
    return DatasetSpecification(
        identifier="test_process",
        version="1",
        domain_identifier="test",
        variables=(
            VariableSpecification(
                "control", "Control", ("observed", "actionable") if actionable else ("observed",),
                "continuous", validation=VariableValidation(0, 5),
                discovery_eligible=True, estimation_eligible=True,
                intervention_eligible=actionable,
            ),
            VariableSpecification(
                "result", "Result", ("observed", "outcome") if outcome else ("observed",),
                "binary", discovery_eligible=True, estimation_eligible=True,
            ),
        ),
    )


def _graph(data: pd.DataFrame, *, dataset_id: str = "ds_registry_test") -> EngineerDeclaredDAG:
    spec = _spec()
    return EngineerDeclaredDAG(
        graph_id="declared_test_graph",
        version="1",
        dataset_id=dataset_id,
        variables=("control", "result"),
        edges=(EngineerDeclaredEdge("control", "result"),),
        dataset_fingerprint=compute_dataset_fingerprint(data),
        specification_identifier=spec.identifier,
        specification_version=spec.version,
        author="Test engineer",
        source_reference="test-review",
        declared_at=datetime(2026, 12, 5, tzinfo=timezone.utc),
        assumptions=("The directed relation is an explicit test assumption.",),
    )


def _registry(data: pd.DataFrame | None = None, *, specification=True, dataset_id="ds_registry_test") -> SessionRegistry:
    registry = SessionRegistry()
    registry.register_dataset(
        _data() if data is None else data,
        dataset_id=dataset_id,
        specification=_spec() if specification else None,
    )
    return registry


def test_registered_dataset_compatibility_passes() -> None:
    data = _data()
    registry = _registry(data)
    report = validate_registered_engineer_dag(_graph(data), registry, treatment="control", outcome="result")
    assert report.compatible
    assert report.issues == ()


def test_unknown_dataset_id_fails_safely() -> None:
    registry = _registry()
    report = validate_registered_engineer_dag(_graph(_data(), dataset_id="ds_missing"), registry)
    assert not report.compatible
    assert report.issues[0].code == "dataset_not_found"


def test_missing_registered_specification_fails_safely() -> None:
    data = _data()
    registry = _registry(data, specification=False)
    report = validate_registered_engineer_dag(_graph(data), registry)
    assert not report.compatible
    assert report.issues[0].code == "specification_missing"


def test_unavailable_registered_dataset_fails_safely() -> None:
    registry = _registry()
    registry.get_dataset = lambda dataset_id: (_ for _ in ()).throw(RuntimeError("storage detail"))  # type: ignore[method-assign]
    report = validate_registered_engineer_dag(_graph(_data()), registry)
    assert not report.compatible
    assert report.issues[0].code == "dataset_unavailable"
    assert dict(report.issues[0].details) == {"error_type": "RuntimeError"}
    assert "storage detail" not in report.issues[0].message


def test_dataset_registered_under_another_id_fails() -> None:
    data = _data()
    registry = _registry(data, dataset_id="ds_another")
    report = validate_registered_engineer_dag(_graph(data), registry)
    assert report.issues[0].code == "dataset_not_found"


def test_matching_columns_but_changed_values_fail_fingerprint_validation() -> None:
    old = _data()
    registry = _registry(_data(changed=True))
    report = validate_registered_engineer_dag(_graph(old), registry)
    assert not report.compatible
    assert "dataset_fingerprint_mismatch" in {issue.code for issue in report.issues}


def test_registry_fingerprint_must_match_retrieved_data() -> None:
    data = _data()
    registry = _registry(data)
    registry.get_dataset_fingerprint = lambda dataset_id: "0" * 64  # type: ignore[method-assign]
    report = validate_registered_engineer_dag(_graph(data), registry)
    assert not report.compatible
    issue = next(issue for issue in report.issues if issue.code == "registry_fingerprint_mismatch")
    assert dict(issue.details) == {"registered": "0" * 64, "recomputed": compute_dataset_fingerprint(data)}


def test_treatment_and_outcome_checks_are_preserved() -> None:
    data = _data()
    registry = SessionRegistry()
    registry.register_dataset(data, dataset_id="ds_registry_test", specification=_spec(actionable=False, outcome=False))
    report = validate_registered_engineer_dag(_graph(data), registry, treatment="control", outcome="result")
    assert "treatment_role_missing" in {issue.code for issue in report.issues}
    assert "treatment_not_intervention_eligible" in {issue.code for issue in report.issues}
    assert "outcome_role_missing" in {issue.code for issue in report.issues}

