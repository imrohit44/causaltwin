from __future__ import annotations

from datetime import datetime, timezone
from dataclasses import replace
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd
import pytest

from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.engineer_graph import EngineerDeclaredDAG, EngineerDeclaredEdge
from causaltwin.generic_ingestion import _parse_timestamps
from causaltwin.mcp.session import SessionRegistry
from causaltwin.simulation.conditional_prediction import ConditionalPredictionReport
from causaltwin.simulation.engineer_declared import EngineerDeclaredDAGSimulationProvider
from causaltwin.specification import DatasetSpecification, TimeSpecification, VariableSpecification, VariableValidation


DATASET_ID = "ds_declared_sim"


def _data(n: int = 240, *, constant_outcome: bool = False) -> pd.DataFrame:
    rng = np.random.default_rng(126)
    control = rng.normal(size=n)
    mediator = 1.1 * control + rng.normal(scale=0.55, size=n)
    p = 1 / (1 + np.exp(-1.2 * mediator))
    outcome = np.zeros(n, dtype=int) if constant_outcome else (rng.random(n) < p).astype(int)
    return pd.DataFrame({"control": control, "mediator": mediator, "outcome": outcome})


def _spec(*, time: TimeSpecification | None = TimeSpecification(use_index=True), version: str = "1", actionable=True, outcome_role=True, mediator_type="continuous") -> DatasetSpecification:
    return DatasetSpecification(
        identifier="declared_test", version=version, domain_identifier="test",
        variables=(
            VariableSpecification(
                "control", "Control", ("observed", "actionable") if actionable else ("observed",),
                "continuous", validation=VariableValidation(-5.0, 5.0),
                discovery_eligible=True, estimation_eligible=True, intervention_eligible=actionable,
            ),
            VariableSpecification(
                "mediator", "Mediator", ("observed",), mediator_type,
                discovery_eligible=True, estimation_eligible=True,
            ),
            VariableSpecification(
                "outcome", "Outcome", ("observed", "outcome") if outcome_role else ("observed",),
                "binary", validation=VariableValidation(0, 1, (0, 1)),
                discovery_eligible=True, estimation_eligible=True,
            ),
        ),
        time=time,
    )


def _graph(data: pd.DataFrame, spec: DatasetSpecification, *, dataset_id=DATASET_ID) -> EngineerDeclaredDAG:
    return EngineerDeclaredDAG(
        graph_id="declared_test_graph", version="4", dataset_id=dataset_id,
        variables=("control", "mediator", "outcome"),
        edges=(EngineerDeclaredEdge("control", "mediator"), EngineerDeclaredEdge("mediator", "outcome")),
        dataset_fingerprint=compute_dataset_fingerprint(data),
        specification_identifier=spec.identifier, specification_version=spec.version,
        author="reviewer", source_reference="engineering-document-1",
        declared_at=datetime(2026, 12, 5, tzinfo=timezone.utc),
        assumptions=("The declared process ordering is an engineering assumption.",),
    )


def _registry(data=None, spec=None, *, dataset_id=DATASET_ID) -> SessionRegistry:
    data = _data() if data is None else data
    spec = _spec() if spec is None else spec
    registry = SessionRegistry()
    registry.register_dataset(data, dataset_id=dataset_id, specification=spec)
    return registry


def _simulate(*, data=None, spec=None, graph=None, registry=None, **kwargs):
    data = _data() if data is None else data
    spec = _spec() if spec is None else spec
    graph = _graph(data, spec) if graph is None else graph
    registry = _registry(data, spec) if registry is None else registry
    options = {
        "treatment": "control", "outcome": "outcome", "baseline_value": -0.2,
        "target_value": 0.3, "single_regime_confirmed": True,
        "temporal_continuity_confirmed": True,
    }
    options.update(kwargs)
    return EngineerDeclaredDAGSimulationProvider(seed=8).simulate(graph, registry, **options)


def test_continuous_dag_prediction_is_paired_deterministic_and_carries_provenance() -> None:
    data, spec = _data(), _spec()
    graph, registry = _graph(data, spec), _registry(data, spec)
    first = _simulate(data=data, spec=spec, graph=graph, registry=registry)
    second = _simulate(data=data, spec=spec, graph=graph, registry=registry)
    assert first.status == "CONDITIONALLY_PREDICTED"
    assert first.paired_difference == second.paired_difference
    assert first.baseline_outcome["n_simulations"] == len(data)
    assert first.target_outcome["n_simulations"] == len(data)
    assert first.dataset_id == DATASET_ID
    assert first.engineer_graph_fingerprint == graph.fingerprint
    assert first.engineer_assumptions == graph.assumptions
    assert first.actual_intervention_executed is False
    assert first.parameter_uncertainty_quantified is False
    assert first.graph_uncertainty_quantified is False
    assert first.residual_spread_is_confidence_interval is False
    assert first.to_dict()["status"] == "CONDITIONALLY_PREDICTED"
    assert "IDENTIFIED" not in first.to_dict()["status"]
    assert first.intervention_assigned_nodes == ("control",)
    assert first.regime_diagnostic["status"] == "STABLE"
    assert first.regime_diagnostic["first_window"] == {"start_row": 0, "end_row": 120}
    assert first.regime_diagnostic["second_window"] == {"start_row": 120, "end_row": 240}
    assert "cannot establish stationarity" in first.regime_diagnostic["interpretation"]


def test_binary_mechanisms_use_logistic_irls() -> None:
    data, spec = _data(), _spec(mediator_type="binary")
    # Replace mediator with a declared binary variable and outcome remains binary.
    data["mediator"] = (data["mediator"] > 0).astype(int)
    # Keep enough positives and negatives for the existing IRLS minimum.
    result = _simulate(data=data, spec=spec)
    assert result.status == "CONDITIONALLY_PREDICTED", result.reasons
    methods = {item.variable: item.fitting_method for item in result.mechanism_diagnostics}
    assert methods["mediator"] == "logistic_irls_bernoulli"
    assert methods["outcome"] == "logistic_irls_bernoulli"


def test_binary_treatment_accepts_only_declared_binary_values() -> None:
    data, spec = _data(), _spec()
    data["control"] = (data["control"] > 0).astype(int)
    variables = list(spec.variables)
    control = variables[0]
    variables[0] = replace(
        control, data_type="binary", validation=VariableValidation(0, 1, (0, 1))
    )
    binary_spec = replace(spec, variables=tuple(variables))
    allowed = _simulate(data=data, spec=binary_spec, baseline_value=0, target_value=1)
    assert allowed.status == "CONDITIONALLY_PREDICTED", allowed.reasons
    invalid = _simulate(data=data, spec=binary_spec, baseline_value=0, target_value=0.5)
    assert invalid.status == "UNSUPPORTED"
    assert {reason.code for reason in invalid.reasons} & {"outside_declared_values", "invalid_binary_intervention"}


@pytest.mark.parametrize("which", ["unknown_dataset", "missing_spec", "mismatched_data", "spec_version"])
def test_registry_lineage_errors_abstain_without_numeric_outputs(which: str) -> None:
    data, spec = _data(), _spec()
    graph = _graph(data, spec)
    if which == "unknown_dataset":
        registry = _registry(data, spec, dataset_id="ds_other")
    elif which == "missing_spec":
        registry = _registry(data, None)
        # Explicitly register a matching dataset without a specification.
        registry = SessionRegistry()
        registry.register_dataset(data, dataset_id=DATASET_ID)
    elif which == "mismatched_data":
        changed = data.copy()
        changed.loc[0, "control"] += 0.5
        registry = _registry(changed, spec)
    else:
        registry = _registry(data, _spec(version="2"))
    result = _simulate(data=data, spec=spec, graph=graph, registry=registry)
    assert result.status in {"ABSTAINED", "UNSUPPORTED"}
    assert result.baseline_outcome is None and result.target_outcome is None
    assert result.paired_difference is None
    assert result.reasons


@pytest.mark.parametrize(
    ("spec", "options", "code"),
    [
        (_spec(actionable=False), {}, "treatment_role_missing"),
        (_spec(outcome_role=False), {}, "outcome_role_missing"),
        (_spec(mediator_type="categorical"), {}, "unsupported_variable_type"),
        (_spec(), {"single_regime_confirmed": False}, "single_regime_not_confirmed"),
        (_spec(), {"temporal_continuity_confirmed": False}, "temporal_continuity_not_confirmed"),
        (_spec(time=None), {}, "regime_assessment_unavailable"),
    ],
)
def test_role_type_and_regime_gates_abstain(spec, options, code: str) -> None:
    data = _data()
    result = _simulate(data=data, spec=spec, **options)
    assert result.status in {"ABSTAINED", "UNSUPPORTED"}
    assert code in {reason.code for reason in result.reasons}
    assert result.paired_difference is None


def test_declared_bounds_observed_support_and_binary_values_are_checked() -> None:
    out_of_bounds = _simulate(target_value=6.0)
    assert "above_declared_bound" in {reason.code for reason in out_of_bounds.reasons}
    outside_support = _simulate(target_value=4.9, baseline_value=-4.9)
    assert "outside_observed_support" in {reason.code for reason in outside_support.reasons}

    data = _data()
    spec = _spec(actionable=True)
    # Current control is continuous; binary contract mismatch is rejected by validation.
    binary_result = _simulate(data=data, spec=spec, baseline_value=0.0, target_value=1.0)
    assert binary_result.status == "CONDITIONALLY_PREDICTED"


def test_insufficient_regime_rows_and_binary_fit_failure_abstain() -> None:
    small = _data(50)
    result = _simulate(data=small)
    assert "insufficient_rows_for_regime_check" in {reason.code for reason in result.reasons}
    assert result.baseline_outcome is None

    failed = _simulate(data=_data(constant_outcome=True))
    assert "mechanism_fit_failed" in {reason.code for reason in failed.reasons}
    assert failed.target_outcome is None and failed.paired_difference is None


def test_missing_and_non_finite_measurements_are_rejected_by_registry_validation() -> None:
    for bad_value in (np.nan, np.inf):
        data = _data()
        data.loc[3, "mediator"] = bad_value
        result = _simulate(data=data)
        assert result.status == "ABSTAINED"
        assert result.target_outcome is None
        assert {reason.code for reason in result.reasons} & {"null_values", "non_finite_values"}


def test_invalid_non_finite_intervention_value_is_represented_without_fake_number() -> None:
    result = _simulate(target_value=float("nan"))
    assert result.status == "ABSTAINED"
    assert result.target_value is None
    assert result.paired_difference is None
    assert "invalid_intervention_value" in {reason.code for reason in result.reasons}


def test_cyclic_graph_boundary_defense_abstains() -> None:
    data, spec = _data(), _spec()
    graph = _graph(data, spec)
    object.__setattr__(graph, "edges", graph.edges + (EngineerDeclaredEdge("outcome", "control"),))
    result = _simulate(data=data, spec=spec, graph=graph)
    assert result.status == "UNSUPPORTED"
    assert "cyclic_or_invalid_graph" in {reason.code for reason in result.reasons}


def test_unordered_timestamp_and_detected_regime_change_abstain() -> None:
    data, spec = _data(), _spec(time=TimeSpecification(use_index=True, ordering_policy="unordered"))
    result = _simulate(data=data, spec=spec)
    assert "regime_assessment_unavailable" in {reason.code for reason in result.reasons}

    shifted = _data()
    shifted.loc[120:, "control"] += 10
    # Adjust spec bounds so compatibility passes and the monitor sees the shift.
    spec2 = DatasetSpecification(
        identifier="declared_test", version="1", domain_identifier="test",
        variables=(
            VariableSpecification("control", "Control", ("observed", "actionable"), "continuous", validation=VariableValidation(-20, 20), discovery_eligible=True, estimation_eligible=True, intervention_eligible=True),
            VariableSpecification("mediator", "Mediator", ("observed",), "continuous", discovery_eligible=True, estimation_eligible=True),
            VariableSpecification("outcome", "Outcome", ("observed", "outcome"), "binary", validation=VariableValidation(0, 1, (0, 1)), discovery_eligible=True, estimation_eligible=True),
        ), time=TimeSpecification(use_index=True),
    )
    changed = _simulate(data=shifted, spec=spec2, baseline_value=0.0, target_value=1.0)
    assert "regime_change_detected" in {reason.code for reason in changed.reasons}
    assert changed.regime_diagnostic["status"] == "CHANGE_DETECTED"
    assert changed.regime_diagnostic["first_window"] == {"start_row": 0, "end_row": 120}
    assert changed.regime_diagnostic["findings"]


def test_rare_binary_treatment_is_assigned_without_fitting_its_mechanism(monkeypatch) -> None:
    from causaltwin.monitoring.regime_monitor import RegimeMonitor

    original_assess = RegimeMonitor.assess
    monkeypatch.setattr(RegimeMonitor, "assess", lambda self, first, second: original_assess(self, first, first))
    rng = np.random.default_rng(221)
    n = 240
    driver = rng.normal(size=n)
    context = 0.6 * driver + rng.normal(size=n)
    control = np.zeros(n, dtype=int)
    control[[3, 21, 109]] = 1
    mediator = 0.7 * control + rng.normal(size=n)
    probability = 1 / (1 + np.exp(-0.7 * mediator - 0.3 * context))
    outcome = (rng.random(n) < probability).astype(int)
    data = pd.DataFrame({"driver": driver, "context": context, "control": control, "mediator": mediator, "outcome": outcome})
    spec = DatasetSpecification(
        identifier="rare_treatment", version="1", domain_identifier="test",
        variables=(
            VariableSpecification("driver", "Driver", ("observed",), "continuous", discovery_eligible=True, estimation_eligible=True),
            VariableSpecification("context", "Context", ("observed",), "continuous", discovery_eligible=True, estimation_eligible=True),
            VariableSpecification("control", "Treatment", ("observed", "actionable"), "binary", validation=VariableValidation(0, 1, (0, 1)), discovery_eligible=True, estimation_eligible=True, intervention_eligible=True),
            VariableSpecification("mediator", "Mediator", ("observed",), "continuous", discovery_eligible=True, estimation_eligible=True),
            VariableSpecification("outcome", "Outcome", ("observed", "outcome"), "binary", validation=VariableValidation(0, 1, (0, 1)), discovery_eligible=True, estimation_eligible=True),
        ), time=TimeSpecification(use_index=True),
    )
    graph = EngineerDeclaredDAG(
        graph_id="rare_graph", version="1", dataset_id=DATASET_ID,
        variables=("driver", "context", "control", "mediator", "outcome"),
        edges=(EngineerDeclaredEdge("driver", "context"), EngineerDeclaredEdge("context", "control"),
               EngineerDeclaredEdge("context", "outcome"), EngineerDeclaredEdge("control", "mediator"),
               EngineerDeclaredEdge("mediator", "outcome")),
        dataset_fingerprint=compute_dataset_fingerprint(data), specification_identifier=spec.identifier,
        specification_version=spec.version, author="reviewer", source_reference="fixture",
        declared_at=datetime(2026, 12, 5, tzinfo=timezone.utc), assumptions=("Declared structure for a test.",),
    )
    result = _simulate(data=data, spec=spec, graph=graph, registry=_registry(data, spec), treatment="control", baseline_value=0, target_value=1)
    assert result.status == "CONDITIONALLY_PREDICTED", result.reasons
    names = {item.variable for item in result.mechanism_diagnostics}
    assert "control" not in names
    assert {"driver", "context", "mediator", "outcome"} <= names
    assert result.intervention_assigned_nodes == ("control",)


def test_treatment_parents_only_fit_when_needed_on_an_independent_outcome_path(monkeypatch) -> None:
    from causaltwin.monitoring.regime_monitor import RegimeMonitor

    original_assess = RegimeMonitor.assess
    monkeypatch.setattr(RegimeMonitor, "assess", lambda self, first, second: original_assess(self, first, first))
    data, spec = _data(), _spec()
    data["unused_parent"] = np.random.default_rng(5).normal(size=len(data))
    variables = tuple(spec.variables) + (
        VariableSpecification("unused_parent", "Unused Parent", ("observed",), "continuous", discovery_eligible=True, estimation_eligible=True),
    )
    spec = replace(spec, variables=variables)
    graph = replace(_graph(data, spec), variables=("unused_parent", "control", "mediator", "outcome"), edges=(
        EngineerDeclaredEdge("unused_parent", "control"), EngineerDeclaredEdge("control", "mediator"), EngineerDeclaredEdge("mediator", "outcome"),
    ))
    result = _simulate(data=data, spec=spec, graph=graph, registry=_registry(data, spec))
    assert result.status == "CONDITIONALLY_PREDICTED", result.reasons
    assert {item.variable for item in result.mechanism_diagnostics} == {"mediator", "outcome"}


def test_disconnected_variables_are_not_fitted(monkeypatch) -> None:
    from causaltwin.monitoring.regime_monitor import RegimeMonitor

    original_assess = RegimeMonitor.assess
    monkeypatch.setattr(RegimeMonitor, "assess", lambda self, first, second: original_assess(self, first, first))
    data, spec = _data(), _spec()
    data["disconnected"] = np.random.default_rng(8).normal(size=len(data))
    spec = replace(spec, variables=tuple(spec.variables) + (
        VariableSpecification("disconnected", "Disconnected", ("observed",), "continuous", discovery_eligible=True, estimation_eligible=True),
    ))
    graph = replace(_graph(data, spec), variables=("control", "mediator", "outcome", "disconnected"))
    result = _simulate(data=data, spec=spec, graph=graph, registry=_registry(data, spec))
    assert result.status == "CONDITIONALLY_PREDICTED", result.reasons
    assert "disconnected" not in {item.variable for item in result.mechanism_diagnostics}


@pytest.mark.parametrize(
    ("time", "timestamp_values", "expected_code"),
    [
        (TimeSpecification(timestamp_column="ts", timezone="UTC", expected_cadence=1, cadence_unit="seconds", gap_handling_policy="reject"), None, None),
        (TimeSpecification(timestamp_column="ts", timezone="UTC", expected_cadence=1, cadence_unit="seconds", gap_handling_policy="reject"), "gap", "timestamp_gaps_rejected"),
        (TimeSpecification(timestamp_column="ts", timezone="UTC"), "naive", "timestamp_timezone_naive"),
        (TimeSpecification(timestamp_column="ts", timezone="America/New_York"), None, "timestamp_timezone_mismatch"),
        (TimeSpecification(timestamp_column="ts", timezone="UTC"), "missing", "timestamps_missing"),
        (TimeSpecification(use_index=True, gap_handling_policy="reject"), None, "gap_policy_without_cadence"),
        (TimeSpecification(use_index=True, gap_handling_policy="resample"), None, "gap_policy_without_cadence"),
        (TimeSpecification(timestamp_column="ts", timezone="UTC"), "duplicate", "duplicate_timestamps"),
        (TimeSpecification(timestamp_column="ts", timezone="UTC"), "unordered", "timestamps_not_monotonic"),
    ],
)
def test_timestamp_metadata_policies_are_checked(time, timestamp_values, expected_code) -> None:
    data = _data()
    base = pd.date_range("2026-01-01", periods=len(data), freq="s", tz=ZoneInfo("UTC"))
    if timestamp_values == "gap":
        base = base.to_series().reset_index(drop=True)
        base.iloc[120:] += pd.Timedelta(seconds=10)
        data["ts"] = base
    elif timestamp_values == "naive":
        data["ts"] = base.tz_localize(None)
    elif timestamp_values == "missing":
        base = base.to_series().reset_index(drop=True)
        base.iloc[100] = pd.NaT
        data["ts"] = base
    elif timestamp_values == "duplicate":
        base = base.to_series().reset_index(drop=True)
        base.iloc[100] = base.iloc[99]
        data["ts"] = base
    elif timestamp_values == "unordered":
        base = base.to_series().reset_index(drop=True)
        base.iloc[[100, 101]] = base.iloc[[101, 100]].to_numpy()
        data["ts"] = base
    else:
        data["ts"] = base
    spec = replace(_spec(time=None), time=time)
    graph = _graph(data, spec)
    result = _simulate(data=data, spec=spec, graph=graph, registry=_registry(data, spec))
    if expected_code is None:
        assert result.status == "CONDITIONALLY_PREDICTED", result.reasons
    else:
        assert result.regime_diagnostic["reason_code"] == expected_code
        assert result.paired_difference is None
        assert result.regime_diagnostic["status"] == "NOT_RUN"


@pytest.mark.parametrize("field", ["treatment", "outcome"])
def test_unhashable_treatment_and_outcome_arguments_abstain_cleanly(field) -> None:
    result = _simulate(**{field: ["not", "hashable"]})
    assert result.status == "ABSTAINED"
    assert result.paired_difference is None and result.baseline_outcome is None
    assert result.reasons[0].code == f"invalid_{field}_argument"


@pytest.mark.parametrize("timezone_name", ["UTC", "America/New_York"])
def test_ingestion_normalized_timezones_are_accepted(timezone_name) -> None:
    data = _data()
    data["ts"] = pd.date_range("2026-01-01", periods=len(data), freq="s").astype(str)
    time = TimeSpecification(timestamp_column="ts", timezone=timezone_name)
    issues, warnings = [], []
    data, _ = _parse_timestamps(data, time, issues, warnings)
    assert not issues
    assert data["ts"].dt.tz is not None
    spec = replace(_spec(time=None), time=time)
    result = _simulate(data=data, spec=spec, graph=_graph(data, spec), registry=_registry(data, spec))
    assert result.status == "CONDITIONALLY_PREDICTED", result.reasons
    assert result.row_window == (0, len(data))


@pytest.mark.parametrize(
    ("policy", "expected_status", "expected_reason"),
    [
        ("reject", "UNSUPPORTED", "timestamp_gaps_rejected"),
        ("warn", "CONDITIONALLY_PREDICTED", None),
        ("allow", "CONDITIONALLY_PREDICTED", None),
        ("resample", "UNSUPPORTED", "timestamp_resampling_unsupported"),
    ],
)
def test_cadence_gap_policies_are_reported_without_implied_resampling(policy, expected_status, expected_reason) -> None:
    data = _data()
    stamps = pd.date_range("2026-01-01", periods=len(data), freq="s").astype(str).to_series(index=data.index)
    stamps.iloc[120:] = (pd.to_datetime(stamps.iloc[120:]) + pd.Timedelta(seconds=10)).astype(str)
    data["ts"] = stamps
    time = TimeSpecification(
        timestamp_column="ts", timezone="UTC", expected_cadence=1,
        cadence_unit="seconds", gap_handling_policy=policy,
    )
    issues, warnings = [], []
    data, _ = _parse_timestamps(data, time, issues, warnings)
    spec = replace(_spec(time=None), time=time)
    result = _simulate(data=data, spec=spec, graph=_graph(data, spec), registry=_registry(data, spec))
    assert result.status == expected_status, result.reasons
    assert result.baseline_outcome is None if expected_status != "CONDITIONALLY_PREDICTED" else result.baseline_outcome is not None
    diagnostic = result.regime_diagnostic
    assert diagnostic["cadence"] == {"expected": 1, "unit": "seconds", "gap_count": 1, "policy": policy}
    if expected_reason:
        assert diagnostic["reason_code"] == expected_reason
        assert result.paired_difference is None
    elif policy == "warn":
        assert any(item["code"] == "timestamp_gaps" for item in diagnostic["findings"])
    else:
        assert diagnostic["status"] == "STABLE"
        assert diagnostic["findings"] == ()


def test_discovered_provider_regression_interface_and_results_unchanged() -> None:
    from tests.test_generic_simulation import _data as discovered_data, _report, _spec as discovered_spec
    from causaltwin.simulation.generic import FittedDAGSimulationProvider

    data, spec = discovered_data(), discovered_spec()
    result = FittedDAGSimulationProvider(seed=12).simulate(
        data, _report(data, spec), spec, treatment="control", outcome="result",
        target_value=0.8, baseline_value=-0.5, single_regime_confirmed=True,
    )
    assert result.status == "SIMULATED"
    assert result.actual_intervention_executed is False
    assert result.identification["status"] == "IDENTIFIED"
