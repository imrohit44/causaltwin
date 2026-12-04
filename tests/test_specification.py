"""Tests for domain-neutral dataset contracts and structural capabilities."""

from __future__ import annotations

import json

import pytest

from causaltwin._telemetry import OBSERVABLE_COLUMNS
from causaltwin.specification import (
    FACTORY_DATASET_SPECIFICATION,
    DatasetSpecification,
    EventFieldSpecification,
    EventSpecification,
    TimeSpecification,
    VariableSpecification,
    VariableValidation,
    assess_dataset_capabilities,
)


def _generic_spec(*, categorical_sensor: bool = False) -> DatasetSpecification:
    return DatasetSpecification(
        identifier="water_process",
        version="2026.1",
        domain_identifier="water_treatment",
        variables=(
            VariableSpecification(
                "flow_rate",
                "Flow rate",
                ("observed", "actionable"),
                "continuous",
                "L/min",
                validation=VariableValidation(minimum=0),
                discovery_eligible=True,
                estimation_eligible=True,
                intervention_eligible=True,
            ),
            VariableSpecification(
                "tank_level",
                "Tank level",
                ("observed", "outcome"),
                "continuous",
                "%",
                discovery_eligible=True,
                estimation_eligible=True,
            ),
            VariableSpecification(
                "valve_state",
                "Valve state",
                ("observed",),
                "categorical" if categorical_sensor else "continuous",
                discovery_eligible=True,
            ),
        ),
        time=TimeSpecification(
            timestamp_column="recorded_at",
            timezone="UTC",
            expected_cadence=1,
            cadence_unit="second",
            ordering_policy="require_monotonic",
            duplicate_timestamp_policy="reject",
            gap_handling_policy="warn",
        ),
        events=EventSpecification(
            event_timestamp_field="event_time",
            event_type_field="event_name",
            affected_variable_field="affected_variable",
            schema=(
                EventFieldSpecification("event_time", "timestamp"),
                EventFieldSpecification("event_name", "categorical"),
                EventFieldSpecification("affected_variable", "string", required=False),
                EventFieldSpecification("details", "json", required=False),
            ),
        ),
        metadata={"source": "test fixture", "tags": ["local", "read-only"]},
        domain_config={"quality_profile": "water_default"},
    )


def test_valid_generic_specification_and_strict_json_serialization() -> None:
    spec = _generic_spec()
    assert spec.variable_map["flow_rate"].intervention_eligible is True
    assert spec.variable_map["tank_level"].roles == ("observed", "outcome")
    assert spec.time is not None and spec.time.timestamp_column == "recorded_at"
    assert spec.events is not None and spec.events.event_type_field == "event_name"
    assert json.loads(json.dumps(spec.to_dict(), allow_nan=False))["domain_identifier"] == "water_treatment"


def test_duplicate_variable_identifiers_are_rejected() -> None:
    variable = VariableSpecification("x", "X", ("observed",), "continuous")
    with pytest.raises(ValueError, match="unique"):
        DatasetSpecification("sample", "1", "generic", (variable, variable))


@pytest.mark.parametrize(
    "roles,intervention_eligible",
    [
        (("ignored", "observed"), False),
        (("outcome",), False),
        (("actionable", "observed"), False),
        (("observed",), True),
    ],
)
def test_invalid_role_combinations_are_rejected(roles, intervention_eligible) -> None:
    with pytest.raises(ValueError):
        VariableSpecification(
            "x",
            "X",
            roles,
            "continuous",
            intervention_eligible=intervention_eligible,
        )


def test_outcome_selection_requires_explicit_outcome_role_and_presence() -> None:
    spec = _generic_spec()
    available = [item.identifier for item in spec.variables] + ["recorded_at"]
    declared_outcome = assess_dataset_capabilities(
        spec,
        available_columns=available,
        selected_outcome="tank_level",
        selected_treatment="flow_rate",
        requested_operations=("estimation",),
    )
    not_an_outcome = assess_dataset_capabilities(
        spec,
        available_columns=available,
        selected_outcome="flow_rate",
        selected_treatment="valve_state",
        requested_operations=("estimation",),
    )
    missing_outcome = assess_dataset_capabilities(
        spec,
        available_columns=["flow_rate", "valve_state", "recorded_at"],
        selected_outcome="tank_level",
        selected_treatment="flow_rate",
        requested_operations=("estimation",),
    )
    assert declared_outcome.selected_outcome_status == "SUPPORTED"
    assert declared_outcome.operations["estimation"].status == "REQUIRES_EVIDENCE"
    assert not_an_outcome.selected_outcome_status == "UNSUPPORTED"
    assert not_an_outcome.operations["estimation"].status == "UNSUPPORTED"
    assert missing_outcome.selected_outcome_status == "UNSUPPORTED"


def test_valid_and_invalid_time_specifications() -> None:
    assert TimeSpecification(use_index=True, expected_cadence=1, cadence_unit="step").use_index
    with pytest.raises(ValueError, match="not both"):
        TimeSpecification(timestamp_column="time", use_index=True)
    with pytest.raises(ValueError, match="positive"):
        TimeSpecification(timestamp_column="time", expected_cadence=0, cadence_unit="s")
    with pytest.raises(ValueError, match="cadence_unit is required"):
        TimeSpecification(timestamp_column="time", expected_cadence=1)
    with pytest.raises(ValueError, match="Invalid gap"):
        TimeSpecification(timestamp_column="time", gap_handling_policy="silently_fill")


def test_valid_and_invalid_event_specifications() -> None:
    valid = _generic_spec().events
    assert valid is not None
    assert valid.affected_variable_field == "affected_variable"
    with pytest.raises(ValueError, match="timestamp field"):
        EventSpecification(
            "event_time",
            "kind",
            (EventFieldSpecification("event_time", "string"), EventFieldSpecification("kind", "categorical")),
        )
    with pytest.raises(ValueError, match="unique"):
        EventSpecification(
            "event_time",
            "kind",
            (EventFieldSpecification("event_time", "timestamp"), EventFieldSpecification("kind", "categorical"), EventFieldSpecification("kind", "string")),
        )
    with pytest.raises(ValueError, match="categorical or string"):
        EventSpecification(
            "event_time",
            "kind",
            (EventFieldSpecification("event_time", "timestamp"), EventFieldSpecification("kind", "binary")),
        )


def test_capabilities_report_missing_roles_and_unsupported_discovery_types() -> None:
    spec = _generic_spec(categorical_sensor=True)
    assessment = assess_dataset_capabilities(
        spec,
        available_columns=("flow_rate", "tank_level", "valve_state", "recorded_at"),
        selected_outcome="tank_level",
        selected_treatment="flow_rate",
        requested_operations=("discovery", "estimation", "intervention", "temporal_analysis", "event_analysis"),
        available_event_fields=("event_time", "event_name"),
    )
    assert assessment.schema_valid is True
    assert assessment.temporal_analysis_structurally_possible is True
    assert assessment.operations["discovery"].status == "UNSUPPORTED"
    assert "Categorical" in assessment.operations["discovery"].reasons[0]
    assert assessment.operations["estimation"].status == "REQUIRES_EVIDENCE"
    assert assessment.operations["intervention"].status == "REQUIRES_EVIDENCE"
    assert assessment.operations["event_analysis"].status == "REQUIRES_EVIDENCE"
    assert "does not establish causal" in assessment.scope_note


def test_capabilities_report_missing_required_variables() -> None:
    spec = _generic_spec()
    assessment = assess_dataset_capabilities(
        spec,
        available_columns=("flow_rate", "recorded_at"),
        requested_operations=("discovery",),
    )
    assert assessment.schema_valid is False
    assert assessment.missing_required_columns == ("tank_level", "valve_state")
    assert assessment.operations["discovery"].status == "UNSUPPORTED"


def test_capabilities_report_missing_declared_timestamp_column() -> None:
    spec = _generic_spec()
    assessment = assess_dataset_capabilities(
        spec,
        available_columns=("flow_rate", "tank_level", "valve_state"),
        requested_operations=("temporal_analysis",),
    )
    assert assessment.schema_valid is False
    assert "recorded_at" in assessment.missing_required_columns
    assert assessment.operations["temporal_analysis"].status == "UNSUPPORTED"


def test_factory_profile_matches_existing_schema_and_actionables() -> None:
    spec = FACTORY_DATASET_SPECIFICATION
    assert tuple(item.identifier for item in spec.variables) == OBSERVABLE_COLUMNS
    assert tuple(item.identifier for item in spec.variables if item.intervention_eligible) == (
        "machine_load_setpoint",
        "coolant_setpoint",
    )
    failure = spec.variable_map["failure"]
    assert failure.data_type == "binary"
    assert set(failure.validation.allowed_values) == {0, 1}
    assert "outcome" in failure.roles
    assert spec.metadata["default_seed"] == 42
    assessment = assess_dataset_capabilities(
        spec,
        available_columns=OBSERVABLE_COLUMNS,
        available_metadata={"index_available": True},
        selected_outcome="failure",
        selected_treatment="machine_load_setpoint",
        requested_operations=("discovery", "estimation", "intervention", "temporal_analysis"),
    )
    assert assessment.schema_valid is True
    assert assessment.temporal_analysis_structurally_possible is True
    assert assessment.actionable_variables == ("machine_load_setpoint", "coolant_setpoint")
    assert assessment.operations["discovery"].status == "SUPPORTED"
    assert assessment.operations["estimation"].status == "REQUIRES_EVIDENCE"
