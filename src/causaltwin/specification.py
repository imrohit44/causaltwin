"""Domain and dataset contracts used to describe telemetry without renaming it.

These specifications are declarative. They do not change ingestion, discovery,
estimation, or intervention behavior, and a successful capability assessment is
not evidence of causal identifiability or validity.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
import math
import re
from types import MappingProxyType
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

VariableRole = Literal["observed", "actionable", "outcome", "ignored"]
VariableDataType = Literal["continuous", "binary", "categorical", "integer_count"]
OrderingPolicy = Literal["require_monotonic", "sort", "unordered"]
DuplicateTimestampPolicy = Literal["reject", "allow", "aggregate"]
GapHandlingPolicy = Literal["allow", "warn", "reject", "resample"]
EventFieldType = Literal[
    "timestamp", "categorical", "string", "continuous", "binary", "integer_count", "json"
]
CapabilityStatus = Literal[
    "SUPPORTED", "UNSUPPORTED", "REQUIRES_EVIDENCE", "NOT_REQUESTED"
]
CapabilityOperation = Literal[
    "discovery", "estimation", "intervention", "temporal_analysis",
    "event_ingestion", "event_alignment", "event_analysis", "recommendation",
]
DiscoveryMethod = Literal["fci_kci", "pc_fisherz"]

_IDENTIFIER = re.compile(r"^[A-Za-z_][A-Za-z0-9_.-]*$")
_VARIABLE_TYPES = {"continuous", "binary", "categorical", "integer_count"}
_ROLES = {"observed", "actionable", "outcome", "ignored"}
_DISCOVERY_METHODS = {"fci_kci", "pc_fisherz"}
_OPERATIONS = {
    "discovery", "estimation", "intervention", "temporal_analysis",
    "event_ingestion", "event_alignment", "event_analysis", "recommendation",
}


def _identifier(value: str, name: str) -> None:
    if not isinstance(value, str) or not _IDENTIFIER.fullmatch(value):
        raise ValueError(f"{name} must be a stable identifier using letters, digits, '_', '.', or '-'.")


def _freeze_json(value: Any, path: str = "metadata") -> Any:
    """Freeze JSON-compatible metadata and reject values that cannot serialize strictly."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        if not math.isfinite(value):
            raise ValueError(f"{path} must not contain non-finite numbers.")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if not isinstance(key, str):
                raise ValueError(f"{path} keys must be strings.")
            frozen[key] = _freeze_json(item, f"{path}.{key}")
        return MappingProxyType(frozen)
    if isinstance(value, (list, tuple)):
        return tuple(_freeze_json(item, path) for item in value)
    raise ValueError(f"{path} must contain only JSON-compatible values.")


def _thaw_json(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {key: _thaw_json(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [_thaw_json(item) for item in value]
    return value


@dataclass(frozen=True)
class VariableValidation:
    """Optional value constraints; these describe validation and do not transform data."""

    minimum: float | None = None
    maximum: float | None = None
    allowed_values: tuple[str | int | float | bool, ...] | None = None
    nullable: bool = False

    def __post_init__(self) -> None:
        for name in ("minimum", "maximum"):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise ValueError(f"{name} must be a finite number or None.")
        if self.minimum is not None and self.maximum is not None and self.minimum > self.maximum:
            raise ValueError("minimum must not exceed maximum.")
        if self.allowed_values is not None:
            values = tuple(self.allowed_values)
            if not values:
                raise ValueError("allowed_values must not be empty when specified.")
            if any(not isinstance(v, (str, int, float, bool)) for v in values):
                raise ValueError("allowed_values must contain scalar string, numeric, or boolean values.")
            if any(isinstance(v, float) and not math.isfinite(v) for v in values):
                raise ValueError("allowed_values must not contain non-finite numbers.")
            if len(set((type(v).__name__, v) for v in values)) != len(values):
                raise ValueError("allowed_values must not contain duplicates.")
            object.__setattr__(self, "allowed_values", values)
        if not isinstance(self.nullable, bool):
            raise ValueError("nullable must be a boolean.")


@dataclass(frozen=True)
class VariableSpecification:
    """Declared meaning, role, type, and eligibility for one measurement column."""

    identifier: str
    display_name: str
    roles: tuple[VariableRole, ...]
    data_type: VariableDataType
    unit: str | None = None
    description: str | None = None
    validation: VariableValidation | None = None
    required: bool = True
    discovery_eligible: bool = False
    estimation_eligible: bool = False
    intervention_eligible: bool = False

    def __post_init__(self) -> None:
        _identifier(self.identifier, "identifier")
        if not isinstance(self.display_name, str) or not self.display_name.strip():
            raise ValueError("display_name must be a non-empty string.")
        if self.data_type not in _VARIABLE_TYPES:
            raise ValueError(f"Unsupported data_type {self.data_type!r}.")
        roles = tuple(self.roles)
        if not roles or any(role not in _ROLES for role in roles):
            raise ValueError(f"roles must contain one or more of {sorted(_ROLES)}.")
        if len(set(roles)) != len(roles):
            raise ValueError("roles must not contain duplicates.")
        role_set = set(roles)
        if "ignored" in role_set and len(role_set) != 1:
            raise ValueError("ignored cannot be combined with another role.")
        if ("outcome" in role_set or "actionable" in role_set) and "observed" not in role_set:
            raise ValueError("outcome and actionable variables must also have the observed role.")
        if "actionable" in role_set and not self.intervention_eligible:
            raise ValueError("actionable role requires explicit intervention_eligible=True.")
        if self.intervention_eligible and "actionable" not in role_set:
            raise ValueError("intervention_eligible=True requires the actionable role.")
        for name in ("required", "discovery_eligible", "estimation_eligible", "intervention_eligible"):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean.")
        if "ignored" in role_set and any(
            (self.discovery_eligible, self.estimation_eligible, self.intervention_eligible)
        ):
            raise ValueError("ignored variables cannot be eligible for analysis or intervention.")
        if (self.discovery_eligible or self.estimation_eligible or self.intervention_eligible) and "observed" not in role_set:
            raise ValueError("analysis-eligible variables must have the observed role.")
        if self.unit is not None and not self.unit.strip():
            raise ValueError("unit must be a non-empty string or None.")
        if self.description is not None and not self.description.strip():
            raise ValueError("description must be a non-empty string or None.")
        if self.validation is not None and not isinstance(self.validation, VariableValidation):
            raise ValueError("validation must be a VariableValidation instance or None.")
        if self.validation is not None:
            if self.data_type == "categorical" and (
                self.validation.minimum is not None or self.validation.maximum is not None
            ):
                raise ValueError("categorical variables cannot declare numeric minimum/maximum constraints.")
            if self.data_type in {"continuous", "binary", "integer_count"} and self.validation.allowed_values is not None:
                if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in self.validation.allowed_values):
                    raise ValueError("numeric variables must declare numeric allowed_values.")
            if self.data_type == "binary" and self.validation.allowed_values is not None:
                if any(isinstance(value, bool) for value in self.validation.allowed_values) or set(self.validation.allowed_values) != {0, 1}:
                    raise ValueError("binary variables with allowed_values must declare exactly numeric {0, 1}.")
        object.__setattr__(self, "roles", roles)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["validation"] = asdict(self.validation) if self.validation else None
        return result


@dataclass(frozen=True)
class TimeSpecification:
    """Time axis declaration for measurements; an index and column are alternatives."""

    timestamp_column: str | None = None
    use_index: bool = False
    timezone: str | None = None
    expected_cadence: float | None = None
    cadence_unit: str | None = None
    ordering_policy: OrderingPolicy = "require_monotonic"
    duplicate_timestamp_policy: DuplicateTimestampPolicy = "reject"
    gap_handling_policy: GapHandlingPolicy = "warn"

    def __post_init__(self) -> None:
        if self.timestamp_column is not None:
            _identifier(self.timestamp_column, "timestamp_column")
        if not isinstance(self.use_index, bool):
            raise ValueError("use_index must be a boolean.")
        if self.timestamp_column is not None and self.use_index:
            raise ValueError("Specify timestamp_column or use_index, not both.")
        if self.timezone is not None and not self.timezone.strip():
            raise ValueError("timezone must be a non-empty string or None.")
        if self.timezone is not None:
            try:
                ZoneInfo(self.timezone)
            except (ZoneInfoNotFoundError, ValueError) as exc:
                raise ValueError(f"Unknown event timezone {self.timezone!r}.") from exc
        if self.expected_cadence is not None and (
            isinstance(self.expected_cadence, bool)
            or not isinstance(self.expected_cadence, (int, float))
            or not math.isfinite(float(self.expected_cadence))
            or self.expected_cadence <= 0
        ):
            raise ValueError("expected_cadence must be a finite positive number.")
        if self.expected_cadence is not None and not self.cadence_unit:
            raise ValueError("cadence_unit is required when expected_cadence is specified.")
        if self.expected_cadence is None and self.cadence_unit is not None:
            raise ValueError("cadence_unit requires expected_cadence.")
        if self.cadence_unit is not None and not self.cadence_unit.strip():
            raise ValueError("cadence_unit must be a non-empty string.")
        if self.ordering_policy not in {"require_monotonic", "sort", "unordered"}:
            raise ValueError("Invalid ordering_policy.")
        if self.duplicate_timestamp_policy not in {"reject", "allow", "aggregate"}:
            raise ValueError("Invalid duplicate_timestamp_policy.")
        if self.gap_handling_policy not in {"allow", "warn", "reject", "resample"}:
            raise ValueError("Invalid gap_handling_policy.")


@dataclass(frozen=True)
class EventFieldSpecification:
    """Schema for a field in a separate event record, not a measurement variable."""

    identifier: str
    data_type: EventFieldType
    required: bool = True
    description: str | None = None

    def __post_init__(self) -> None:
        _identifier(self.identifier, "event field identifier")
        if self.data_type not in {
            "timestamp", "categorical", "string", "continuous", "binary", "integer_count", "json"
        }:
            raise ValueError(f"Unsupported event field data_type {self.data_type!r}.")
        if not isinstance(self.required, bool):
            raise ValueError("required must be a boolean.")
        if self.description is not None and not self.description.strip():
            raise ValueError("description must be a non-empty string or None.")


@dataclass(frozen=True)
class EventSpecification:
    """Declaration of a separate, timestamped event stream."""

    event_timestamp_field: str
    event_type_field: str
    schema: tuple[EventFieldSpecification, ...]
    affected_variable_field: str | None = None
    entity_field: str | None = None
    event_id_field: str | None = None
    attributes_field: str | None = None
    timezone: str | None = None
    ordering_policy: Literal["preserve", "require_monotonic", "sort"] = "preserve"

    def __post_init__(self) -> None:
        _identifier(self.event_timestamp_field, "event_timestamp_field")
        _identifier(self.event_type_field, "event_type_field")
        for name in ("affected_variable_field", "entity_field", "event_id_field", "attributes_field"):
            value = getattr(self, name)
            if value is not None:
                _identifier(value, name)
        if self.timezone is not None and not self.timezone.strip():
            raise ValueError("timezone must be a non-empty string or None.")
        if self.ordering_policy not in {"preserve", "require_monotonic", "sort"}:
            raise ValueError("Invalid event ordering_policy.")
        fields = tuple(self.schema)
        if any(not isinstance(item, EventFieldSpecification) for item in fields):
            raise ValueError("schema must contain EventFieldSpecification instances.")
        names = [item.identifier for item in fields]
        if len(names) != len(set(names)):
            raise ValueError("event schema field identifiers must be unique.")
        by_name = {item.identifier: item for item in fields}
        if self.event_timestamp_field not in by_name or by_name[self.event_timestamp_field].data_type != "timestamp":
            raise ValueError("event_timestamp_field must refer to a timestamp field in schema.")
        if self.event_type_field not in by_name or by_name[self.event_type_field].data_type not in {"categorical", "string"}:
            raise ValueError("event_type_field must refer to a categorical or string field in schema.")
        if self.affected_variable_field is not None:
            field_spec = by_name.get(self.affected_variable_field)
            if field_spec is None or field_spec.data_type not in {"categorical", "string"}:
                raise ValueError("affected_variable_field must refer to a categorical or string schema field.")
        for name in ("entity_field", "event_id_field"):
            value = getattr(self, name)
            if value is not None and (value not in by_name or by_name[value].data_type not in {"categorical", "string"}):
                raise ValueError(f"{name} must refer to a categorical or string schema field.")
        if self.attributes_field is not None and (
            self.attributes_field not in by_name or by_name[self.attributes_field].data_type != "json"
        ):
            raise ValueError("attributes_field must refer to a json schema field.")
        object.__setattr__(self, "schema", fields)


@dataclass(frozen=True)
class DatasetSpecification:
    """Versioned domain/data contract; event records remain separate from measurements."""

    identifier: str
    version: str
    domain_identifier: str
    variables: tuple[VariableSpecification, ...]
    time: TimeSpecification | None = None
    events: EventSpecification | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    domain_config: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        _identifier(self.identifier, "identifier")
        _identifier(self.domain_identifier, "domain_identifier")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("version must be a non-empty string.")
        variables = tuple(self.variables)
        if not variables or any(not isinstance(item, VariableSpecification) for item in variables):
            raise ValueError("variables must contain one or more VariableSpecification instances.")
        names = [item.identifier for item in variables]
        if len(names) != len(set(names)):
            raise ValueError("variable identifiers must be unique.")
        if self.time is not None and not isinstance(self.time, TimeSpecification):
            raise ValueError("time must be a TimeSpecification instance or None.")
        if self.events is not None and not isinstance(self.events, EventSpecification):
            raise ValueError("events must be an EventSpecification instance or None.")
        if self.time and self.time.timestamp_column in set(names):
            raise ValueError("timestamp_column is temporal metadata and must not duplicate a measurement variable.")
        object.__setattr__(self, "variables", variables)
        object.__setattr__(self, "metadata", _freeze_json(self.metadata, "metadata"))
        object.__setattr__(self, "domain_config", _freeze_json(self.domain_config, "domain_config"))

    @property
    def variable_map(self) -> Mapping[str, VariableSpecification]:
        return MappingProxyType({item.identifier: item for item in self.variables})

    def to_dict(self) -> dict[str, Any]:
        return {
            "identifier": self.identifier,
            "version": self.version,
            "domain_identifier": self.domain_identifier,
            "variables": [item.to_dict() for item in self.variables],
            "time": asdict(self.time) if self.time else None,
            "events": asdict(self.events) if self.events else None,
            "metadata": _thaw_json(self.metadata),
            "domain_config": _thaw_json(self.domain_config),
        }


@dataclass(frozen=True)
class OperationCapability:
    status: CapabilityStatus
    reasons: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {"status": self.status, "reasons": list(self.reasons)}


@dataclass(frozen=True)
class DatasetCapabilityAssessment:
    """Structural capability result; never a causal validity or estimator guarantee."""

    dataset_identifier: str
    schema_valid: bool
    available_columns: tuple[str, ...]
    missing_required_columns: tuple[str, ...]
    undeclared_columns: tuple[str, ...]
    available_roles: tuple[str, ...]
    selected_outcome_status: CapabilityStatus
    selected_treatment_status: CapabilityStatus
    actionable_variables: tuple[str, ...]
    temporal_analysis_structurally_possible: bool
    operations: Mapping[str, OperationCapability]
    reasons: tuple[str, ...]
    scope_note: str = (
        "Structural assessment only; this does not establish causal identifiability, sample sufficiency, "
        "positivity, valid interventions, temporal validity, or model accuracy."
    )

    def __post_init__(self) -> None:
        object.__setattr__(self, "operations", MappingProxyType(dict(self.operations)))

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_identifier": self.dataset_identifier,
            "schema_valid": self.schema_valid,
            "available_columns": list(self.available_columns),
            "missing_required_columns": list(self.missing_required_columns),
            "undeclared_columns": list(self.undeclared_columns),
            "available_roles": list(self.available_roles),
            "selected_outcome_status": self.selected_outcome_status,
            "selected_treatment_status": self.selected_treatment_status,
            "actionable_variables": list(self.actionable_variables),
            "temporal_analysis_structurally_possible": self.temporal_analysis_structurally_possible,
            "operations": {name: capability.to_dict() for name, capability in self.operations.items()},
            "reasons": list(self.reasons),
            "scope_note": self.scope_note,
        }


def assess_dataset_capabilities(
    specification: DatasetSpecification,
    *,
    available_columns: Sequence[str],
    available_metadata: Mapping[str, Any] | None = None,
    available_event_fields: Sequence[str] | None = None,
    selected_outcome: str | None = None,
    selected_treatment: str | None = None,
    requested_operations: Sequence[CapabilityOperation] = (
        "discovery", "estimation", "intervention", "temporal_analysis", "event_analysis"
    ),
    discovery_method: DiscoveryMethod = "fci_kci",
) -> DatasetCapabilityAssessment:
    """Assess structural readiness from declared schema and available column names only."""
    if not isinstance(specification, DatasetSpecification):
        raise TypeError("specification must be a DatasetSpecification.")
    columns = tuple(available_columns)
    if any(not isinstance(column, str) or not column for column in columns):
        raise ValueError("available_columns must contain non-empty strings.")
    if discovery_method not in _DISCOVERY_METHODS:
        raise ValueError(f"discovery_method must be one of {sorted(_DISCOVERY_METHODS)}.")
    operations_requested = tuple(requested_operations)
    if any(operation not in _OPERATIONS for operation in operations_requested):
        raise ValueError(f"requested_operations must be drawn from {sorted(_OPERATIONS)}.")
    if len(set(operations_requested)) != len(operations_requested):
        raise ValueError("requested_operations must not contain duplicates.")
    metadata = {} if available_metadata is None else available_metadata
    if not isinstance(metadata, Mapping):
        raise ValueError("available_metadata must be a mapping when supplied.")
    index_available = metadata.get("index_available", False)
    if not isinstance(index_available, bool):
        raise ValueError("available_metadata['index_available'] must be a boolean.")

    available = set(columns)
    declared = specification.variable_map
    missing_variables = tuple(
        item.identifier for item in specification.variables
        if item.required and item.identifier not in available
    )
    time_column = specification.time.timestamp_column if specification.time else None
    missing_time_column = bool(time_column and time_column not in available)
    missing = missing_variables + ((time_column,) if missing_time_column else ())
    extras = tuple(column for column in columns if column not in declared and column != (specification.time.timestamp_column if specification.time else None))
    duplicate_columns = len(columns) != len(available)
    schema_valid = not missing and not duplicate_columns
    reasons: list[str] = []
    if missing:
        reasons.append(f"Required declared variables are missing: {list(missing)}.")
    if duplicate_columns:
        reasons.append("Available columns contain duplicate names.")

    present_vars = [item for item in specification.variables if item.identifier in available]
    roles = tuple(sorted({role for item in present_vars for role in item.roles}))
    actionable = tuple(
        item.identifier for item in present_vars
        if "actionable" in item.roles and item.intervention_eligible
    )

    def selection_status(name: str | None, role: str) -> CapabilityStatus:
        if name is None:
            return "NOT_REQUESTED"
        item = declared.get(name)
        if item is None or role not in item.roles:
            return "UNSUPPORTED"
        return "SUPPORTED" if name in available else "UNSUPPORTED"

    outcome_status = selection_status(selected_outcome, "outcome")
    if selected_outcome is not None:
        outcome_spec = declared.get(selected_outcome)
        if outcome_spec is not None and not outcome_spec.estimation_eligible:
            outcome_status = "UNSUPPORTED"
    treatment_status = selection_status(selected_treatment, "observed")
    if selected_treatment is not None:
        item = declared.get(selected_treatment)
        if item is not None and not item.estimation_eligible:
            treatment_status = "UNSUPPORTED"

    def result(status: CapabilityStatus, *why: str) -> OperationCapability:
        return OperationCapability(status, tuple(why))

    operation_results: dict[str, OperationCapability] = {}
    eligible_discovery = [item for item in present_vars if item.discovery_eligible]
    unsupported_discovery = [item.identifier for item in eligible_discovery if item.data_type == "categorical"]
    uncertain_discovery = [item.identifier for item in eligible_discovery if item.data_type == "integer_count"]
    if not schema_valid:
        discovery_result = result("UNSUPPORTED", "The declared schema is incomplete or available columns are duplicated.")
    elif len(eligible_discovery) < 2:
        discovery_result = result("UNSUPPORTED", "At least two present, discovery-eligible observed variables are required.")
    elif unsupported_discovery:
        discovery_result = result("UNSUPPORTED", f"Categorical discovery variables are not supported by the declared FCI/KCI and PC/Fisher-Z paths: {unsupported_discovery}.")
    elif discovery_method == "pc_fisherz" and any(item.data_type == "binary" for item in eligible_discovery):
        discovery_result = result("UNSUPPORTED", "PC/Fisher-Z is configured for continuous variables; declared binary variables are not included in that track.")
    elif uncertain_discovery:
        discovery_result = result("REQUIRES_EVIDENCE", f"Integer/count variables need method-specific validation before numeric CI testing: {uncertain_discovery}.")
    else:
        binary_note = " Binary variables use numeric encoding in the current KCI path and require calibration." if discovery_method == "fci_kci" and any(item.data_type == "binary" for item in eligible_discovery) else ""
        discovery_result = result("SUPPORTED", "Declared eligible variable types are structurally compatible with the selected discovery track; sample and statistical assumptions remain unassessed." + binary_note)

    if selected_outcome is None or selected_treatment is None:
        estimation_result = result("UNSUPPORTED", "Select an explicitly declared outcome and an estimation-eligible treatment.")
    elif outcome_status != "SUPPORTED" or treatment_status != "SUPPORTED":
        estimation_result = result("UNSUPPORTED", "The selected treatment/outcome is missing, undeclared, or lacks the required role and eligibility.")
    elif not schema_valid:
        estimation_result = result("UNSUPPORTED", "The declared schema is incomplete or available columns are duplicated.")
    elif declared[selected_outcome].data_type not in {"continuous", "binary"}:
        estimation_result = result("UNSUPPORTED", "The current estimator supports declared continuous or binary outcomes only.")
    else:
        estimation_result = result("REQUIRES_EVIDENCE", "Graph identification, adjustment validity, regime eligibility, positivity/support, and estimator checks must still pass on the actual data.")

    if not actionable:
        intervention_result = result("UNSUPPORTED", "No present variable is explicitly declared actionable and intervention-eligible.")
    else:
        intervention_result = result("REQUIRES_EVIDENCE", "A declared actionable variable is only a candidate; an intervention provider, feasible range, and intervention evidence are not established by this schema assessment.")

    time_available = bool(
        specification.time
        and (
            (specification.time.use_index and index_available)
            or (time_column is not None and time_column in available)
        )
    )
    temporal_possible = bool(schema_valid and time_available)
    temporal_result = (
        result("REQUIRES_EVIDENCE", "A time axis is declared and available; cadence quality and a time-aware analysis method are not verified.")
        if temporal_possible else result("UNSUPPORTED", "A timestamp column or declared time index is not available.")
    )

    if specification.events is None:
        event_result = result("UNSUPPORTED", "No separate event schema is declared.")
        event_ingestion_result = event_alignment_result = event_result
    else:
        event_fields = set(available_event_fields or ())
        missing_event_fields = tuple(
            item.identifier for item in specification.events.schema
            if item.required and item.identifier not in event_fields
        )
        event_ingestion_result = result(
            "SUPPORTED" if specification.events.timezone else "UNSUPPORTED",
            "Separate event records can be ingested using the declared event schema; records remain outside the measurement table."
            if specification.events.timezone else "Event ingestion requires an explicit timezone interpretation in the event schema.",
        )
        if not schema_valid or not specification.time or not (
            specification.time.timestamp_column is not None
            and specification.time.timestamp_column in available
        ):
            event_alignment_result = result("UNSUPPORTED", "Alignment requires a valid measurement schema and an available declared timestamp column.")
        elif not specification.time or not specification.time.timezone or not specification.events.timezone:
            event_alignment_result = result("UNSUPPORTED", "Alignment requires explicit timezones for both measurement and event timestamps.")
        else:
            event_alignment_result = result("REQUIRES_EVIDENCE", "Timestamp alignment is available after a validated event stream is ingested; alignment does not create causal variables.")
        event_result = result(
            "REQUIRES_EVIDENCE",
            "Raw event analysis requires validated event records and a separately defined analysis; event-derived features are not currently included in causal discovery."
            if not missing_event_fields else f"Required event fields are not present in supplied event metadata: {list(missing_event_fields)}.",
        )

    recommendation_result = (
        result("REQUIRES_EVIDENCE", "Recommendation requires a selected outcome, feasible action set, explicit objective/cost/safety constraints, and validated prediction evidence.")
        if actionable else result("UNSUPPORTED", "No explicitly intervention-eligible variable is declared.")
    )
    result_by_name = {
        "discovery": discovery_result,
        "estimation": estimation_result,
        "intervention": intervention_result,
        "temporal_analysis": temporal_result,
        "event_analysis": event_result,
        "event_ingestion": event_ingestion_result,
        "event_alignment": event_alignment_result,
        "recommendation": recommendation_result,
    }
    for operation in operations_requested:
        operation_results[operation] = result_by_name[operation]
    if extras:
        reasons.append(f"Available columns not declared as measurements or the time column: {list(extras)}.")
    return DatasetCapabilityAssessment(
        dataset_identifier=specification.identifier,
        schema_valid=schema_valid,
        available_columns=columns,
        missing_required_columns=missing,
        undeclared_columns=extras,
        available_roles=roles,
        selected_outcome_status=outcome_status,
        selected_treatment_status=treatment_status,
        actionable_variables=actionable,
        temporal_analysis_structurally_possible=temporal_possible,
        operations=operation_results,
        reasons=tuple(reasons),
    )


def factory_dataset_specification() -> DatasetSpecification:
    """Return the declarative contract matching the existing factory observable schema."""
    return DatasetSpecification(
        identifier="factory_telemetry",
        version="1",
        domain_identifier="factory",
        variables=(
            VariableSpecification("machine_load_setpoint", "Machine load setpoint", ("observed", "actionable"), "continuous", "fraction", "Operator/controller target load fraction.", VariableValidation(0.10, 1.00), discovery_eligible=True, estimation_eligible=True, intervention_eligible=True),
            VariableSpecification("machine_load", "Machine load", ("observed",), "continuous", "fraction", "Actual realized machine load fraction.", VariableValidation(0.10, 1.00), discovery_eligible=True, estimation_eligible=True),
            VariableSpecification("coolant_setpoint", "Coolant setpoint", ("observed", "actionable"), "continuous", "L/min", "Operator/controller target coolant flow rate.", VariableValidation(5.0, 40.0), discovery_eligible=True, estimation_eligible=True, intervention_eligible=True),
            VariableSpecification("coolant_flow", "Coolant flow", ("observed",), "continuous", "L/min", "Measured coolant flow rate.", VariableValidation(5.0, 40.0), discovery_eligible=True, estimation_eligible=True),
            VariableSpecification("temperature", "Temperature", ("observed", "outcome"), "continuous", "degC", "Measured machine operating temperature.", VariableValidation(20.0, 115.0), discovery_eligible=True, estimation_eligible=True),
            VariableSpecification("vibration", "Vibration", ("observed",), "continuous", "mm/s RMS", "Measured mechanical vibration.", VariableValidation(0.1, 8.5), discovery_eligible=True, estimation_eligible=True),
            VariableSpecification("pressure", "Pressure", ("observed",), "continuous", "bar", "Measured hydraulic/operating pressure.", VariableValidation(10.0, 180.0), discovery_eligible=True, estimation_eligible=True),
            VariableSpecification("failure", "Failure", ("observed", "outcome"), "binary", "boolean", "Binary equipment failure indicator.", VariableValidation(0.0, 1.0, (0, 1)), discovery_eligible=True, estimation_eligible=True),
        ),
        time=TimeSpecification(use_index=True, expected_cadence=1.0, cadence_unit="simulator timestep", ordering_policy="require_monotonic", duplicate_timestamp_policy="reject", gap_handling_policy="warn"),
        events=EventSpecification(
            event_timestamp_field="timestamp",
            event_type_field="event_type",
            schema=(
                EventFieldSpecification("timestamp", "timestamp", description="Zero-based simulator timestep."),
                EventFieldSpecification("event_type", "categorical", description="Factory simulator event name."),
                EventFieldSpecification("metadata", "json", description="Event-specific simulator metadata."),
            ),
        ),
        metadata={"source": "synthetic_factory_simulator", "default_observations": 10000, "default_seed": 42},
        domain_config={"simulator": "FactorySimulator", "actionable_variables": ["machine_load_setpoint", "coolant_setpoint"]},
    )


FACTORY_DATASET_SPECIFICATION = factory_dataset_specification()
