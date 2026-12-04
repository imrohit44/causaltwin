"""Bounded CSV loading against an explicit DatasetSpecification.

This module validates and registers no data itself; it provides parsing and
validation helpers to the local HTTP API. Event streams remain separate.
"""

from __future__ import annotations

import csv
import io
import json
import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from causaltwin.specification import (
    DatasetSpecification,
    EventFieldSpecification,
    EventSpecification,
    TimeSpecification,
    VariableSpecification,
    VariableValidation,
)

MAX_GENERIC_COLUMNS = 256
MIN_GENERIC_ROWS = 30
MAX_GENERIC_ROWS = 100_000
MAX_GENERIC_ERRORS = 100


class GenericIngestionError(ValueError):
    """User-safe structured failure while parsing or validating a generic upload."""

    def __init__(
        self,
        code: str,
        message: str,
        *,
        issues: list[dict[str, Any]] | None = None,
        status_code: int = 422,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.issues = issues or []
        self.status_code = status_code

    def to_detail(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "issues": self.issues}


@dataclass(frozen=True)
class GenericCSVResult:
    data: pd.DataFrame
    warnings: tuple[dict[str, Any], ...]
    timestamp: dict[str, Any]
    unmapped_columns: tuple[str, ...]
    event_ingestion: dict[str, Any]


def _object_without_duplicate_keys(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"Duplicate JSON key {key!r}.")
        result[key] = value
    return result


def _strict_json_loads(payload: str) -> Any:
    return json.loads(
        payload,
        object_pairs_hook=_object_without_duplicate_keys,
        parse_constant=lambda value: (_ for _ in ()).throw(
            ValueError(f"Invalid JSON constant {value}.")
        ),
    )


def dataset_specification_from_json(payload: str) -> DatasetSpecification:
    """Parse the public JSON representation into the existing validated models."""
    if not isinstance(payload, str) or not payload.strip():
        raise ValueError("A non-empty dataset specification JSON object is required.")
    try:
        raw = _strict_json_loads(payload)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ValueError(f"Dataset specification is not valid strict JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise ValueError("Dataset specification must be a JSON object.")

    def fields(value: dict[str, Any], allowed: set[str], label: str) -> None:
        extra = sorted(set(value) - allowed)
        if extra:
            raise ValueError(f"Unknown {label} field(s): {extra}.")

    fields(
        raw,
        {"identifier", "version", "domain_identifier", "variables", "time", "events", "metadata", "domain_config"},
        "dataset specification",
    )
    variable_rows = raw.get("variables")
    if not isinstance(variable_rows, list):
        raise ValueError("Dataset specification variables must be a JSON array.")
    variables: list[VariableSpecification] = []
    variable_fields = {
        "identifier", "display_name", "roles", "data_type", "unit", "description", "validation",
        "required", "discovery_eligible", "estimation_eligible", "intervention_eligible",
    }
    for index, item in enumerate(variable_rows):
        if not isinstance(item, dict):
            raise ValueError(f"variables[{index}] must be a JSON object.")
        fields(item, variable_fields, f"variables[{index}]")
        validation_raw = item.get("validation")
        if validation_raw is not None:
            if not isinstance(validation_raw, dict):
                raise ValueError(f"variables[{index}].validation must be an object or null.")
            fields(validation_raw, {"minimum", "maximum", "allowed_values", "nullable"}, f"variables[{index}].validation")
            if "allowed_values" in validation_raw and validation_raw["allowed_values"] is not None:
                if not isinstance(validation_raw["allowed_values"], list):
                    raise ValueError(f"variables[{index}].validation.allowed_values must be an array.")
                validation_raw = {**validation_raw, "allowed_values": tuple(validation_raw["allowed_values"])}
            validation = VariableValidation(**validation_raw)
        else:
            validation = None
        if not isinstance(item.get("roles"), list):
            raise ValueError(f"variables[{index}].roles must be a JSON array.")
        variables.append(VariableSpecification(**{**item, "roles": tuple(item["roles"]), "validation": validation}))

    time_raw = raw.get("time")
    if time_raw is not None:
        if not isinstance(time_raw, dict):
            raise ValueError("time must be an object or null.")
        fields(time_raw, {"timestamp_column", "use_index", "timezone", "expected_cadence", "cadence_unit", "ordering_policy", "duplicate_timestamp_policy", "gap_handling_policy"}, "time")
        time_spec = TimeSpecification(**time_raw)
    else:
        time_spec = None

    events_raw = raw.get("events")
    if events_raw is not None:
        if not isinstance(events_raw, dict):
            raise ValueError("events must be an object or null.")
        fields(events_raw, {"event_timestamp_field", "event_type_field", "affected_variable_field", "entity_field", "event_id_field", "attributes_field", "timezone", "ordering_policy", "schema"}, "events")
        event_fields_raw = events_raw.get("schema")
        if not isinstance(event_fields_raw, list):
            raise ValueError("events.schema must be a JSON array.")
        event_fields: list[EventFieldSpecification] = []
        for index, item in enumerate(event_fields_raw):
            if not isinstance(item, dict):
                raise ValueError(f"events.schema[{index}] must be a JSON object.")
            fields(item, {"identifier", "data_type", "required", "description"}, f"events.schema[{index}]")
            event_fields.append(EventFieldSpecification(**item))
        events_spec = EventSpecification(**{**events_raw, "schema": tuple(event_fields)})
    else:
        events_spec = None

    return DatasetSpecification(
        identifier=raw.get("identifier"),
        version=raw.get("version"),
        domain_identifier=raw.get("domain_identifier"),
        variables=tuple(variables),
        time=time_spec,
        events=events_spec,
        metadata=raw.get("metadata", {}),
        domain_config=raw.get("domain_config", {}),
    )


def _csv_records(content: bytes) -> tuple[list[str], list[list[str]]]:
    if not content:
        raise GenericIngestionError("empty_file", "The selected file is empty.")
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise GenericIngestionError("invalid_encoding", "Save the CSV as UTF-8 and upload it again.") from exc
    try:
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        headers = next(reader, None)
        if headers is None or not headers or not any(value.strip() for value in headers):
            raise GenericIngestionError("missing_header", "The CSV needs a header row with column names.")
        if any(not value.strip() for value in headers):
            raise GenericIngestionError("empty_header", "Every CSV column needs a non-empty header.")
        if len(headers) > MAX_GENERIC_COLUMNS:
            raise GenericIngestionError("too_many_columns", f"CSV files may contain at most {MAX_GENERIC_COLUMNS} columns.", status_code=413)
        if len(set(headers)) != len(headers):
            raise GenericIngestionError("duplicate_headers", "CSV header names must be unique.")
        rows: list[list[str]] = []
        for line_number, row in enumerate(reader, start=2):
            if not row or all(not value.strip() for value in row):
                continue
            if len(rows) >= MAX_GENERIC_ROWS:
                raise GenericIngestionError("too_many_rows", f"CSV files may contain at most {MAX_GENERIC_ROWS} data rows.", status_code=413)
            if len(row) != len(headers):
                raise GenericIngestionError(
                    "malformed_rows",
                    "A CSV row has a different number of values than the header.",
                    issues=[{"line": line_number, "code": "column_count_mismatch"}],
                )
            rows.append(row)
    except GenericIngestionError:
        raise
    except csv.Error as exc:
        raise GenericIngestionError("malformed_csv", "The CSV structure is malformed. Check quoting and delimiters.") from exc
    if not rows:
        raise GenericIngestionError("no_observations", "The CSV has a header but no data rows.")
    if len(rows) < MIN_GENERIC_ROWS:
        raise GenericIngestionError("insufficient_rows", f"At least {MIN_GENERIC_ROWS} usable observations are required; this file has {len(rows)}.")
    return headers, rows


def _is_missing(raw: str) -> bool:
    return raw.strip() == ""


def _value_error(
    issues: list[dict[str, Any]], *, row: int, column: str, code: str, message: str
) -> None:
    if len(issues) < MAX_GENERIC_ERRORS:
        issues.append({"row": row, "column": column, "code": code, "message": message})
    elif len(issues) == MAX_GENERIC_ERRORS:
        issues.append({"code": "additional_issues_omitted", "message": "Additional validation issues were omitted from this response; correct the reported cells and retry."})


def _validate_variable_values(
    headers: list[str],
    rows: list[list[str]],
    spec: VariableSpecification,
    issues: list[dict[str, Any]],
) -> pd.Series:
    issue_count_before = len(issues)
    column_index = headers.index(spec.identifier)
    validation = spec.validation or VariableValidation()
    result: list[Any] = []
    for row_number, row in enumerate(rows, start=2):
        raw = row[column_index]
        if _is_missing(raw):
            if not validation.nullable:
                _value_error(issues, row=row_number, column=spec.identifier, code="missing_value", message="A value is required; missing values are not imputed.")
            if validation.nullable and spec.data_type in {"binary", "integer_count", "categorical"}:
                result.append(pd.NA)
            elif spec.data_type in {"continuous", "binary", "integer_count"}:
                result.append(np.nan)
            else:
                result.append("")
            continue

        if spec.data_type == "categorical":
            value: Any = raw
            if validation.allowed_values is not None and raw not in {str(item) for item in validation.allowed_values}:
                _value_error(issues, row=row_number, column=spec.identifier, code="not_allowed", message=f"Value is outside the declared categories {list(validation.allowed_values)}.")
        else:
            try:
                parsed_number = float(raw)
            except (TypeError, ValueError):
                parsed_number = None
            value = parsed_number if parsed_number is not None and math.isfinite(parsed_number) else None
            if value is None:
                code = "non_finite_value" if parsed_number is not None else "invalid_numeric_value"
                _value_error(issues, row=row_number, column=spec.identifier, code=code, message="A finite numeric value is required.")
                result.append(np.nan)
                continue
            if spec.data_type == "binary" and value not in {0.0, 1.0}:
                _value_error(issues, row=row_number, column=spec.identifier, code="invalid_binary_value", message="Binary variables must contain only 0 or 1.")
            if spec.data_type == "integer_count" and not value.is_integer():
                _value_error(issues, row=row_number, column=spec.identifier, code="invalid_integer_count", message="Integer/count variables must contain whole numbers.")
            if validation.minimum is not None and value < validation.minimum:
                _value_error(issues, row=row_number, column=spec.identifier, code="below_minimum", message=f"Value is below the declared minimum {validation.minimum}.")
            if validation.maximum is not None and value > validation.maximum:
                _value_error(issues, row=row_number, column=spec.identifier, code="above_maximum", message=f"Value exceeds the declared maximum {validation.maximum}.")
            if validation.allowed_values is not None:
                try:
                    numeric_allowed = {float(item) for item in validation.allowed_values}
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"Variable {spec.identifier!r} has non-numeric allowed_values for data_type {spec.data_type!r}.") from exc
                if value not in numeric_allowed:
                    _value_error(issues, row=row_number, column=spec.identifier, code="not_allowed", message=f"Value is outside the declared values {list(validation.allowed_values)}.")
            if spec.data_type in {"binary", "integer_count"} and value.is_integer():
                value = int(value)
        result.append(value)

    if len(issues) > issue_count_before:
        # Keep invalid values representable until the caller returns the
        # structured validation errors instead of failing during dtype casting.
        return pd.Series(result, dtype="object", name=spec.identifier)
    if spec.data_type == "categorical":
        return pd.Series(result, dtype="string", name=spec.identifier)
    if spec.data_type == "continuous":
        return pd.Series(result, dtype="float64", name=spec.identifier)
    if validation.nullable:
        return pd.Series(pd.array(result, dtype="Int64"), name=spec.identifier)
    return pd.Series(result, dtype="int64", name=spec.identifier)


def _parse_timestamps(data: pd.DataFrame, spec: TimeSpecification, issues: list[dict[str, Any]], warnings: list[dict[str, Any]]) -> tuple[pd.DataFrame, dict[str, Any]]:
    if spec.timestamp_column is None and not spec.use_index:
        return data, {"available": False, "source": None, "ordered": None, "timezone": None}
    if spec.timestamp_column is None:
        return data, {
            "available": True,
            "source": "csv_row_order_index",
            "column": None,
            "ordered": True,
            "timezone": None,
            "absolute_timestamp_available": False,
        }

    original = data[spec.timestamp_column]
    parsed = pd.to_datetime(original, errors="coerce")
    invalid = parsed.isna()
    for position in np.flatnonzero(invalid.to_numpy())[:MAX_GENERIC_ERRORS]:
        _value_error(issues, row=int(position) + 2, column=spec.timestamp_column, code="invalid_timestamp", message="Timestamp must be a valid ISO-like date/time value.")
    if spec.timezone:
        try:
            if pd.api.types.is_datetime64_any_dtype(parsed.dtype) and getattr(parsed.dtype, "tz", None) is not None:
                parsed = parsed.dt.tz_convert(spec.timezone)
            elif pd.api.types.is_datetime64_any_dtype(parsed.dtype):
                parsed = parsed.dt.tz_localize(spec.timezone, ambiguous="NaT", nonexistent="NaT")
            else:
                raise ValueError("Mixed timestamp formats or timezones are not supported.")
        except (TypeError, ValueError) as exc:
            _value_error(issues, row=0, column=spec.timestamp_column, code="invalid_timezone", message=f"Timestamps could not be interpreted in timezone {spec.timezone!r}: {exc}")
    if parsed.isna().any():
        data[spec.timestamp_column] = parsed
        return data, {"available": True, "source": "column", "column": spec.timestamp_column, "ordered": False, "timezone": spec.timezone}

    ordered = bool(parsed.is_monotonic_increasing)
    if not ordered and spec.ordering_policy == "require_monotonic":
        _value_error(issues, row=0, column=spec.timestamp_column, code="non_monotonic_timestamps", message="Timestamps must be monotonically increasing under the declared ordering policy.")
    elif not ordered and spec.ordering_policy == "sort":
        data = data.assign(**{spec.timestamp_column: parsed}).sort_values(spec.timestamp_column, kind="stable").reset_index(drop=True)
        parsed = data[spec.timestamp_column]
        ordered = True
        warnings.append({"code": "timestamps_sorted", "message": "Rows were reordered by the declared timestamp column using a stable sort."})

    duplicate_count = int(parsed.duplicated(keep=False).sum())
    if duplicate_count and spec.duplicate_timestamp_policy == "reject":
        _value_error(issues, row=0, column=spec.timestamp_column, code="duplicate_timestamps", message=f"The timestamp column contains {duplicate_count} rows with duplicate timestamps.")
    elif duplicate_count and spec.duplicate_timestamp_policy == "allow":
        warnings.append({"code": "duplicate_timestamps_allowed", "count": duplicate_count, "message": "Duplicate timestamps were retained as declared."})
    elif duplicate_count and spec.duplicate_timestamp_policy == "aggregate":
        _value_error(issues, row=0, column=spec.timestamp_column, code="unsupported_aggregation", message="Timestamp aggregation is declared but no aggregation rules are defined; choose reject or allow.")

    if spec.expected_cadence is not None and len(parsed) > 1:
        factors = {"s": 1.0, "second": 1.0, "seconds": 1.0, "ms": 0.001, "millisecond": 0.001, "milliseconds": 0.001, "min": 60.0, "minute": 60.0, "minutes": 60.0, "h": 3600.0, "hour": 3600.0, "hours": 3600.0, "d": 86400.0, "day": 86400.0, "days": 86400.0}
        factor = factors.get((spec.cadence_unit or "").lower())
        if factor is None:
            warnings.append({"code": "cadence_not_checked", "message": f"Cadence unit {spec.cadence_unit!r} is not a calendar-time unit supported by this CSV validator."})
        else:
            differences = parsed.diff().dt.total_seconds().dropna().to_numpy()
            expected = float(spec.expected_cadence) * factor
            gaps = differences > expected * (1.0 + 1e-6)
            if gaps.any():
                gap_count = int(np.sum(gaps))
                if spec.gap_handling_policy == "reject":
                    _value_error(issues, row=0, column=spec.timestamp_column, code="timestamp_gaps", message=f"{gap_count} timestamp gaps exceed the declared cadence.")
                elif spec.gap_handling_policy == "warn":
                    warnings.append({"code": "timestamp_gaps", "count": gap_count, "message": "Timestamp gaps exceed the declared cadence; observations were not resampled."})
                elif spec.gap_handling_policy == "resample":
                    _value_error(issues, row=0, column=spec.timestamp_column, code="unsupported_resampling", message="Resampling is declared but no domain-specific aggregation or interpolation rules are provided.")

    data[spec.timestamp_column] = parsed
    return data, {
        "available": True,
        "source": "column",
        "column": spec.timestamp_column,
        "ordered": ordered,
        "timezone": spec.timezone,
        "absolute_timestamp_available": True,
    }


def validate_generic_csv(content: bytes, specification: DatasetSpecification) -> GenericCSVResult:
    """Parse and validate a measurement CSV without mapping or dropping columns."""
    headers, rows = _csv_records(content)
    variable_map = specification.variable_map
    issues: list[dict[str, Any]] = []
    warnings: list[dict[str, Any]] = []
    required = [item.identifier for item in specification.variables if item.required]
    if specification.time and specification.time.timestamp_column:
        required.append(specification.time.timestamp_column)
    missing = [name for name in required if name not in headers]
    if missing:
        raise GenericIngestionError(
            "missing_required_columns",
            "The CSV is missing columns required by its dataset specification.",
            issues=[{"column": name, "code": "missing_required_column", "message": "Add this declared column or mark its variable optional."} for name in missing],
        )
    event_status: dict[str, Any]
    unmapped = tuple(column for column in headers if column not in variable_map and column != (specification.time.timestamp_column if specification.time else None))
    if specification.events:
        event_fields = {item.identifier for item in specification.events.schema}
        overlapping = sorted(event_fields & set(headers))
        if overlapping:
            raise GenericIngestionError(
                "event_records_not_supported",
                "This endpoint accepts measurement rows only. Event records must remain separate from the measurement CSV.",
                issues=[{"columns": overlapping, "code": "separate_event_stream_required"}],
            )
        event_status = {
            "status": "AVAILABLE" if specification.events.timezone else "UNSUPPORTED",
            "reason": (
                "A separate event-stream endpoint accepts records against this declared schema; measurement rows remain separate."
                if specification.events.timezone else
                "Event ingestion requires an explicit timezone in the event schema."
            ),
        }
    else:
        event_status = {"status": "NOT_REQUESTED", "reason": None}

    frame = pd.DataFrame(rows, columns=headers)
    for variable in specification.variables:
        if variable.identifier not in frame.columns:
            continue
        frame[variable.identifier] = _validate_variable_values(headers, rows, variable, issues)
    timestamp = {"available": False, "source": None, "ordered": None, "timezone": None}
    if specification.time:
        frame, timestamp = _parse_timestamps(frame, specification.time, issues, warnings)
    if unmapped:
        warnings.append({"code": "unmapped_columns_preserved", "columns": list(unmapped), "message": "Columns not declared as measurements or timestamps were preserved as unmapped string metadata."})
    if issues:
        raise GenericIngestionError(
            "dataset_validation_failed",
            "The CSV does not satisfy its dataset specification. Correct the listed cells or specification and retry.",
            issues=issues,
        )
    if specification.time and specification.time.use_index:
        frame.index = pd.RangeIndex(len(frame), name="row_order_index")
    return GenericCSVResult(
        data=frame,
        warnings=tuple(warnings),
        timestamp=timestamp,
        unmapped_columns=unmapped,
        event_ingestion=event_status,
    )


def json_safe_preview(data: pd.DataFrame, limit: int = 8) -> list[dict[str, Any]]:
    """Convert a small frame preview to strict JSON-compatible values."""
    preview: list[dict[str, Any]] = []
    for _, row in data.head(limit).iterrows():
        record: dict[str, Any] = {}
        for column, value in row.items():
            if value is pd.NA or pd.isna(value):
                record[str(column)] = None
            elif isinstance(value, (pd.Timestamp, np.datetime64)):
                record[str(column)] = pd.Timestamp(value).isoformat()
            elif isinstance(value, np.generic):
                record[str(column)] = value.item()
            else:
                record[str(column)] = value
        preview.append(record)
    return preview
