"""Separate event-stream ingestion and explicit timestamp alignment helpers."""

from __future__ import annotations

import csv
import hashlib
import io
import json
import math
from dataclasses import dataclass
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import pandas as pd

from causaltwin.generic_ingestion import GenericIngestionError, MAX_GENERIC_ERRORS
from causaltwin.specification import EventSpecification

MAX_EVENT_RECORDS = 100_000


@dataclass(frozen=True)
class EventStream:
    records: tuple[dict[str, Any], ...]
    fingerprint: str
    columns: tuple[str, ...]
    timezone: str
    ordering: str


def _timestamp(value: str, zone: str, row: int, field: str) -> pd.Timestamp:
    try:
        parsed = pd.Timestamp(value)
        if pd.isna(parsed):
            raise ValueError("empty timestamp")
        if parsed.tzinfo is None:
            parsed = parsed.tz_localize(ZoneInfo(zone), ambiguous="raise", nonexistent="raise")
        else:
            parsed = parsed.tz_convert(ZoneInfo(zone))
        return parsed.tz_convert("UTC")
    except (ValueError, TypeError, OverflowError, ZoneInfoNotFoundError) as exc:
        raise GenericIngestionError(
            "event_validation_failed", "Event CSV contains invalid records.",
            issues=[{"row": row, "column": field, "code": "invalid_timestamp", "message": f"Timestamp must be valid and interpretable in timezone {zone!r}."}],
        ) from exc


def ingest_event_csv(content: bytes, specification: EventSpecification) -> EventStream:
    """Validate and retain event rows separately, with original values and row provenance."""
    if not content:
        raise GenericIngestionError("empty_event_file", "The event CSV is empty.")
    if not specification.timezone:
        raise GenericIngestionError("event_timezone_required", "Declare an event timezone in the dataset event schema before uploading events.")
    try:
        ZoneInfo(specification.timezone)
    except ZoneInfoNotFoundError as exc:
        raise GenericIngestionError("invalid_event_timezone", f"Unknown event timezone {specification.timezone!r}.") from exc
    try:
        text = content.decode("utf-8-sig")
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        headers = next(reader, None)
        if not headers or any(not header.strip() for header in headers) or len(headers) != len(set(headers)):
            raise GenericIngestionError("invalid_event_header", "Event CSV requires unique, non-empty column headers.")
        schema = {item.identifier: item for item in specification.schema}
        required_header_fields = [item.identifier for item in specification.schema if item.required]
        missing = [name for name in required_header_fields if name not in headers]
        if missing:
            raise GenericIngestionError("missing_event_fields", "Event CSV is missing required schema columns.", issues=[{"column": name, "code": "missing_column", "message": "Add this required event field to the CSV."} for name in missing])
        unknown = [name for name in headers if name not in schema]
        # Retain extra fields as raw event attributes; they are never measurement variables.
        records: list[dict[str, Any]] = []
        issues: list[dict[str, Any]] = []
        previous: pd.Timestamp | None = None
        for line, row in enumerate(reader, start=2):
            if line - 1 > MAX_EVENT_RECORDS:
                raise GenericIngestionError("too_many_event_records", f"Event CSV is limited to {MAX_EVENT_RECORDS:,} records.", status_code=413)
            if len(row) != len(headers):
                issues.append({"row": line, "code": "malformed_record", "message": f"Expected {len(headers)} fields but found {len(row)}."})
                if len(issues) >= MAX_GENERIC_ERRORS:
                    break
                continue
            original = dict(zip(headers, row))
            event_name = original.get(specification.event_type_field, "").strip()
            if not event_name:
                issues.append({"row": line, "column": specification.event_type_field, "code": "missing_event_type", "message": "Provide a non-empty event name/type."})
                if len(issues) >= MAX_GENERIC_ERRORS:
                    break
                continue
            timestamp = _timestamp(original.get(specification.event_timestamp_field, ""), specification.timezone, line, specification.event_timestamp_field)
            if specification.ordering_policy == "require_monotonic" and previous is not None and timestamp < previous:
                issues.append({"row": line, "column": specification.event_timestamp_field, "code": "non_monotonic_timestamp", "message": "Event timestamps must be nondecreasing under the declared ordering policy."})
                continue
            parsed: dict[str, Any] = {}
            row_invalid = False
            for name, field_spec in schema.items():
                value = original.get(name, "")
                if value == "":
                    if field_spec.required:
                        issues.append({"row": line, "column": name, "code": "missing_value", "message": "This required event field is empty."})
                        row_invalid = True
                        if len(issues) >= MAX_GENERIC_ERRORS:
                            break
                    else:
                        parsed[name] = None
                    continue
                try:
                    if field_spec.data_type == "timestamp":
                        parsed[name] = timestamp.isoformat() if name == specification.event_timestamp_field else _timestamp(value, specification.timezone, line, name).isoformat()
                    elif field_spec.data_type in {"categorical", "string"}:
                        parsed[name] = value
                    elif field_spec.data_type in {"continuous", "integer_count", "binary"}:
                        number = float(value)
                        if not math.isfinite(number) or (field_spec.data_type == "integer_count" and not number.is_integer()) or (field_spec.data_type == "binary" and number not in (0, 1)):
                            raise ValueError
                        parsed[name] = int(number) if field_spec.data_type in {"integer_count", "binary"} else number
                    elif field_spec.data_type == "json":
                        parsed_value = json.loads(value, parse_constant=lambda token: (_ for _ in ()).throw(ValueError(token)))
                        if not isinstance(parsed_value, (dict, list)):
                            raise ValueError
                        parsed[name] = parsed_value
                except (ValueError, json.JSONDecodeError):
                    issues.append({"row": line, "column": name, "code": "invalid_value", "message": f"Value does not satisfy declared event type {field_spec.data_type}."})
                    row_invalid = True
                    if len(issues) >= MAX_GENERIC_ERRORS:
                        break
            if row_invalid:
                if len(issues) >= MAX_GENERIC_ERRORS:
                    break
                continue
            record = {"source_row": line, "event_timestamp": timestamp.isoformat(), "event_type": event_name, "record": original, "parsed_fields": parsed, "unmapped_fields": {name: original[name] for name in unknown}}
            records.append(record)
            previous = timestamp
            if len(issues) >= MAX_GENERIC_ERRORS:
                break
    except UnicodeDecodeError as exc:
        raise GenericIngestionError("invalid_encoding", "Save the event CSV as UTF-8 and upload it again.") from exc
    except csv.Error as exc:
        raise GenericIngestionError("malformed_event_csv", "The event CSV contains malformed quoting or rows.") from exc
    if issues:
        raise GenericIngestionError("event_validation_failed", "Event CSV contains invalid records. Correct the listed rows and retry.", issues=issues)
    if not records:
        raise GenericIngestionError("empty_event_stream", "The event CSV contains no valid event records.")
    if specification.ordering_policy == "sort":
        records.sort(key=lambda record: (record["event_timestamp"], record["source_row"]))
    canonical = json.dumps(records, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return EventStream(tuple(records), hashlib.sha256(canonical).hexdigest(), tuple(headers), specification.timezone, specification.ordering_policy)


def align_event_stream(
    events: EventStream,
    measurement_timestamps: pd.Series,
    *,
    window_seconds: float,
    start_row: int = 0,
) -> dict[str, Any]:
    """Assign events into explicit fixed-width half-open windows anchored at first measurement time."""
    if not math.isfinite(window_seconds) or window_seconds <= 0:
        raise ValueError("window_seconds must be finite and positive.")
    if measurement_timestamps.empty:
        raise ValueError("Selected measurement window has no timestamps.")
    times = pd.to_datetime(measurement_timestamps, utc=True, errors="coerce")
    if times.isna().any():
        raise ValueError("Measurement timestamps contain invalid values.")
    start, end = times.min(), times.max()
    width_ns = int(window_seconds * 1_000_000_000)
    bins: dict[int, dict[str, Any]] = {}
    outside: list[dict[str, Any]] = []
    for event in events.records:
        timestamp = pd.Timestamp(event["event_timestamp"])
        if timestamp < start or timestamp > end:
            outside.append({"source_row": event["source_row"], "event_type": event["event_type"], "event_timestamp": event["event_timestamp"]})
            continue
        index = min(int((timestamp - start).value // width_ns), max(0, int((end - start).value // width_ns)))
        item = bins.setdefault(index, {"window_start": (start + pd.Timedelta(index * window_seconds, unit="s")).isoformat(), "window_end": (start + pd.Timedelta((index + 1) * window_seconds, unit="s")).isoformat(), "event_count": 0, "event_counts_by_type": {}, "source_rows": []})
        item["event_count"] += 1
        item["event_counts_by_type"][event["event_type"]] = item["event_counts_by_type"].get(event["event_type"], 0) + 1
        item["source_rows"].append(event["source_row"])
    return {"method": "fixed_duration_half_open_utc_anchored_at_measurement_start", "window_seconds": window_seconds, "measurement_window": {"start_row": start_row, "end_row": start_row + len(times), "start_timestamp": start.isoformat(), "end_timestamp": end.isoformat()}, "windows": [bins[index] for index in sorted(bins)], "outside_measurement_range_count": len(outside), "outside_measurement_range_events": outside, "input_event_count": len(events.records), "aligned_event_count": len(events.records) - len(outside)}
