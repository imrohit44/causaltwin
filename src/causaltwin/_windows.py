"""Shared row-window validation helpers."""

from __future__ import annotations


def normalize_row_window(
    row_count: int,
    start_row: int | None = None,
    end_row: int | None = None,
) -> tuple[int, int]:
    """Normalize and validate a half-open row window against ``row_count``."""
    if isinstance(row_count, bool) or not isinstance(row_count, int):
        raise ValueError("row_count must be a non-negative integer.")
    if row_count < 0:
        raise ValueError("row_count must be a non-negative integer.")

    for name, value in (("start_row", start_row), ("end_row", end_row)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, int)):
            raise ValueError(f"{name} must be an integer.")

    start = 0 if start_row is None else start_row
    end = row_count if end_row is None else end_row

    if start < 0:
        raise ValueError("start_row must be non-negative.")
    if end < 0:
        raise ValueError("end_row must be non-negative.")
    if start > row_count:
        raise ValueError("start_row must not exceed row_count.")
    if end > row_count:
        raise ValueError("end_row must not exceed row_count.")
    if start >= end:
        raise ValueError("row window must be non-empty with start_row < end_row.")

    return start, end
