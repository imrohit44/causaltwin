"""Tests for shared half-open row-window validation."""

from __future__ import annotations

import pytest

from causaltwin._windows import normalize_row_window


@pytest.mark.parametrize(
    ("row_count", "start_row", "end_row", "expected"),
    (
        (10, None, None, (0, 10)),
        (10, 3, None, (3, 10)),
        (10, None, 7, (0, 7)),
        (10, 3, 7, (3, 7)),
        (10, 0, 4, (0, 4)),
        (10, 8, 10, (8, 10)),
    ),
)
def test_normalize_row_window_accepts_valid_bounds(
    row_count: int,
    start_row: int | None,
    end_row: int | None,
    expected: tuple[int, int],
) -> None:
    assert normalize_row_window(row_count, start_row, end_row) == expected


@pytest.mark.parametrize(
    ("row_count", "start_row", "end_row", "message"),
    (
        (True, None, None, "row_count"),
        (-1, None, None, "row_count"),
        (1.5, None, None, "row_count"),
        ("5", None, None, "row_count"),
        (5, True, None, "start_row"),
        (5, None, False, "end_row"),
        (5, 1.0, None, "start_row"),
        (5, None, "4", "end_row"),
        (5, -1, None, "start_row"),
        (5, None, -1, "end_row"),
        (5, 3, 3, "non-empty"),
        (5, 4, 2, "non-empty"),
        (5, 6, None, "start_row"),
        (5, None, 6, "end_row"),
        (0, None, None, "non-empty"),
    ),
)
def test_normalize_row_window_rejects_invalid_bounds(
    row_count: object,
    start_row: object | None,
    end_row: object | None,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        normalize_row_window(row_count, start_row, end_row)  # type: ignore[arg-type]
