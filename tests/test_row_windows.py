"""Tests for shared half-open row-window validation."""

from __future__ import annotations

import json

import pytest

from causaltwin._windows import (
    assess_row_window_boundaries,
    normalize_row_window,
)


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


@pytest.mark.parametrize(
    (
        "row_count",
        "start_row",
        "end_row",
        "boundary_positions",
        "crosses",
        "inside",
    ),
    (
        (10, 0, 10, (5,), True, (5,)),
        (10, 5, 10, (5,), False, ()),
        (10, 0, 10, (10,), False, ()),
        (10, 2, 8, (7, 3, 5), True, (3, 5, 7)),
        (10, 0, 10, (), False, ()),
    ),
)
def test_assess_row_window_boundaries_uses_strict_interior_semantics(
    row_count: int,
    start_row: int,
    end_row: int,
    boundary_positions: tuple[int, ...],
    crosses: bool,
    inside: tuple[int, ...],
) -> None:
    evidence = assess_row_window_boundaries(
        row_count, start_row, end_row, boundary_positions
    )

    assert evidence.assessment_available is True
    assert evidence.crosses_known_boundary is crosses
    assert evidence.boundary_positions == inside
    assert json.loads(json.dumps(evidence.to_dict(), allow_nan=False)) == {
        "assessment_available": True,
        "crosses_known_boundary": crosses,
        "boundary_positions": list(inside),
        "explanation": evidence.explanation,
    }


def test_assess_row_window_boundaries_distinguishes_missing_from_empty_metadata() -> None:
    unavailable = assess_row_window_boundaries(10, 0, 10)
    available_empty = assess_row_window_boundaries(10, 0, 10, ())

    assert unavailable.assessment_available is False
    assert unavailable.crosses_known_boundary is None
    assert "does not imply" in unavailable.explanation
    assert available_empty.assessment_available is True
    assert available_empty.crosses_known_boundary is False
    assert "does not prove regime homogeneity" in available_empty.explanation


@pytest.mark.parametrize(
    ("boundary_positions", "message"),
    (
        ((True,), "must be an integer"),
        ((1.5,), "must be an integer"),
        (("4",), "must be an integer"),
        ((-1,), "within"),
        ((11,), "within"),
        ((3, 3), "duplicates"),
        ("5", "must be a sequence"),
    ),
)
def test_assess_row_window_boundaries_rejects_invalid_positions(
    boundary_positions: object, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        assess_row_window_boundaries(
            10, 0, 10, boundary_positions  # type: ignore[arg-type]
        )


def test_assess_row_window_boundaries_rejects_invalid_windows() -> None:
    with pytest.raises(ValueError, match="start_row must be an integer"):
        assess_row_window_boundaries(10, True, 8)  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="non-empty"):
        assess_row_window_boundaries(10, 4, 4)
