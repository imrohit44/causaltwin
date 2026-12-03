"""Shared row-window validation helpers."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


_UNAVAILABLE_BOUNDARY_EXPLANATION = (
    "Unavailable: no known boundary positions were supplied; this does not imply "
    "the window is homogeneous."
)


@dataclass(frozen=True)
class RowWindowBoundaryEvidence:
    """Evidence about caller-supplied known boundary positions in a row window."""

    assessment_available: bool = False
    crosses_known_boundary: bool | None = None
    boundary_positions: tuple[int, ...] = ()
    explanation: str = _UNAVAILABLE_BOUNDARY_EXPLANATION

    def to_dict(self) -> dict[str, Any]:
        """Serialize boundary evidence as a JSON-safe dictionary."""
        return {
            "assessment_available": self.assessment_available,
            "crosses_known_boundary": self.crosses_known_boundary,
            "boundary_positions": list(self.boundary_positions),
            "explanation": self.explanation,
        }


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


def assess_row_window_boundaries(
    row_count: int,
    start_row: int | None = None,
    end_row: int | None = None,
    boundary_positions: Sequence[int] | None = None,
) -> RowWindowBoundaryEvidence:
    """Assess whether supplied boundary positions fall strictly inside a row window.

    Boundary positions are transitions between rows and may range from zero
    through ``row_count``. Missing positions mean the assessment is unavailable;
    an empty sequence means it was assessed and no positions were supplied.
    """
    start, end = normalize_row_window(row_count, start_row, end_row)
    if boundary_positions is None:
        return RowWindowBoundaryEvidence()
    if isinstance(boundary_positions, (str, bytes)) or not isinstance(
        boundary_positions, Sequence
    ):
        raise ValueError("boundary_positions must be a sequence of integers or None.")

    positions: list[int] = []
    for position in boundary_positions:
        if isinstance(position, bool) or not isinstance(position, int):
            raise ValueError("Each boundary position must be an integer.")
        if position < 0 or position > row_count:
            raise ValueError(
                f"Boundary positions must be within [0, {row_count}]."
            )
        positions.append(position)

    if len(set(positions)) != len(positions):
        raise ValueError("boundary_positions must not contain duplicates.")

    in_window = tuple(
        sorted(position for position in positions if start < position < end)
    )
    if in_window:
        listed_positions = ", ".join(str(position) for position in in_window)
        explanation = (
            f"Supplied known boundary position(s) {listed_positions} are strictly "
            "inside the selected window; this is boundary evidence only and does "
            "not establish a causal mechanism change."
        )
    else:
        explanation = (
            "No supplied known boundary positions are strictly inside the selected "
            "window; this does not prove regime homogeneity or rule out a causal "
            "mechanism change."
        )

    return RowWindowBoundaryEvidence(
        assessment_available=True,
        crosses_known_boundary=bool(in_window),
        boundary_positions=in_window,
        explanation=explanation,
    )
