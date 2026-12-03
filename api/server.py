"""HTTP API for CausalTwin investigations."""

from __future__ import annotations

import json
import math
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator
from starlette.responses import Response

from causaltwin._windows import assess_row_window_boundaries, normalize_row_window
from causaltwin.discovery.config import DiscoveryConfig
from causaltwin.mcp.investigation import investigate_failure
from causaltwin.mcp.session import SessionRegistry


class InvestigationRequest(BaseModel):
    """Validated request parameters supported by the investigation orchestration."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: StrictStr
    treatment: StrictStr
    outcome: StrictStr
    start_row: StrictInt | None = Field(default=None, ge=0)
    end_row: StrictInt | None = Field(default=None, ge=0)
    known_boundary_positions: list[StrictInt] | None = None
    regime_reference_start: StrictInt | None = Field(default=None, ge=0)
    regime_reference_end: StrictInt | None = Field(default=None, ge=0)
    regime_current_start: StrictInt | None = Field(default=None, ge=0)
    regime_current_end: StrictInt | None = Field(default=None, ge=0)
    algorithm: Literal["fci", "pc"] | None = None
    ci_test: Literal["kci", "fisherz"] | None = None
    alpha: StrictFloat | None = None
    max_samples: StrictInt | None = Field(default=None, ge=10)
    seed: StrictInt | None = None
    target_value: StrictFloat | None = None
    baseline_value: StrictFloat | None = None
    single_regime_confirmed: StrictBool = False
    temporal_continuity_confirmed: StrictBool = False
    simulator_interventions: dict[StrictStr, StrictFloat] | None = None

    @model_validator(mode="after")
    def validate_parameters(self) -> InvestigationRequest:
        if not self.dataset_id or self.dataset_id.strip() != self.dataset_id:
            raise ValueError("dataset_id must be a non-empty ID without whitespace.")
        if not self.treatment.strip() or not self.outcome.strip():
            raise ValueError("Treatment and outcome must be non-empty variables.")
        if self.treatment == self.outcome:
            raise ValueError("Treatment and outcome must be distinct variables.")

        regime_bounds = (
            self.regime_reference_start,
            self.regime_reference_end,
            self.regime_current_start,
            self.regime_current_end,
        )
        if any(value is not None for value in regime_bounds) and not all(
            value is not None for value in regime_bounds
        ):
            raise ValueError(
                "All four regime window bounds must be supplied together, or all omitted."
            )

        for name, value in (
            ("target_value", self.target_value),
            ("baseline_value", self.baseline_value),
        ):
            if value is not None and not math.isfinite(value):
                raise ValueError(f"{name} must be finite.")
        if self.simulator_interventions is not None and any(
            not math.isfinite(value)
            for value in self.simulator_interventions.values()
        ):
            raise ValueError("Simulator intervention values must be finite.")

        DiscoveryConfig(
            algorithm=self.algorithm or "fci",
            ci_test=self.ci_test or "kci",
            alpha=0.05 if self.alpha is None else self.alpha,
            max_samples=400 if self.max_samples is None else self.max_samples,
            seed=42 if self.seed is None else self.seed,
        )
        return self


app = FastAPI()
app.state.session_registry = SessionRegistry()


@app.post("/api/investigations")
def create_investigation(
    payload: InvestigationRequest, request: Request
) -> Response:
    """Run the existing investigation orchestration for a registered dataset."""
    registry: SessionRegistry = request.app.state.session_registry
    try:
        data = registry.get_dataset(payload.dataset_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    variables = {str(column) for column in data.columns}
    unknown_variables = [
        variable
        for variable in (payload.treatment, payload.outcome)
        if variable not in variables
    ]
    if unknown_variables:
        raise HTTPException(
            status_code=422,
            detail=f"Unknown treatment/outcome variable(s): {unknown_variables}.",
        )

    try:
        normalize_row_window(
            len(data), start_row=payload.start_row, end_row=payload.end_row
        )
        if payload.known_boundary_positions is not None:
            assess_row_window_boundaries(
                len(data),
                start_row=payload.start_row,
                end_row=payload.end_row,
                boundary_positions=payload.known_boundary_positions,
            )
        regime_bounds = (
            payload.regime_reference_start,
            payload.regime_reference_end,
            payload.regime_current_start,
            payload.regime_current_end,
        )
        if all(value is not None for value in regime_bounds):
            reference = normalize_row_window(
                len(data),
                payload.regime_reference_start,
                payload.regime_reference_end,
            )
            current = normalize_row_window(
                len(data),
                payload.regime_current_start,
                payload.regime_current_end,
            )
            if not (reference[1] <= current[0] or current[1] <= reference[0]):
                raise ValueError("Reference and current windows must not overlap.")
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    report: dict[str, Any] = investigate_failure(
        registry,
        **payload.model_dump(),
    )
    try:
        serialized_report = json.dumps(
            report,
            allow_nan=False,
            separators=(",", ":"),
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Investigation report could not be serialized safely: {exc}",
        ) from exc

    return Response(content=serialized_report, media_type="application/json")