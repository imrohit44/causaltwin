"""HTTP API for CausalTwin investigations."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator
from starlette.responses import Response

from causaltwin._windows import assess_row_window_boundaries, normalize_row_window
from causaltwin.discovery.config import DiscoveryConfig
from causaltwin.mcp.investigation import investigate_failure
from causaltwin.mcp.session import SessionRegistry

_OBSERVABLE_COLUMNS = {
    "machine_load_setpoint", "machine_load", "coolant_setpoint", "coolant_flow",
    "temperature", "vibration", "pressure", "failure",
}
_EVIDENCE_FILES = {
    "red_herring_diagnostic": "diag_results.json",
    "dose_response_sweep": "dose_response_sweep.json",
    "constrained_fci_experiment": "constrained_experiment.json",
    "diagnostic_report": "diagnostic_report.json",
}
_RESULTS_DIR = Path(__file__).resolve().parents[1] / "results"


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


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/api/evidence")
def get_evidence() -> dict[str, Any]:
    """Return the canonical precomputed JSON evidence files without modifying them."""
    evidence: dict[str, Any] = {}
    metadata: dict[str, Any] = {}
    for category, filename in _EVIDENCE_FILES.items():
        path = _RESULTS_DIR / filename
        if not path.is_file():
            raise HTTPException(
                status_code=503,
                detail=f"Precomputed evidence file is missing: results/{filename}.",
            )
        try:
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant {value}.")))
            json.dumps(payload, allow_nan=False)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(
                status_code=503,
                detail=f"Precomputed evidence file is invalid: results/{filename}: {exc}",
            ) from exc
        evidence[category] = payload
        metadata[category] = {
            "file": f"results/{filename}",
            "evidence_type": "precomputed synthetic simulator evidence",
            "seed": _evidence_seed(payload),
        }
    response = {"evidence": evidence, "metadata": metadata}
    try:
        json.dumps(response, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=503, detail=f"Precomputed evidence cannot be serialized safely: {exc}") from exc
    return response


def _evidence_seed(payload: Any) -> int | None:
    """Extract source-declared seed metadata without assuming a file-specific schema."""
    if not isinstance(payload, dict):
        return None
    candidates = (
        payload.get("simulator_config"),
        payload.get("configuration", {}).get("simulator_config") if isinstance(payload.get("configuration"), dict) else None,
        payload.get("sweep_configuration", {}).get("simulator_config") if isinstance(payload.get("sweep_configuration"), dict) else None,
        payload.get("configuration"),
    )
    for item in candidates:
        if isinstance(item, dict):
            for key in ("random_seed", "seed"):
                value = item.get(key)
                if isinstance(value, int) and not isinstance(value, bool):
                    return value
    return None


@app.get("/api/demo/dataset")
def load_demo_dataset(request: Request, sample_count: int = Query(default=10000, ge=100, le=100000), seed: int | None = Query(default=None, ge=0)) -> dict[str, Any]:
    """Create a reproducible local factory dataset and register its simulator context."""
    from causaltwin.mcp.server import CausalTwinServer
    from causaltwin.engine.simulator import FactorySimulator
    from causaltwin.scm.builder import compute_dataset_fingerprint

    config = CausalTwinServer._load_simulator_config()
    actual_seed = config.random_seed if seed is None else seed
    try:
        if sample_count != config.n_observations:
            raw = config.to_dict()
            raw["n_observations"] = sample_count
            raw["regime_shift_timestep"] = min(config.regime_shift_timestep, sample_count // 2)
            from causaltwin.engine.simulator import SimulatorConfig
            config = SimulatorConfig.from_dict(raw)
        data = FactorySimulator(config, seed=actual_seed).run(n_samples=sample_count)
        data = data.loc[:, [c for c in data.columns if c in _OBSERVABLE_COLUMNS]]
        registry: SessionRegistry = request.app.state.session_registry
        dataset_id = registry.register_dataset(data)
        registry.register_simulator_scenario(dataset_id, configuration=config.to_dict(), seed=actual_seed, n_observations=len(data))
    except (TypeError, ValueError, RuntimeError) as exc:
        raise HTTPException(status_code=500, detail=f"Unable to generate demo telemetry: {exc}") from exc
    return {
        "dataset_id": dataset_id, "synthetic": True, "evidence_source": "synthetic simulator measurement",
        "row_count": len(data), "columns": list(data.columns),
        "dtypes": {str(c): str(t) for c, t in data.dtypes.items()},
        "preview": data.head(12).to_dict(orient="records"),
        "dataset_fingerprint": compute_dataset_fingerprint(data), "seed": actual_seed,
        "regime_metadata": {"known_change_timestep": config.regime_shift_timestep, "source": "simulator ground-truth metadata; not observational detection"},
    }


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: StrictStr
    control_variable: Literal["machine_load_setpoint", "coolant_setpoint"]
    intervention_value: StrictFloat
    seed: StrictInt | None = Field(default=None, ge=0)

    @model_validator(mode="after")
    def finite_intervention(self) -> SimulationRequest:
        if not math.isfinite(self.intervention_value):
            raise ValueError("intervention_value must be finite.")
        return self


@app.post("/api/interventions/simulate")
def simulate_intervention(payload: SimulationRequest, request: Request) -> dict[str, Any]:
    from causaltwin.engine.intervention_simulation import simulate_intervention_comparison
    from causaltwin.engine.simulator import SimulatorConfig
    registry: SessionRegistry = request.app.state.session_registry
    try:
        scenario = registry.get_simulator_scenario(payload.dataset_id)
        config = SimulatorConfig.from_dict(scenario["configuration"])
        result = simulate_intervention_comparison(
            config, scenario_id=str(scenario["scenario_id"]), control_variable=payload.control_variable,
            intervention_value=payload.intervention_value,
            seed=scenario["seed"] if payload.seed is None else payload.seed,
            n_observations=scenario["n_observations"],
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return result.to_dict()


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
