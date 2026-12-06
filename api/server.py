"""HTTP API for CausalTwin investigations."""

from __future__ import annotations

import json
import csv
import io
import math
import logging
import os
import sqlite3
from contextlib import asynccontextmanager, closing
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal
from uuid import uuid4

import numpy as np
import pandas as pd
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, model_validator
from fastapi.responses import FileResponse, JSONResponse
from starlette.responses import Response
from starlette.staticfiles import StaticFiles

from causaltwin._windows import assess_row_window_boundaries, normalize_row_window
from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.discovery.config import DiscoveryConfig
from causaltwin.discovery.engine import CausalDiscoveryEngine
from causaltwin.mcp.investigation import investigate_failure
from causaltwin.mcp.session import SessionRegistry
from causaltwin.engineer_graph import EngineerDeclaredDAG, EngineerDeclaredEdge
from causaltwin.engineer_graph_validation import CompatibilityReport, validate_registered_engineer_dag
from causaltwin.engineer_graph_store import (
    DuplicateEngineerGraphError,
    EngineerGraphStore,
    EngineerGraphStoreError,
)
from causaltwin.scm.builder import SCMBuilder
from causaltwin.scm.estimator import CausalEffectEstimator
from causaltwin.scm.identifier import InterventionIdentifier
from causaltwin.simulation import (
    EngineerDeclaredDAGSimulationProvider,
    FittedDAGRecommendationProvider,
    FittedDAGSimulationProvider,
)
from causaltwin._telemetry import OBSERVABLE_COLUMNS
from causaltwin.generic_ingestion import (
    GenericIngestionError,
    dataset_specification_from_json,
    json_safe_preview,
    validate_generic_csv,
)
from causaltwin.event_data import align_event_stream, ingest_event_csv
from causaltwin.specification import (
    FACTORY_DATASET_SPECIFICATION,
    DatasetSpecification,
    assess_dataset_capabilities,
)
from causaltwin.snapshot_store import SQLiteGraphSnapshotStore, SnapshotStoreError
from causaltwin.dataset_store import DatasetStoreError, SQLiteDatasetStore
from causaltwin.investigation import EngineerDeclaredGraphReference, ObservationalGraphReference
from causaltwin.investigation_store import InvestigationStore, InvestigationStoreError
from causaltwin.prediction_run_store import PredictionRunStore, PredictionRunStoreError
from causaltwin.observational_run_store import ObservationalSimulationRunStore
from causaltwin.investigation_service import (
    InvestigationOrchestrator, InvestigationNotFoundError, InvestigationSpecificationError,
    InvestigationLineageError, InvestigationReferenceError, InvestigationStateConflictError,
    InvestigationServiceError,
)

logger = logging.getLogger(__name__)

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
_FRONTEND_DIST = Path(__file__).resolve().parents[1] / "frontend" / "dist"
_MAX_UPLOAD_BYTES = 10 * 1024 * 1024
_MAX_UPLOAD_ROWS = 100_000
_MIN_UPLOAD_ROWS = 30


class UploadMappingRequest(BaseModel):
    """Maps arbitrary CSV headers to CausalTwin observable telemetry fields."""

    model_config = ConfigDict(extra="forbid")

    mapping: dict[StrictStr, StrictStr]
    synthetic_machine_load_setpoint: StrictBool = False


class GenericDiscoveryRequest(BaseModel):
    """Explicit, bounded controls for discovery on a specified dataset."""

    model_config = ConfigDict(extra="forbid")

    method: Literal["fci_kci", "pc_fisherz"] = "fci_kci"
    selected_variables: list[StrictStr] | None = None
    alpha: StrictFloat = 0.05
    max_samples: StrictInt = 400
    seed: StrictInt = 42
    start_row: StrictInt | None = None
    end_row: StrictInt | None = None

    @model_validator(mode="after")
    def validate_window_pair(self) -> "GenericDiscoveryRequest":
        if not math.isfinite(self.alpha) or not 0.0 < self.alpha < 1.0:
            raise ValueError("alpha must be finite and strictly between 0 and 1.")
        if self.max_samples < 10:
            raise ValueError("max_samples must be at least 10.")
        if self.seed < 0:
            raise ValueError("seed must be non-negative.")
        if (self.start_row is None) != (self.end_row is None):
            raise ValueError("start_row and end_row must be provided together.")
        if self.start_row is not None and self.end_row is not None:
            if self.start_row < 0 or self.end_row <= self.start_row:
                raise ValueError("Row windows must be non-empty, non-negative, and half-open.")
        return self


class EventAlignmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    event_stream_id: StrictStr
    window_seconds: StrictFloat | StrictInt
    start_row: StrictInt | None = None
    end_row: StrictInt | None = None

    @model_validator(mode="after")
    def validate_alignment(self) -> "EventAlignmentRequest":
        if not math.isfinite(float(self.window_seconds)) or self.window_seconds <= 0:
            raise ValueError("window_seconds must be finite and positive.")
        if (self.start_row is None) != (self.end_row is None):
            raise ValueError("start_row and end_row must be provided together.")
        if self.start_row is not None and (self.start_row < 0 or self.end_row <= self.start_row):
            raise ValueError("Row windows must be non-empty, non-negative, and half-open.")
        return self


class GraphSnapshotWindow(BaseModel):
    model_config = ConfigDict(extra="forbid")
    start_row: StrictInt
    end_row: StrictInt


class GraphSnapshotRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    windows: list[GraphSnapshotWindow] = Field(min_length=1, max_length=50)
    method: Literal["fci_kci", "pc_fisherz"] = "fci_kci"
    selected_variables: list[StrictStr] | None = None
    alpha: StrictFloat = 0.05
    max_samples: StrictInt = 400
    seed: StrictInt = 42
    series_id: StrictStr | None = None

    @model_validator(mode="after")
    def validate_snapshot_config(self) -> "GraphSnapshotRequest":
        if not math.isfinite(self.alpha) or not 0 < self.alpha < 1:
            raise ValueError("alpha must be finite and strictly between 0 and 1.")
        if self.max_samples < 10 or self.seed < 0:
            raise ValueError("max_samples must be at least 10 and seed must be non-negative.")
        if self.series_id is not None and (not self.series_id.strip() or self.series_id.strip() != self.series_id):
            raise ValueError("series_id must be a non-empty string without surrounding whitespace.")
        return self


class GraphSnapshotCompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    earlier_snapshot_id: StrictStr
    later_snapshot_id: StrictStr

    @model_validator(mode="after")
    def validate_ids(self) -> "GraphSnapshotCompareRequest":
        if not self.earlier_snapshot_id.strip() or not self.later_snapshot_id.strip():
            raise ValueError("Snapshot IDs must be non-empty.")
        if self.earlier_snapshot_id == self.later_snapshot_id:
            raise ValueError("Choose two distinct snapshots.")
        return self


class EngineerGraphEdgeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: StrictStr
    target: StrictStr


class EngineerGraphRegistrationRequest(BaseModel):
    """Engineer-supplied graph declaration; dataset lineage is always server-derived."""

    model_config = ConfigDict(extra="forbid")

    graph_id: StrictStr
    graph_version: StrictStr
    variable_ids: list[StrictStr]
    edges: list[EngineerGraphEdgeRequest]
    author: StrictStr
    source: StrictStr
    declared_at: StrictStr
    assumptions: list[StrictStr]

    @model_validator(mode="after")
    def validate_declaration(self) -> "EngineerGraphRegistrationRequest":
        try:
            timestamp = datetime.fromisoformat(self.declared_at.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("declared_at must be an ISO-8601 timestamp.") from exc
        if timestamp.tzinfo is None or timestamp.utcoffset() is None:
            raise ValueError("declared_at must include a timezone offset.")
        return self


class EngineerGraphConditionalPredictionRequest(BaseModel):
    """Inputs for prediction conditional on a stored engineer-declared graph."""

    model_config = ConfigDict(extra="forbid")

    treatment: StrictStr
    outcome: StrictStr
    baseline_value: StrictFloat | StrictInt
    target_value: StrictFloat | StrictInt
    single_regime_confirmed: StrictBool = False
    temporal_continuity_confirmed: StrictBool = False

    @model_validator(mode="after")
    def validate_prediction_request(self) -> "EngineerGraphConditionalPredictionRequest":
        if not self.treatment.strip() or not self.outcome.strip():
            raise ValueError("treatment and outcome must be non-empty.")
        if self.treatment == self.outcome:
            raise ValueError("treatment and outcome must be distinct variables.")
        return self


class WorkflowInvestigationCreateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    dataset_id: StrictStr
    problem_statement: StrictStr
    assumptions: list[StrictStr] = Field(default_factory=list)
    actor: StrictStr = "user"

    @model_validator(mode="after")
    def validate_values(self) -> "WorkflowInvestigationCreateRequest":
        if not self.dataset_id.strip() or not self.problem_statement.strip() or not self.actor.strip():
            raise ValueError("dataset_id, problem_statement, and actor must be non-empty.")
        if any(not item.strip() for item in self.assumptions):
            raise ValueError("assumptions must contain non-empty strings.")
        return self


class WorkflowActorRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actor: StrictStr = "user"

    @model_validator(mode="after")
    def validate_actor(self) -> "WorkflowActorRequest":
        if not self.actor.strip():
            raise ValueError("actor must be non-empty.")
        return self


class WorkflowObjectiveSuggestionRequest(WorkflowActorRequest):
    objective: StrictStr

    @model_validator(mode="after")
    def validate_objective(self) -> "WorkflowObjectiveSuggestionRequest":
        if not self.objective.strip():
            raise ValueError("objective must be non-empty.")
        return self


class WorkflowObjectiveConfirmationRequest(WorkflowObjectiveSuggestionRequest):
    suggestion_event_id: StrictStr
    confirmed_at: datetime

    @model_validator(mode="after")
    def validate_confirmation(self) -> "WorkflowObjectiveConfirmationRequest":
        if not self.suggestion_event_id.strip():
            raise ValueError("suggestion_event_id must be non-empty.")
        if self.confirmed_at.tzinfo is None or self.confirmed_at.utcoffset() is None:
            raise ValueError("confirmed_at must include a timezone offset.")
        return self


class WorkflowMappingSuggestionRequest(WorkflowActorRequest):
    source_column: StrictStr
    variable_id: StrictStr

    @model_validator(mode="after")
    def validate_mapping(self) -> "WorkflowMappingSuggestionRequest":
        if not self.source_column.strip() or not self.variable_id.strip():
            raise ValueError("source_column and variable_id must be non-empty.")
        return self


class WorkflowMappingConfirmationRequest(WorkflowMappingSuggestionRequest):
    suggestion_event_id: StrictStr
    confirmed_at: datetime

    @model_validator(mode="after")
    def validate_confirmation(self) -> "WorkflowMappingConfirmationRequest":
        if not self.suggestion_event_id.strip():
            raise ValueError("suggestion_event_id must be non-empty.")
        if self.confirmed_at.tzinfo is None or self.confirmed_at.utcoffset() is None:
            raise ValueError("confirmed_at must include a timezone offset.")
        return self


class WorkflowOutcomeSuggestionRequest(WorkflowActorRequest):
    outcome_variable: StrictStr

    @model_validator(mode="after")
    def validate_outcome(self) -> "WorkflowOutcomeSuggestionRequest":
        if not self.outcome_variable.strip():
            raise ValueError("outcome_variable must be non-empty.")
        return self


class WorkflowOutcomeConfirmationRequest(WorkflowOutcomeSuggestionRequest):
    suggestion_event_id: StrictStr
    confirmed_at: datetime

    @model_validator(mode="after")
    def validate_confirmation(self) -> "WorkflowOutcomeConfirmationRequest":
        if not self.suggestion_event_id.strip():
            raise ValueError("suggestion_event_id must be non-empty.")
        if self.confirmed_at.tzinfo is None or self.confirmed_at.utcoffset() is None:
            raise ValueError("confirmed_at must include a timezone offset.")
        return self


class EngineerWorkflowGraphReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["ENGINEER_DECLARED"]
    graph_id: StrictStr


class ObservationalWorkflowGraphReference(BaseModel):
    model_config = ConfigDict(extra="forbid")
    kind: Literal["OBSERVATIONAL_DISCOVERY"]
    report_id: StrictStr | None = None
    snapshot_id: StrictStr | None = None

    @model_validator(mode="after")
    def require_reference(self) -> "ObservationalWorkflowGraphReference":
        if self.report_id is None and self.snapshot_id is None:
            raise ValueError("report_id or snapshot_id is required.")
        return self


class WorkflowGraphAttachmentRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    actor: StrictStr = "user"
    reference: Annotated[
        EngineerWorkflowGraphReference | ObservationalWorkflowGraphReference,
        Field(discriminator="kind"),
    ]


class WorkflowReconcileRequest(WorkflowActorRequest):
    pass


class GenericEffectRequest(BaseModel):
    """Explicit treatment/outcome and confirmation inputs for generic effect analysis."""

    model_config = ConfigDict(extra="forbid")

    investigation_id: StrictStr
    treatment: StrictStr
    outcome: StrictStr
    target_value: StrictFloat | StrictInt | None = None
    baseline_value: StrictFloat | StrictInt | None = None
    start_row: StrictInt | None = None
    end_row: StrictInt | None = None
    single_regime_confirmed: StrictBool = False
    temporal_continuity_confirmed: StrictBool = False

    @model_validator(mode="after")
    def validate_effect_request(self) -> "GenericEffectRequest":
        if not self.investigation_id.strip() or not self.treatment.strip() or not self.outcome.strip():
            raise ValueError("investigation_id, treatment, and outcome must be non-empty.")
        if self.treatment == self.outcome:
            raise ValueError("Treatment and outcome must be distinct variables.")
        if self.target_value is None and self.baseline_value is not None:
            raise ValueError("baseline_value requires target_value.")
        if (self.start_row is None) != (self.end_row is None):
            raise ValueError("start_row and end_row must be provided together.")
        if self.start_row is not None and self.end_row is not None:
            if self.start_row < 0 or self.end_row <= self.start_row:
                raise ValueError("Row windows must be non-empty, non-negative, and half-open.")
        for name in ("target_value", "baseline_value"):
            value = getattr(self, name)
            if value is not None and not math.isfinite(float(value)):
                raise ValueError(f"{name} must be finite.")
        return self


class GenericSimulationRequest(BaseModel):
    """Strict request for a model-based what-if run on a generic dataset."""

    model_config = ConfigDict(extra="forbid")

    investigation_id: StrictStr
    treatment: StrictStr
    outcome: StrictStr
    target_value: StrictFloat | StrictInt
    baseline_value: StrictFloat | StrictInt
    start_row: StrictInt | None = None
    end_row: StrictInt | None = None
    single_regime_confirmed: StrictBool = False
    temporal_continuity_confirmed: StrictBool = False

    @model_validator(mode="after")
    def validate_simulation_request(self) -> "GenericSimulationRequest":
        if not self.investigation_id.strip() or not self.treatment.strip() or not self.outcome.strip():
            raise ValueError("investigation_id, treatment, and outcome must be non-empty.")
        if self.treatment == self.outcome:
            raise ValueError("Treatment and outcome must be distinct variables.")
        if not math.isfinite(float(self.target_value)) or not math.isfinite(float(self.baseline_value)):
            raise ValueError("Treatment values must be finite.")
        if (self.start_row is None) != (self.end_row is None):
            raise ValueError("start_row and end_row must be provided together.")
        if self.start_row is not None and self.end_row is not None:
            if self.start_row < 0 or self.end_row <= self.start_row:
                raise ValueError("Row windows must be non-empty, non-negative, and half-open.")
        return self


class GenericRecommendationRequest(BaseModel):
    """Request limited to an explicit finite list of candidate interventions."""

    model_config = ConfigDict(extra="forbid")

    investigation_id: StrictStr
    treatment: StrictStr
    outcome: StrictStr
    baseline_value: StrictFloat | StrictInt
    candidate_values: list[StrictFloat | StrictInt] = Field(min_length=1, max_length=25)
    goal: Literal["AT_MOST", "AT_LEAST"]
    outcome_threshold: StrictFloat | StrictInt
    start_row: StrictInt | None = None
    end_row: StrictInt | None = None
    single_regime_confirmed: StrictBool = False
    temporal_continuity_confirmed: StrictBool = False

    @model_validator(mode="after")
    def validate_recommendation_request(self) -> "GenericRecommendationRequest":
        if not self.investigation_id.strip() or not self.treatment.strip() or not self.outcome.strip():
            raise ValueError("investigation_id, treatment, and outcome must be non-empty.")
        if self.treatment == self.outcome:
            raise ValueError("Treatment and outcome must be distinct variables.")
        numeric_values = [float(self.baseline_value), float(self.outcome_threshold)]
        numeric_values.extend(float(value) for value in self.candidate_values)
        if any(not math.isfinite(value) for value in numeric_values):
            raise ValueError("Baseline, candidate, and threshold values must be finite.")
        normalized_candidates = [float(value) for value in self.candidate_values]
        if len(set(normalized_candidates)) != len(normalized_candidates):
            raise ValueError("candidate_values must not contain duplicates.")
        if (self.start_row is None) != (self.end_row is None):
            raise ValueError("start_row and end_row must be provided together.")
        if self.start_row is not None and self.end_row is not None:
            if self.start_row < 0 or self.end_row <= self.start_row:
                raise ValueError("Row windows must be non-empty, non-negative, and half-open.")
        return self


def _parse_upload_csv(content: bytes) -> pd.DataFrame:
    """Parse a bounded in-memory CSV and return structured, user-safe validation errors."""
    if not content:
        raise HTTPException(status_code=422, detail={"code": "empty_file", "message": "The selected file is empty."})
    if len(content) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"code": "file_too_large", "message": "CSV files must be 10 MB or smaller."})
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_encoding", "message": "Save the CSV as UTF-8 and upload it again."}) from exc
    if not text.strip():
        raise HTTPException(status_code=422, detail={"code": "empty_file", "message": "The selected file is empty."})
    try:
        reader = csv.reader(io.StringIO(text, newline=""), strict=True)
        headers = next(reader, None)
        if headers is None:
            raise HTTPException(status_code=422, detail={"code": "missing_header", "message": "The CSV needs a header row with column names."})
        if not headers or not any(str(name).strip() for name in headers):
            raise HTTPException(status_code=422, detail={"code": "missing_header", "message": "The CSV needs a header row with column names."})
        normalized = [str(name).strip() for name in headers]
        if any(not name for name in normalized):
            raise HTTPException(status_code=422, detail={"code": "empty_header", "message": "Every CSV column needs a non-empty name."})
        if len(set(normalized)) != len(normalized):
            raise HTTPException(status_code=422, detail={"code": "duplicate_headers", "message": "Column names must be unique before mapping."})
        if len(normalized) > 256:
            raise HTTPException(status_code=422, detail={"code": "too_many_columns", "message": "CSV files may contain at most 256 columns."})
        rows = []
        for row in reader:
            if not row or all(not str(value).strip() for value in row):
                continue
            if len(rows) >= _MAX_UPLOAD_ROWS:
                raise HTTPException(status_code=413, detail={"code": "too_many_rows", "message": "CSV files may contain at most 100,000 data rows."})
            if len(row) != len(normalized):
                raise HTTPException(status_code=422, detail={"code": "malformed_rows", "message": "A CSV row has a different number of values than the header."})
            rows.append(row)
        if not rows:
            raise HTTPException(status_code=422, detail={"code": "no_observations", "message": "The CSV has a header but no data rows."})
    except HTTPException:
        raise
    except csv.Error as exc:
        raise HTTPException(status_code=422, detail={"code": "malformed_csv", "message": "The CSV structure is malformed. Check quoting and delimiters."}) from exc
    if not rows:
        raise HTTPException(status_code=422, detail={"code": "no_observations", "message": "The CSV has a header but no data rows."})
    if len(rows) < _MIN_UPLOAD_ROWS:
        raise HTTPException(status_code=422, detail={"code": "insufficient_rows", "message": f"At least {_MIN_UPLOAD_ROWS} usable observations are required; this file has {len(rows)}."})
    return pd.DataFrame(rows, columns=normalized)


_SYNTHETIC_FACTORY_V2_COLUMNS = {
    "time_step", "machine_load", "ambient_temperature", "coolant_setpoint",
    "coolant_flow", "temperature", "vibration", "pressure", "failure", "regime",
}


def _map_uploaded_telemetry(
    data: pd.DataFrame,
    mapping: dict[str, str],
    *,
    synthetic_machine_load_setpoint: bool = False,
    filename: str | None = None,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate a one-to-one mapping and convert all mapped telemetry to numeric values."""
    sources = list(mapping.keys())
    targets = list(mapping.values())
    if len(sources) != len(set(sources)) or len(targets) != len(set(targets)):
        raise HTTPException(status_code=422, detail={"code": "duplicate_mapping", "message": "Each CSV column and each CausalTwin variable can be mapped only once."})
    if any(source not in data.columns for source in sources):
        raise HTTPException(status_code=422, detail={"code": "unknown_source_column", "message": "A selected mapping refers to a CSV column that is not present."})
    if any(target not in OBSERVABLE_COLUMNS for target in targets):
        raise HTTPException(status_code=422, detail={"code": "unsupported_variable", "message": f"Mappings may target only supported variables: {list(OBSERVABLE_COLUMNS)}."})
    is_factory_v2 = (
        Path(filename or "").name.lower() == "causaltwin_industrial_dataset_v2.csv"
        and set(map(str, data.columns)) == _SYNTHETIC_FACTORY_V2_COLUMNS
    )
    if is_factory_v2:
        mismatched_named_sources = [
            source for source, target in mapping.items()
            if source in OBSERVABLE_COLUMNS and source != target
        ]
        if mismatched_named_sources:
            raise HTTPException(status_code=422, detail={"code": "factory_sample_mapping_mismatch", "message": "For this synthetic sample, columns already named as canonical variables must map to themselves. Use the labelled simulated setpoint option for the missing machine_load_setpoint."})
        if mapping.get("time_step") == "machine_load_setpoint":
            raise HTTPException(status_code=422, detail={"code": "invalid_setpoint_source", "message": "time_step is an ordering variable, not a measured machine_load_setpoint. Select the labelled simulated setpoint option or use the generic dataset workflow."})
    if synthetic_machine_load_setpoint:
        permitted = (
            Path(filename or "").name.lower() == "causaltwin_industrial_dataset_v2.csv"
            and set(map(str, data.columns)) == _SYNTHETIC_FACTORY_V2_COLUMNS
            and "machine_load_setpoint" not in targets
            and mapping.get("machine_load") == "machine_load"
        )
        if not permitted:
            raise HTTPException(status_code=422, detail={"code": "synthetic_setpoint_not_allowed", "message": "A simulated setpoint is available only for the named synthetic CausalTwin v2 sample with its original columns and an exact machine_load mapping."})
    missing = [column for column in OBSERVABLE_COLUMNS if column not in targets and not (synthetic_machine_load_setpoint and column == "machine_load_setpoint")]
    if missing:
        raise HTTPException(status_code=422, detail={"code": "missing_required_variables", "message": f"This analysis needs mappings for: {', '.join(missing)}.", "missing_variables": missing})
    mapped = data.loc[:, sources].copy()
    mapped.columns = targets
    errors = []
    for column in OBSERVABLE_COLUMNS:
        if synthetic_machine_load_setpoint and column == "machine_load_setpoint" and column not in mapped.columns:
            continue
        original = mapped[column]
        converted = pd.to_numeric(original, errors="coerce")
        empty = original.astype(str).str.strip().eq("") | original.isna()
        invalid = converted.isna() & ~empty
        if invalid.any():
            errors.append({"column": column, "code": "non_numeric_values", "count": int(invalid.sum())})
        if converted.isna().any():
            errors.append({"column": column, "code": "missing_values", "count": int(empty.sum())})
        values = converted.to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.isfinite(values).all():
            errors.append({"column": column, "code": "non_finite_values", "count": int((~np.isfinite(values)).sum())})
        mapped[column] = converted
    if errors:
        raise HTTPException(status_code=422, detail={"code": "invalid_values", "message": "Some mapped columns contain missing, non-numeric, or non-finite values. Correct these cells and upload again; values are not filled automatically.", "issues": errors})
    failure = mapped["failure"].to_numpy(dtype=np.float64)
    if not np.isin(failure, [0.0, 1.0]).all():
        raise HTTPException(status_code=422, detail={"code": "invalid_failure_values", "message": "Failure must contain only 0 (no failure) or 1 (failure)."})
    synthetic_columns: list[str] = []
    if synthetic_machine_load_setpoint:
        load = mapped["machine_load"].to_numpy(dtype=np.float64)
        variation = 0.01 * np.sin(2.0 * np.pi * np.arange(len(mapped), dtype=np.float64) / 97.0)
        mapped["machine_load_setpoint"] = np.clip(load + variation, 0.1, 1.0)
        synthetic_columns.append("machine_load_setpoint")
    extra_columns = [str(column) for column in data.columns if column not in sources]
    source_metadata = {
        "source_to_canonical_mapping": dict(mapping),
        "unmapped_source_columns": extra_columns,
        "unmapped_source_data": {
            str(column): [_source_scalar(value) for value in data[column].tolist()]
            for column in extra_columns
        },
        "synthetic_columns": synthetic_columns,
        "synthetic_setpoint_method": "machine_load + 0.01*sin(2*pi*row/97), clipped to [0.1, 1.0]" if synthetic_columns else None,
        "source_filename": Path(filename).name if filename else None,
    }
    return mapped.loc[:, list(OBSERVABLE_COLUMNS)].reset_index(drop=True), source_metadata


def _source_scalar(value: Any) -> Any:
    if value is None or pd.isna(value):
        return None
    if hasattr(value, "item"):
        value = value.item()
    return value if isinstance(value, (str, int, float, bool)) else str(value)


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


@asynccontextmanager
async def application_lifespan(application: FastAPI):
    """Initialize local stores and workflow orchestration with partial-startup cleanup."""
    registry: SessionRegistry = application.state.session_registry
    initialized: list[Any] = []
    try:
        store = registry.graph_snapshot_store or SQLiteGraphSnapshotStore()
        dataset_store = registry.dataset_store or SQLiteDatasetStore()
        registry.set_graph_snapshot_store(store)
        registry.set_dataset_store(dataset_store)
        engineer_graph_store = EngineerGraphStore()
        initialized.append(engineer_graph_store)
        investigation_store = InvestigationStore()
        initialized.append(investigation_store)
        prediction_run_store = PredictionRunStore()
        initialized.append(prediction_run_store)
        observational_run_store = ObservationalSimulationRunStore()
        initialized.append(observational_run_store)
        orchestrator = InvestigationOrchestrator(
            registry,
            investigation_store,
            engineer_graph_store,
            snapshot_store=store,
            prediction_run_store=prediction_run_store,
            observational_run_store=observational_run_store,
        )
        application.state.graph_snapshot_store = store
        application.state.dataset_store = dataset_store
        application.state.engineer_graph_store = engineer_graph_store
        application.state.investigation_store = investigation_store
        application.state.prediction_run_store = prediction_run_store
        application.state.observational_run_store = observational_run_store
        application.state.investigation_orchestrator = orchestrator
        yield
    finally:
        for item in reversed(initialized):
            try:
                item.close()
            except Exception:
                logger.exception("Could not close a local persistence store during shutdown.")
        for name in (
            "graph_snapshot_store", "dataset_store", "engineer_graph_store",
            "investigation_store", "prediction_run_store", "investigation_orchestrator",
            "observational_run_store",
        ):
            setattr(application.state, name, None)


app = FastAPI(lifespan=application_lifespan)
app.state.session_registry = SessionRegistry()


@app.exception_handler(DatasetStoreError)
async def dataset_store_error_handler(request: Request, exc: DatasetStoreError) -> JSONResponse:
    """Return a clear, non-sensitive error when persisted dataset state is unusable."""
    logger.error("Dataset persistence failure: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": {"code": "dataset_store_error", "message": "The stored dataset is unavailable or corrupted. Upload it again or contact the service owner."}},
    )


@app.exception_handler(EngineerGraphStoreError)
async def engineer_graph_store_error_handler(request: Request, exc: EngineerGraphStoreError) -> JSONResponse:
    """Hide local database details from API clients."""
    logger.error("Engineer graph persistence failure: %s", exc)
    return JSONResponse(
        status_code=500,
        content={"detail": {"code": "engineer_graph_store_error", "message": "The engineer-declared graph could not be stored or retrieved safely."}},
    )


@app.exception_handler(InvestigationStoreError)
async def investigation_store_error_handler(request: Request, exc: InvestigationStoreError) -> JSONResponse:
    logger.error("Investigation persistence failure: %s", exc)
    return JSONResponse(status_code=500, content={"detail": {"code": "investigation_store_error", "message": "Investigation state could not be stored or retrieved safely."}})


@app.exception_handler(PredictionRunStoreError)
async def prediction_run_store_error_handler(request: Request, exc: PredictionRunStoreError) -> JSONResponse:
    logger.error("Prediction-run persistence failure: %s", exc)
    return JSONResponse(status_code=500, content={"detail": {"code": "prediction_run_store_error", "message": "Prediction-run state could not be stored or retrieved safely."}})


def _workflow_service(request: Request) -> InvestigationOrchestrator:
    service = getattr(request.app.state, "investigation_orchestrator", None)
    if service is None:
        raise HTTPException(status_code=503, detail={"code": "workflow_unavailable", "message": "Investigation workflow storage is not initialized."})
    return service


def _workflow_error(exc: Exception) -> HTTPException:
    if isinstance(exc, HTTPException):
        return exc
    if isinstance(exc, InvestigationNotFoundError):
        return HTTPException(404, detail={"code": "workflow_record_not_found", "message": str(exc)})
    if isinstance(exc, (InvestigationLineageError, InvestigationSpecificationError, InvestigationStateConflictError)):
        return HTTPException(409, detail={"code": "workflow_conflict", "message": str(exc)})
    if isinstance(exc, InvestigationReferenceError):
        return HTTPException(422, detail={"code": "workflow_reference_invalid", "message": str(exc)})
    if isinstance(exc, (InvestigationServiceError, InvestigationStoreError, PredictionRunStoreError)):
        logger.error("Workflow service failure: %s", exc)
        return HTTPException(500, detail={"code": "workflow_internal_error", "message": "The investigation workflow could not be completed safely."})
    if isinstance(exc, (ValueError, TypeError)):
        return HTTPException(422, detail={"code": "workflow_request_invalid", "message": str(exc)})
    logger.exception("Unexpected workflow API failure", exc_info=exc)
    return HTTPException(500, detail={"code": "workflow_internal_error", "message": "The investigation workflow could not be completed safely."})


def _workflow_event_response(event: Any, *, state_effect: str) -> dict[str, Any]:
    return {"event": event.to_dict(), "state_effect": state_effect}


@app.get("/api/health")
def health() -> dict[str, str]:
    """Liveness endpoint: the API process is responding."""
    return {"status": "ok"}


@app.get("/api/ready")
def readiness(request: Request) -> Any:
    """Readiness endpoint: required local persistence stores are accessible."""
    stores = (
        getattr(request.app.state, name, None)
        for name in (
            "dataset_store", "graph_snapshot_store", "engineer_graph_store",
            "investigation_store", "prediction_run_store", "observational_run_store",
        )
    )
    try:
        for store in stores:
            if store is None or not getattr(store, "path", None):
                raise OSError("A required persistent store is not initialized.")
            path = Path(store.path)
            if not path.is_file():
                raise OSError("A required persistent database is unavailable.")
            with closing(sqlite3.connect(path, timeout=2)) as connection:
                connection.execute("SELECT 1").fetchone()
        persistence_mode = "ready"
        if os.environ.get("RENDER", "").strip().lower() == "true":
            from causaltwin.storage_config import (
                RENDER_DATA_MOUNT,
                RENDER_EPHEMERAL_SQLITE_DIRECTORY,
                render_ephemeral_sqlite_is_active,
            )
            if render_ephemeral_sqlite_is_active():
                ephemeral_root = RENDER_EPHEMERAL_SQLITE_DIRECTORY.resolve()
                for store in (
                    request.app.state.dataset_store,
                    request.app.state.graph_snapshot_store,
                    request.app.state.engineer_graph_store,
                    request.app.state.investigation_store,
                    request.app.state.prediction_run_store,
                ):
                    if not Path(store.path).resolve().is_relative_to(ephemeral_root):
                        raise OSError("A SQLite database is outside the configured ephemeral directory.")
                persistence_mode = "ephemeral"
            elif not RENDER_DATA_MOUNT.is_dir() or not os.path.ismount(str(RENDER_DATA_MOUNT)):
                raise OSError("The configured persistent data mount is unavailable.")
    except (OSError, sqlite3.Error):
        return JSONResponse(
            status_code=503,
            content={"status": "not_ready", "persistence": "unavailable",
                     "message": "Required persistent storage is unavailable."},
        )
    return {"status": "ready", "persistence": persistence_mode}


@app.post("/api/workflow-investigations", status_code=201)
def create_workflow_investigation(payload: WorkflowInvestigationCreateRequest, request: Request) -> dict[str, Any]:
    service = _workflow_service(request)
    try:
        investigation = service.create(
            payload.dataset_id, payload.problem_statement,
            investigation_id=f"inv_{uuid4().hex}", actor=payload.actor, source="api",
            assumptions=tuple(payload.assumptions),
        )
        return {"investigation": investigation.to_dict(), "revision": investigation.revision}
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.get("/api/workflow-investigations/{investigation_id}")
def get_workflow_investigation(investigation_id: str, request: Request) -> dict[str, Any]:
    try:
        investigation = _workflow_service(request).get(investigation_id)
        if investigation is None:
            raise HTTPException(404, detail={"code": "investigation_not_found", "message": "Investigation was not found."})
        return {"investigation": investigation.to_dict(), "revision": investigation.revision}
    except HTTPException:
        raise
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.get("/api/workflow-investigations/{investigation_id}/events")
def get_workflow_events(investigation_id: str, request: Request) -> dict[str, Any]:
    try:
        service = _workflow_service(request)
        events = service.get_history(investigation_id)
        return {"investigation_id": investigation_id, "events": [event.to_dict() for event in events]}
    except KeyError as exc:
        raise HTTPException(404, detail={"code": "investigation_not_found", "message": "Investigation was not found."}) from exc
    except HTTPException:
        raise
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.post("/api/workflow-investigations/{investigation_id}/objective-suggestions")
def suggest_workflow_objective(investigation_id: str, payload: WorkflowObjectiveSuggestionRequest, request: Request) -> dict[str, Any]:
    try:
        event = _workflow_service(request).record_objective(
            investigation_id, payload.objective, confirmed=False, actor=payload.actor, source="api"
        )
        return _workflow_event_response(event, state_effect="EVENT_ONLY")
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.post("/api/workflow-investigations/{investigation_id}/objective-confirmations")
def confirm_workflow_objective(investigation_id: str, payload: WorkflowObjectiveConfirmationRequest, request: Request) -> dict[str, Any]:
    try:
        investigation = _workflow_service(request).confirm_objective_suggestion(
            investigation_id, payload.objective, payload.suggestion_event_id, actor=payload.actor,
            source="api", confirmed_at=payload.confirmed_at, received_at=datetime.now(timezone.utc),
        )
        return {"investigation": investigation.to_dict(), "revision": investigation.revision}
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.post("/api/workflow-investigations/{investigation_id}/variable-mapping-suggestions")
def suggest_workflow_mapping(investigation_id: str, payload: WorkflowMappingSuggestionRequest, request: Request) -> dict[str, Any]:
    try:
        service = _workflow_service(request)
        investigation = service.record_variable_mapping(
            investigation_id, payload.source_column, payload.variable_id, confirmed=False,
            actor=payload.actor, source="api",
        )
        events = service.get_history(investigation_id)
        event = next((item for item in reversed(events) if item.event_type == "VARIABLE_MAPPING_SUGGESTED"
                      and item.payload.get("mapping", {}).get("source_column") == payload.source_column
                      and item.payload.get("mapping", {}).get("variable_id") == payload.variable_id
                      and item.revision == investigation.revision), None)
        return {"investigation": investigation.to_dict(), "revision": investigation.revision,
                "suggestion_event": event.to_dict() if event else None,
                "state_effect": "REVISION_CREATED_WITH_SUGGESTED_MAPPING"}
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.post("/api/workflow-investigations/{investigation_id}/variable-mapping-confirmations")
def confirm_workflow_mapping(investigation_id: str, payload: WorkflowMappingConfirmationRequest, request: Request) -> dict[str, Any]:
    try:
        investigation = _workflow_service(request).confirm_variable_mapping_suggestion(
            investigation_id, payload.source_column, payload.variable_id, payload.suggestion_event_id,
            actor=payload.actor, source="api", confirmed_at=payload.confirmed_at,
            received_at=datetime.now(timezone.utc),
        )
        return {"investigation": investigation.to_dict(), "revision": investigation.revision}
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.post("/api/workflow-investigations/{investigation_id}/outcome-suggestions")
def suggest_workflow_outcome(investigation_id: str, payload: WorkflowOutcomeSuggestionRequest, request: Request) -> dict[str, Any]:
    try:
        event = _workflow_service(request).record_outcome(
            investigation_id, payload.outcome_variable, confirmed=False, actor=payload.actor, source="api"
        )
        return _workflow_event_response(event, state_effect="EVENT_ONLY")
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.post("/api/workflow-investigations/{investigation_id}/outcome-confirmations")
def confirm_workflow_outcome(investigation_id: str, payload: WorkflowOutcomeConfirmationRequest, request: Request) -> dict[str, Any]:
    try:
        investigation = _workflow_service(request).confirm_outcome_suggestion(
            investigation_id, payload.outcome_variable, payload.suggestion_event_id,
            actor=payload.actor, source="api", confirmed_at=payload.confirmed_at,
            received_at=datetime.now(timezone.utc),
        )
        return {"investigation": investigation.to_dict(), "revision": investigation.revision}
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.put("/api/workflow-investigations/{investigation_id}/graph")
def attach_workflow_graph(investigation_id: str, payload: WorkflowGraphAttachmentRequest, request: Request) -> dict[str, Any]:
    reference = payload.reference
    try:
        investigation = _workflow_service(request).attach_graph_by_id(
            investigation_id, kind=reference.kind, actor=payload.actor, source="api",
            graph_id=reference.graph_id if isinstance(reference, EngineerWorkflowGraphReference) else None,
            report_id=reference.report_id if isinstance(reference, ObservationalWorkflowGraphReference) else None,
            snapshot_id=reference.snapshot_id if isinstance(reference, ObservationalWorkflowGraphReference) else None,
        )
        return {"investigation": investigation.to_dict(), "revision": investigation.revision,
                "graph_origin": investigation.selected_graph.kind if investigation.selected_graph else None}
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.post("/api/workflow-investigations/{investigation_id}/prediction-runs")
def create_workflow_prediction_run(
    investigation_id: str, payload: EngineerGraphConditionalPredictionRequest, request: Request
) -> JSONResponse:
    service = _workflow_service(request)
    try:
        investigation = service.get(investigation_id)
        if investigation is None:
            raise HTTPException(404, detail={"code": "investigation_not_found", "message": "Investigation was not found."})
        selected = investigation.selected_graph
        if isinstance(selected, ObservationalGraphReference):
            data, specification, discovery_report, _resolved_reference, graph_fingerprint = service.resolve_observational_simulation_context(investigation_id)
            report = FittedDAGSimulationProvider().simulate(
                data, discovery_report, specification,
                treatment=payload.treatment, outcome=payload.outcome,
                baseline_value=float(payload.baseline_value), target_value=float(payload.target_value),
                single_regime_confirmed=payload.single_regime_confirmed,
                temporal_continuity_confirmed=payload.temporal_continuity_confirmed,
            )
            result = service.record_observational_simulation_run(
                investigation_id, report, actor="user", source="api",
                graph_fingerprint=graph_fingerprint,
            )
            kind = "OBSERVATIONAL_SIMULATION"
        elif isinstance(selected, EngineerDeclaredGraphReference):
            graph = request.app.state.engineer_graph_store.get(selected.graph_id)
            if graph is None:
                raise HTTPException(404, detail={"code": "engineer_graph_not_found", "message": "The attached engineer-declared graph was not found."})
            report = EngineerDeclaredDAGSimulationProvider().simulate(
                graph, request.app.state.session_registry, treatment=payload.treatment, outcome=payload.outcome,
                baseline_value=float(payload.baseline_value), target_value=float(payload.target_value),
                single_regime_confirmed=payload.single_regime_confirmed,
                temporal_continuity_confirmed=payload.temporal_continuity_confirmed,
            )
            result = service.record_conditional_prediction_run(
                investigation_id, report, actor="user", source="api",
            )
            kind = "ENGINEER_DECLARED_CONDITIONAL"
        else:
            raise HTTPException(409, detail={"code": "graph_required", "message": "Attach an observational or engineer-declared graph before requesting a prediction."})
        status_code = 201 if result.status == "RECORDED" else 202
        body = {
            "kind": kind,
            "recording_status": result.status,
            "run_id": result.run.run_id,
            "investigation_id": investigation_id,
            "report_status": result.run.status if kind == "OBSERVATIONAL_SIMULATION" else result.run.report["status"],
            "report_fingerprint": result.run.report_fingerprint,
            "run": result.run.to_dict(),
            "reconciliation_required": result.reconciliation_required,
            "reconciliation_path": f"/api/workflow-investigations/{investigation_id}/prediction-runs/{result.run.run_id}/reconcile" if result.reconciliation_required else None,
            "message": result.message,
            "real_world_outcome_verified": False,
        }
        return JSONResponse(status_code=status_code, content=body)
    except HTTPException:
        raise
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.get("/api/workflow-investigations/{investigation_id}/prediction-runs")
def list_workflow_prediction_runs(investigation_id: str, request: Request) -> dict[str, Any]:
    try:
        runs = _workflow_service(request).list_all_prediction_runs(investigation_id)
        return {"investigation_id": investigation_id, "runs": [{"kind": kind, "run": run.to_dict()} for kind, run in runs]}
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.get("/api/workflow-investigations/{investigation_id}/prediction-runs/{run_id}")
def get_workflow_prediction_run(investigation_id: str, run_id: str, request: Request) -> dict[str, Any]:
    try:
        resolved = _workflow_service(request).get_investigation_prediction_run(investigation_id, run_id)
        if resolved is None:
            raise HTTPException(404, detail={"code": "prediction_run_not_found", "message": "Prediction run was not found."})
        kind, run = resolved
        return {"kind": kind, "run": run.to_dict()}
    except HTTPException:
        raise
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.post("/api/workflow-investigations/{investigation_id}/prediction-runs/{run_id}/reconcile")
def reconcile_workflow_prediction_run(
    investigation_id: str, run_id: str, payload: WorkflowReconcileRequest, request: Request
) -> JSONResponse:
    try:
        kind, result = _workflow_service(request).reconcile_investigation_prediction_run(
            investigation_id, run_id, actor=payload.actor, source="api",
        )
        status_code = 200 if result.status == "RECORDED" else 202
        return JSONResponse(status_code=status_code, content={
            "kind": kind,
            "recording_status": result.status, "run_id": result.run.run_id,
            "investigation_id": investigation_id,
            "report_status": result.run.status if kind == "OBSERVATIONAL_SIMULATION" else result.run.report["status"],
            "report_fingerprint": result.run.report_fingerprint,
            "reconciliation_required": result.reconciliation_required, "message": result.message,
        })
    except Exception as exc:
        raise _workflow_error(exc) from exc


@app.post("/api/data/preview")
async def preview_uploaded_data(file: UploadFile = File(...)) -> dict[str, Any]:
    """Parse a bounded CSV for preview without registering or persisting it."""
    if Path(file.filename or "").suffix.lower() != ".csv":
        raise HTTPException(status_code=415, detail={"code": "invalid_file_type", "message": "Choose a .csv file."})
    content = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(content) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"code": "file_too_large", "message": "CSV files must be 10 MB or smaller."})
    data = _parse_upload_csv(content)
    rows = data.head(8)
    preview = rows.astype(object).where(pd.notna(rows), None).to_dict(orient="records")
    return {"filename": Path(file.filename or "uploaded.csv").name, "file_size_bytes": len(content), "row_count": len(data), "columns": list(data.columns), "preview": preview, "supported_variables": list(OBSERVABLE_COLUMNS), "required_variables": list(OBSERVABLE_COLUMNS), "max_rows": _MAX_UPLOAD_ROWS}


@app.post("/api/data/upload")
async def upload_mapped_data(
    request: Request,
    file: UploadFile = File(...),
    mapping_json: str = File(...),
) -> dict[str, Any]:
    """Validate, map and register local CSV telemetry in the existing registry."""
    if Path(file.filename or "").suffix.lower() != ".csv":
        raise HTTPException(status_code=415, detail={"code": "invalid_file_type", "message": "Choose a .csv file."})
    content = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(content) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"code": "file_too_large", "message": "CSV files must be 10 MB or smaller."})
    data = _parse_upload_csv(content)
    try:
        mapping_payload = UploadMappingRequest.model_validate_json(mapping_json)
    except Exception as exc:
        logger.info("Rejected uploaded CSV mapping: %s", exc)
        raise HTTPException(status_code=422, detail={"code": "invalid_mapping_json", "message": "The column mapping could not be read. Select one target per CSV column."}) from exc
    mapped, source_metadata = _map_uploaded_telemetry(
        data,
        mapping_payload.mapping,
        synthetic_machine_load_setpoint=mapping_payload.synthetic_machine_load_setpoint,
        filename=file.filename,
    )
    from causaltwin.scm.builder import compute_dataset_fingerprint

    registry: SessionRegistry = request.app.state.session_registry
    dataset_id = registry.register_dataset(mapped, source_metadata=source_metadata)
    return {
        "dataset_id": dataset_id,
        "source": "user_uploaded",
        "filename": Path(file.filename or "uploaded.csv").name,
        "row_count": len(mapped),
        "columns": list(mapped.columns),
        "dtypes": {column: str(dtype) for column, dtype in mapped.dtypes.items()},
        "preview": mapped.head(12).to_dict(orient="records"),
        "dataset_fingerprint": compute_dataset_fingerprint(mapped),
        "mapping_metadata": {
            "source_to_canonical_mapping": source_metadata["source_to_canonical_mapping"],
            "unmapped_source_columns": source_metadata["unmapped_source_columns"],
            "synthetic_columns": source_metadata["synthetic_columns"],
            "synthetic_setpoint_method": source_metadata["synthetic_setpoint_method"],
        },
        "warnings": (["machine_load_setpoint is simulated from machine_load and is not a measured telemetry column."] if source_metadata["synthetic_columns"] else []),
        "simulator_context_available": False,
        "limitations": ["No built-in simulator intervention comparison is available for uploaded telemetry."],
    }


@app.post("/api/data/preview")
async def preview_uploaded_data(file: UploadFile = File(...)) -> dict[str, Any]:
    """Parse an uploaded CSV for local header/row preview without storing it."""
    if Path(file.filename or "").suffix.lower() != ".csv":
        raise HTTPException(status_code=415, detail={"code": "invalid_file_type", "message": "Choose a .csv file."})
    content = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(content) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"code": "file_too_large", "message": "CSV files must be 10 MB or smaller."})
    data = _parse_upload_csv(content)
    rows = data.head(8)
    preview = rows.astype(object).where(pd.notna(rows), None).to_dict(orient="records")
    return {"filename": Path(file.filename or "uploaded.csv").name, "file_size_bytes": len(content), "row_count": len(data), "columns": list(data.columns), "preview": preview, "supported_variables": list(OBSERVABLE_COLUMNS), "required_variables": list(OBSERVABLE_COLUMNS), "max_rows": _MAX_UPLOAD_ROWS}


@app.post("/api/data/upload")
async def upload_mapped_data(request: Request, file: UploadFile = File(...), mapping_json: str = File(...)) -> dict[str, Any]:
    """Validate, map and register local CSV telemetry in the existing registry."""
    if Path(file.filename or "").suffix.lower() != ".csv":
        raise HTTPException(status_code=415, detail={"code": "invalid_file_type", "message": "Choose a .csv file."})
    content = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(content) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"code": "file_too_large", "message": "CSV files must be 10 MB or smaller."})
    data = _parse_upload_csv(content)
    try:
        mapping_payload = UploadMappingRequest.model_validate_json(mapping_json)
    except Exception as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_mapping_json", "message": "The column mapping could not be read. Select one target per CSV column."}) from exc
    mapped, source_metadata = _map_uploaded_telemetry(
        data,
        mapping_payload.mapping,
        synthetic_machine_load_setpoint=mapping_payload.synthetic_machine_load_setpoint,
        filename=file.filename,
    )
    from causaltwin.scm.builder import compute_dataset_fingerprint
    registry: SessionRegistry = request.app.state.session_registry
    dataset_id = registry.register_dataset(mapped, source_metadata=source_metadata)
    return {"dataset_id": dataset_id, "source": "user_uploaded", "filename": Path(file.filename or "uploaded.csv").name, "row_count": len(mapped), "columns": list(mapped.columns), "dtypes": {column: str(dtype) for column, dtype in mapped.dtypes.items()}, "preview": mapped.head(12).to_dict(orient="records"), "dataset_fingerprint": compute_dataset_fingerprint(mapped), "mapping_metadata": {"source_to_canonical_mapping": source_metadata["source_to_canonical_mapping"], "unmapped_source_columns": source_metadata["unmapped_source_columns"], "synthetic_columns": source_metadata["synthetic_columns"], "synthetic_setpoint_method": source_metadata["synthetic_setpoint_method"]}, "warnings": (["machine_load_setpoint is simulated from machine_load and is not a measured telemetry column."] if source_metadata["synthetic_columns"] else []), "simulator_context_available": False, "limitations": ["No built-in simulator intervention comparison is available for uploaded telemetry."]}


@app.post("/api/datasets/ingest")
async def ingest_specified_dataset(
    request: Request,
    file: UploadFile = File(...),
    specification_json: str = Form(...),
    selected_outcome: str | None = Form(default=None),
    selected_treatment: str | None = Form(default=None),
    requested_operations_json: str | None = Form(default=None),
    discovery_method: str = Form(default="fci_kci"),
) -> dict[str, Any]:
    """Validate and register a local CSV using an explicit, domain-specific contract."""
    if Path(file.filename or "").suffix.lower() != ".csv":
        raise HTTPException(status_code=415, detail={"code": "invalid_file_type", "message": "Choose a .csv file."})
    content = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(content) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"code": "file_too_large", "message": "CSV files must be 10 MB or smaller."})
    if len(specification_json.encode("utf-8")) > 1_000_000:
        raise HTTPException(status_code=413, detail={"code": "specification_too_large", "message": "Dataset specifications must be 1 MB or smaller."})
    try:
        specification = dataset_specification_from_json(specification_json)
    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_specification", "message": str(exc)}) from exc

    requested_operations: tuple[str, ...] | None = None
    if requested_operations_json is not None:
        try:
            requested_payload = json.loads(
                requested_operations_json,
                parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant {value}.")),
            )
            if not isinstance(requested_payload, list) or any(not isinstance(item, str) for item in requested_payload):
                raise ValueError("requested_operations_json must be a JSON array of operation names.")
            requested_operations = tuple(requested_payload)
        except (json.JSONDecodeError, ValueError) as exc:
            raise HTTPException(status_code=422, detail={"code": "invalid_requested_operations", "message": str(exc)}) from exc

    try:
        result = validate_generic_csv(content, specification)
    except GenericIngestionError as exc:
        logger.info("Rejected generic CSV dataset %r: %s", file.filename, exc.message)
        raise HTTPException(status_code=exc.status_code, detail=exc.to_detail()) from exc

    try:
        capabilities = assess_dataset_capabilities(
            specification,
            available_columns=tuple(str(column) for column in result.data.columns),
            available_metadata={"index_available": specification.time is not None and specification.time.use_index},
            selected_outcome=selected_outcome,
            selected_treatment=selected_treatment,
            requested_operations=(
                requested_operations
                if requested_operations is not None
                else ("discovery", "estimation", "intervention", "temporal_analysis", "event_ingestion", "event_alignment", "event_analysis", "recommendation")
            ),
            discovery_method=discovery_method,  # type: ignore[arg-type]
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_capability_request", "message": str(exc)}) from exc

    registry: SessionRegistry = request.app.state.session_registry
    try:
        dataset_id = registry.register_dataset(result.data, specification=specification)
    except (TypeError, ValueError) as exc:
        logger.info("Rejected generic CSV dataset registration %r: %s", file.filename, exc)
        raise HTTPException(status_code=422, detail={"code": "dataset_registration_rejected", "message": str(exc)}) from exc

    from causaltwin.scm.builder import compute_dataset_fingerprint

    unsupported = [
        {"operation": name, **capability.to_dict()}
        for name, capability in capabilities.operations.items()
        if capability.status in {"UNSUPPORTED", "REQUIRES_EVIDENCE"}
    ]
    return {
        "dataset_id": dataset_id,
        "source": "user_uploaded_generic",
        "filename": Path(file.filename or "uploaded.csv").name,
        "specification": specification.to_dict(),
        "row_count": int(len(result.data)),
        "column_count": int(len(result.data.columns)),
        "columns": [str(column) for column in result.data.columns],
        "dtypes": {str(column): str(dtype) for column, dtype in result.data.dtypes.items()},
        "preview": json_safe_preview(result.data),
        "dataset_fingerprint": compute_dataset_fingerprint(result.data),
        "validation": {
            "status": "WARNING" if result.warnings else "PASS",
            "errors": [],
            "warnings": list(result.warnings),
            "unmapped_columns": list(result.unmapped_columns),
        },
        "timestamp_availability": result.timestamp,
        "declared_variables": [
            {
                "identifier": variable.identifier,
                "display_name": variable.display_name,
                "roles": list(variable.roles),
                "data_type": variable.data_type,
                "unit": variable.unit,
                "discovery_eligible": variable.discovery_eligible,
                "estimation_eligible": variable.estimation_eligible,
                "intervention_eligible": variable.intervention_eligible,
                "present": variable.identifier in result.data.columns,
            }
            for variable in specification.variables
        ],
        "capability_assessment": capabilities.to_dict(),
        "unsupported_operations_or_missing_evidence": unsupported,
        "event_ingestion": result.event_ingestion,
        "simulator_context_available": False,
        "limitations": [
            "Upload validation establishes schema/value compatibility only; it does not establish causal identifiability, sample sufficiency, positivity, or model accuracy.",
            "Generic dataset registration does not make the current factory-specific investigation pipeline generic.",
            *([result.event_ingestion["reason"]] if result.event_ingestion["status"] == "UNSUPPORTED" else []),
        ],
    }


@app.post("/api/datasets/{dataset_id}/engineer-graphs")
def register_engineer_graph(
    dataset_id: str,
    payload: EngineerGraphRegistrationRequest,
    request: Request,
) -> dict[str, Any]:
    """Validate and persist an engineer declaration bound to registered lineage."""
    registry: SessionRegistry = request.app.state.session_registry
    try:
        data = registry.get_dataset(dataset_id)
        specification = registry.get_dataset_specification(dataset_id)
        dataset_fingerprint = registry.get_dataset_fingerprint(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "unknown_dataset", "message": "The requested dataset is not registered."}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_dataset_id", "message": str(exc)}) from exc

    if specification is None:
        raise HTTPException(
            status_code=409,
            detail={"code": "dataset_specification_required", "message": "Engineer-declared graphs require a registered DatasetSpecification."},
        )

    try:
        graph = EngineerDeclaredDAG(
            graph_id=payload.graph_id,
            version=payload.graph_version,
            dataset_id=dataset_id,
            variables=payload.variable_ids,
            edges=tuple(EngineerDeclaredEdge(source=edge.source, target=edge.target) for edge in payload.edges),
            dataset_fingerprint=dataset_fingerprint,
            specification_identifier=specification.identifier,
            specification_version=specification.version,
            author=payload.author,
            source_reference=payload.source,
            declared_at=datetime.fromisoformat(payload.declared_at.replace("Z", "+00:00")),
            assumptions=payload.assumptions,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_engineer_graph", "message": str(exc)}) from exc

    compatibility = validate_registered_engineer_dag(graph, registry)
    compatibility_payload = {
        "compatible": compatibility.compatible,
        "dataset_id": compatibility.dataset_id,
        "graph_id": compatibility.graph_id,
        "checked_variables": list(compatibility.checked_variables),
        "issues": [
            {"code": issue.code, "message": issue.message, "variable": issue.variable, "details": dict(issue.details)}
            for issue in compatibility.issues
        ],
    }
    compatibility_codes = {issue.code for issue in compatibility.issues}
    if compatibility_codes & {"dataset_unavailable", "dataset_fingerprint_unavailable"}:
        raise HTTPException(
            status_code=500,
            detail={"code": "engineer_graph_validation_unavailable", "message": "Registered dataset lineage could not be verified safely."},
        )
    if "dataset_not_found" in compatibility_codes:
        raise HTTPException(status_code=404, detail={"code": "unknown_dataset", "message": "The requested dataset is no longer registered."})
    if not compatibility.compatible:
        lineage_codes = {
            "dataset_id_mismatch", "dataset_fingerprint_mismatch", "registry_fingerprint_mismatch",
            "specification_id_mismatch", "specification_version_mismatch",
        }
        lineage_conflict = any(issue.code in lineage_codes for issue in compatibility.issues)
        raise HTTPException(
            status_code=409 if lineage_conflict else 422,
            detail={
                "code": "engineer_graph_lineage_conflict" if lineage_conflict else "engineer_graph_incompatible",
                "message": "The declaration does not match the registered dataset lineage." if lineage_conflict else "The declaration contains variables or data that are incompatible with the registered specification.",
                "compatibility": compatibility_payload,
            },
        )

    store: EngineerGraphStore | None = getattr(request.app.state, "engineer_graph_store", None)
    if store is None:
        raise HTTPException(status_code=500, detail={"code": "engineer_graph_store_unavailable", "message": "Engineer graph storage is not available."})
    try:
        store.register(graph)
        stored_graph = store.get(graph.graph_id)
        if stored_graph is None:
            raise EngineerGraphStoreError("Stored engineer graph was not retrievable after registration.")
    except DuplicateEngineerGraphError as exc:
        raise HTTPException(status_code=409, detail={"code": "duplicate_engineer_graph_id", "message": "This graph_id is already registered; declarations are immutable. Use a new graph_id for a new version."}) from exc

    return {
        "status": "REGISTERED",
        "declaration": stored_graph.to_dict(),
        "graph_fingerprint": stored_graph.fingerprint,
        "compatibility": compatibility_payload,
        "limitations": [
            "This is an engineer-declared graph, not a graph discovered from observational data.",
            "Compatibility checks do not establish causal identification or validate the truth of declared edges.",
        ],
    }


@app.post("/api/datasets/{dataset_id}/engineer-graphs/{graph_id}/conditional-predictions")
def predict_with_engineer_graph(
    dataset_id: str,
    graph_id: str,
    payload: EngineerGraphConditionalPredictionRequest,
    request: Request,
) -> dict[str, Any]:
    """Return a conditional model prediction for a stored engineer DAG."""
    if not math.isfinite(float(payload.baseline_value)) or not math.isfinite(float(payload.target_value)):
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_intervention_value", "message": "baseline_value and target_value must be finite numbers."},
        )
    store: EngineerGraphStore | None = getattr(request.app.state, "engineer_graph_store", None)
    if store is None:
        raise HTTPException(
            status_code=500,
            detail={"code": "engineer_graph_store_unavailable", "message": "Engineer graph storage is not available."},
        )
    graph = store.get(graph_id)
    if graph is None:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_engineer_graph", "message": "The requested engineer-declared graph is not registered."},
        )
    if graph.dataset_id != dataset_id:
        raise HTTPException(
            status_code=409,
            detail={"code": "engineer_graph_dataset_mismatch", "message": "The graph is registered for a different dataset."},
        )

    registry: SessionRegistry = request.app.state.session_registry
    try:
        data = registry.get_dataset(dataset_id)
        specification = registry.get_dataset_specification(dataset_id)
        registered_fingerprint = registry.get_dataset_fingerprint(dataset_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_dataset", "message": "The requested dataset is not registered."},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_dataset_id", "message": str(exc)},
        ) from exc
    except DatasetStoreError:
        # The registered dataset could not be safely reconstructed from storage.
        # The shared handler returns a sanitized 500 response.
        raise

    if specification is None:
        raise HTTPException(
            status_code=409,
            detail={"code": "dataset_specification_required", "message": "Conditional prediction requires the registered DatasetSpecification."},
        )
    try:
        current_fingerprint = compute_dataset_fingerprint(data)
    except Exception as exc:
        logger.error("Could not verify dataset fingerprint for conditional prediction (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail={"code": "dataset_lineage_unavailable", "message": "Registered dataset lineage could not be verified safely."},
        ) from exc
    if (
        registered_fingerprint != current_fingerprint
        or graph.dataset_fingerprint != registered_fingerprint
        or graph.specification_identifier != specification.identifier
        or graph.specification_version != specification.version
    ):
        raise HTTPException(
            status_code=409,
            detail={"code": "engineer_graph_lineage_conflict", "message": "The stored graph does not match the current dataset fingerprint or specification version."},
        )

    try:
        report = EngineerDeclaredDAGSimulationProvider().simulate(
            graph,
            registry,
            treatment=payload.treatment,
            outcome=payload.outcome,
            baseline_value=float(payload.baseline_value),
            target_value=float(payload.target_value),
            single_regime_confirmed=payload.single_regime_confirmed,
            temporal_continuity_confirmed=payload.temporal_continuity_confirmed,
        )
        return report.to_dict()
    except Exception as exc:
        logger.error("Engineer-declared conditional prediction failed (%s).", type(exc).__name__)
        raise HTTPException(
            status_code=500,
            detail={"code": "conditional_prediction_failed", "message": "Conditional prediction could not be completed safely."},
        ) from exc


@app.post("/api/datasets/{dataset_id}/events/ingest")
async def ingest_dataset_events(
    dataset_id: str,
    request: Request,
    file: UploadFile = File(...),
    event_schema_json: str = Form(...),
) -> dict[str, Any]:
    """Ingest a distinct event stream against the registered dataset's declared event schema."""
    if Path(file.filename or "").suffix.lower() != ".csv":
        raise HTTPException(status_code=415, detail={"code": "invalid_file_type", "message": "Choose an event .csv file."})
    content = await file.read(_MAX_UPLOAD_BYTES + 1)
    if len(content) > _MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail={"code": "file_too_large", "message": "Event CSV files must be 10 MB or smaller."})
    registry: SessionRegistry = request.app.state.session_registry
    try:
        specification = registry.get_dataset_specification(dataset_id)
        fingerprint = registry.get_dataset_fingerprint(dataset_id)
    except (KeyError, ValueError) as exc:
        raise HTTPException(status_code=404, detail={"code": "unknown_dataset", "message": str(exc)}) from exc
    if specification is None or specification.events is None:
        raise HTTPException(status_code=422, detail={"code": "event_schema_not_declared", "message": "This dataset has no explicit event schema. Upload its measurements with an EventSpecification first."})
    try:
        supplied_schema = json.loads(event_schema_json, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
    except (json.JSONDecodeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_event_schema", "message": "Event schema must be valid JSON.", "issues": []}) from exc
    try:
        candidate_spec = dataset_specification_from_json(json.dumps({**specification.to_dict(), "events": supplied_schema}))
    except (TypeError, ValueError, KeyError) as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_event_schema", "message": str(exc), "issues": []}) from exc
    if candidate_spec.events != specification.events:
        raise HTTPException(status_code=409, detail={"code": "event_schema_mismatch", "message": "The supplied event schema must exactly match the registered dataset specification."})
    try:
        stream = ingest_event_csv(content, specification.events)
        stream_id = registry.register_event_stream(dataset_id, stream)
    except GenericIngestionError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.to_detail()) from exc
    except (TypeError, ValueError) as exc:
        raise HTTPException(status_code=422, detail={"code": "event_ingestion_failed", "message": str(exc), "issues": []}) from exc
    return {
        "status": "VALIDATED", "dataset_id": dataset_id, "event_stream_id": stream_id,
        "dataset_fingerprint": fingerprint, "specification_identifier": specification.identifier,
        "specification_version": specification.version, "event_stream_fingerprint": stream.fingerprint,
        "filename": Path(file.filename or "events.csv").name, "record_count": len(stream.records),
        "columns": list(stream.columns), "timezone": stream.timezone, "ordering_policy": stream.ordering,
        "duplicate_policy": "preserve_all_records", "preview": list(stream.records[:8]),
        "measurement_data_modified": False,
        "limitations": ["Raw events remain separate and are not included in causal discovery variables.", "Event occurrence and temporal precedence do not establish causal effects."],
    }


@app.post("/api/datasets/{dataset_id}/events/align")
def align_dataset_events(dataset_id: str, payload: EventAlignmentRequest, request: Request) -> dict[str, Any]:
    """Align event timestamps into explicit fixed-duration windows over selected measurements."""
    registry: SessionRegistry = request.app.state.session_registry
    try:
        specification = registry.get_dataset_specification(dataset_id)
        fingerprint = registry.get_dataset_fingerprint(dataset_id)
        stream = registry.get_event_stream(dataset_id, payload.event_stream_id)
        data = registry.get_dataset(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "unknown_dataset_or_event_stream", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "event_provenance_mismatch", "message": str(exc)}) from exc
    if specification is None or specification.time is None or specification.time.timestamp_column is None or not specification.time.timezone:
        raise HTTPException(status_code=422, detail={"code": "measurement_time_required", "message": "Alignment requires a declared measurement timestamp column and timezone."})
    if specification.events is None or not specification.events.timezone:
        raise HTTPException(status_code=422, detail={"code": "event_time_required", "message": "Alignment requires a declared event timestamp timezone."})
    start = payload.start_row if payload.start_row is not None else 0
    end = payload.end_row if payload.end_row is not None else len(data)
    if start < 0 or end > len(data) or end <= start:
        raise HTTPException(status_code=422, detail={"code": "invalid_window", "message": "The measurement row window must be valid and half-open."})
    try:
        summary = align_event_stream(stream, data[specification.time.timestamp_column].iloc[start:end], window_seconds=float(payload.window_seconds), start_row=start)
    except (TypeError, ValueError, OverflowError) as exc:
        raise HTTPException(status_code=422, detail={"code": "event_alignment_failed", "message": str(exc)}) from exc
    return {
        "status": "ALIGNED", "dataset_id": dataset_id, "event_stream_id": payload.event_stream_id,
        "dataset_fingerprint": fingerprint, "specification_identifier": specification.identifier,
        "specification_version": specification.version, "event_stream_fingerprint": stream.fingerprint,
        "measurement_timezone": specification.time.timezone, "event_timezone": specification.events.timezone,
        "provenance": {"method": summary["method"], "window_seconds": summary["window_seconds"], "start_row": start, "end_row": end},
        **summary,
        "causal_features_created": False,
        "limitations": ["Alignment groups events by timestamps only; it does not imply causal direction or create event-derived discovery variables."],
    }


@app.post("/api/datasets/{dataset_id}/investigations")
def investigate_generic_dataset(
    dataset_id: str,
    payload: GenericDiscoveryRequest,
    request: Request,
) -> dict[str, Any]:
    """Run existing FCI/KCI or PC/Fisher-Z discovery on a registered generic dataset."""
    registry: SessionRegistry = request.app.state.session_registry
    try:
        data = registry.get_dataset(dataset_id)
        specification = registry.get_dataset_specification(dataset_id)
        fingerprint = registry.get_dataset_fingerprint(dataset_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_dataset", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_dataset_id", "message": str(exc)},
        ) from exc
    if specification is None:
        raise HTTPException(
            status_code=422,
            detail={
                "code": "dataset_specification_required",
                "message": "This dataset was not registered with a generic DatasetSpec.",
            },
        )

    if payload.start_row is not None:
        if (
            specification.time is None
            or not (specification.time.use_index or specification.time.timestamp_column)
            or specification.time.ordering_policy == "unordered"
        ):
            raise HTTPException(
                status_code=422,
                detail={
                    "code": "temporal_window_unavailable",
                    "message": "A row window can be selected only when the DatasetSpec declares an ordered time axis.",
                },
            )
        if payload.end_row is not None and payload.end_row > len(data):
            raise HTTPException(
                status_code=422,
                detail={"code": "invalid_window", "message": "end_row exceeds the dataset row count."},
            )

    declared = specification.variable_map
    available = set(map(str, data.columns))
    eligible_present = tuple(
        variable.identifier
        for variable in specification.variables
        if variable.discovery_eligible
        and "ignored" not in variable.roles
        and variable.identifier in available
    )
    if payload.selected_variables is None:
        selected = eligible_present
    else:
        selected = tuple(payload.selected_variables)
        if len(set(selected)) != len(selected):
            raise HTTPException(
                status_code=422,
                detail={"code": "duplicate_selected_variables", "message": "selected_variables must not contain duplicates."},
            )
        unknown = [name for name in selected if name not in declared]
        if unknown:
            raise HTTPException(
                status_code=422,
                detail={"code": "unknown_selected_variables", "message": f"Variables are not declared in the DatasetSpec: {unknown}."},
            )
        ineligible = [
            name for name in selected
            if not declared[name].discovery_eligible or "ignored" in declared[name].roles
        ]
        if ineligible:
            raise HTTPException(
                status_code=422,
                detail={"code": "ineligible_selected_variables", "message": f"Variables are not declared discovery-eligible: {ineligible}."},
            )
        missing = [name for name in selected if name not in available]
        if missing:
            raise HTTPException(
                status_code=422,
                detail={"code": "missing_selected_variables", "message": f"Selected variables are not present in this dataset: {missing}."},
            )

    algorithm, ci_test = (
        ("fci", "kci") if payload.method == "fci_kci" else ("pc", "fisherz")
    )
    unsupported_types = [
        {"identifier": name, "data_type": declared[name].data_type}
        for name in selected
        if (
            declared[name].data_type not in {"continuous", "binary"}
            if payload.method == "fci_kci"
            else declared[name].data_type != "continuous"
        )
    ]
    excluded = [
        variable.identifier
        for variable in specification.variables
        if variable.identifier not in selected
    ]
    unsupported_reasons: list[str] = []
    if len(selected) < 2:
        unsupported_reasons.append(
            "At least two present, discovery-eligible variables are required."
        )
    if unsupported_types:
        if payload.method == "fci_kci":
            unsupported_reasons.append(
                "FCI/KCI currently accepts only declared continuous or binary variables; categorical and integer/count variables are not passed to numeric CI tests."
            )
        else:
            unsupported_reasons.append(
                "PC/Fisher-Z currently accepts only declared continuous variables; binary, categorical, and integer/count variables are not silently encoded or coerced."
            )
    if unsupported_reasons:
        return {
            "status": "UNSUPPORTED",
            "investigation_id": None,
            "dataset_id": dataset_id,
            "specification_version": specification.version,
            "dataset_fingerprint": fingerprint,
            "method": payload.method,
            "selected_variables": list(selected),
            "excluded_variables": excluded,
            "window": {
                "start_row": payload.start_row if payload.start_row is not None else 0,
                "end_row": payload.end_row if payload.end_row is not None else len(data),
                "temporal_axis_declared": specification.time is not None,
            },
            "graph": None,
            "unsupported_types": unsupported_types,
            "capability_warnings": unsupported_reasons,
            "limitations": [
                "Structural support is not proof of causal identifiability, statistical adequacy, or real-world validity."
            ],
        }

    variable_types = {name: declared[name].data_type for name in selected}
    try:
        config = DiscoveryConfig(
            algorithm=algorithm,
            ci_test=ci_test,
            alpha=float(payload.alpha),
            max_samples=payload.max_samples,
            seed=payload.seed,
            enforce_setpoint_tiers=False,
        )
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_discovery_configuration", "message": str(exc)},
        ) from exc
    engine = CausalDiscoveryEngine(config, generic_variable_types=variable_types)
    try:
        report = engine.discover(
            data,
            start_row=payload.start_row,
            end_row=payload.end_row,
        )
    except (TypeError, ValueError) as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "generic_discovery_input_invalid", "message": str(exc)},
        ) from exc
    report = replace(
        report,
        dataset_specification_identifier=specification.identifier,
        dataset_specification_version=specification.version,
    )
    try:
        report_id = registry.register_report(report, dataset_id=dataset_id)
    except (TypeError, ValueError, KeyError) as exc:
        logger.exception("Could not register generic discovery report for %s", dataset_id)
        raise HTTPException(
            status_code=500,
            detail={"code": "generic_report_registration_failed", "message": "The discovery report could not be linked to its source dataset."},
        ) from exc

    window_start = report.window_start_row or 0
    window_end = report.window_end_row if report.window_end_row is not None else len(data)
    timestamp_metadata: dict[str, Any] | None = None
    if specification.time and specification.time.timestamp_column:
        time_column = specification.time.timestamp_column
        timestamp_metadata = {
            "column": time_column,
            "start": data[time_column].iloc[window_start].isoformat() if window_end > window_start and hasattr(data[time_column].iloc[window_start], "isoformat") else (str(data[time_column].iloc[window_start]) if window_end > window_start else None),
            "end": data[time_column].iloc[window_end - 1].isoformat() if window_end > window_start and hasattr(data[time_column].iloc[window_end - 1], "isoformat") else (str(data[time_column].iloc[window_end - 1]) if window_end > window_start else None),
        }
    return {
        "status": report.status,
        "investigation_id": report_id,
        "dataset_id": dataset_id,
        "specification_version": specification.version,
        "dataset_fingerprint": fingerprint,
        "selected_variables": [
            {
                "identifier": name,
                "display_name": declared[name].display_name,
                "data_type": declared[name].data_type,
                "unit": declared[name].unit,
                "roles": list(declared[name].roles),
            }
            for name in selected
        ],
        "excluded_variables": excluded,
        "window": {
            "start_row": window_start,
            "end_row": window_end,
            "temporal_axis_declared": specification.time is not None,
            "timestamps": timestamp_metadata,
        },
        "method": payload.method,
        "discovery_configuration": {
            "algorithm": algorithm,
            "ci_test": ci_test,
            "alpha": config.alpha,
            "max_samples": config.max_samples,
            "seed": config.seed,
            "subsampling_strategy": config.subsampling_strategy,
            "background_constraints_enabled": False,
        },
        "assumptions": list(report.assumptions),
        "capability_warnings": [
            "Discovery is observational and does not establish that a declared outcome is causally identifiable.",
            *(["Binary variables use numeric 0/1 encoding with KCI; calibration may be limited, especially for rare classes."] if ci_test == "kci" and any(variable_types[name] == "binary" for name in selected) else []),
        ],
        "limitations": list(report.limitations),
        "graph": {
            "status": report.status,
            "variables": list(report.variables),
            "edges": [edge.to_dict() for edge in report.edges],
            "endpoint_semantics": {
                "TAIL": "tail endpoint",
                "ARROW": "arrow endpoint",
                "CIRCLE": "unresolved endpoint",
                "notation": "PAG/CPDAG endpoint marks are preserved; no direction is inferred from variable role or name.",
            },
        },
        "discovery_report": report.to_dict(),
    }


@app.post("/api/datasets/{dataset_id}/graph-snapshots")
def create_graph_snapshots(dataset_id: str, payload: GraphSnapshotRequest, request: Request) -> dict[str, Any]:
    """Create append-only graph snapshots by reusing generic discovery for each row window."""
    registry: SessionRegistry = request.app.state.session_registry
    try:
        data = registry.get_dataset(dataset_id)
        specification = registry.get_dataset_specification(dataset_id)
        fingerprint = registry.get_dataset_fingerprint(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "unknown_dataset", "message": str(exc)}) from exc
    if specification is None:
        raise HTTPException(status_code=422, detail={"code": "dataset_specification_required", "message": "Graph snapshots require a registered DatasetSpec."})

    config_summary = {
        "algorithm": "fci" if payload.method == "fci_kci" else "pc",
        "ci_test": "kci" if payload.method == "fci_kci" else "fisherz",
        "alpha": payload.alpha, "max_samples": payload.max_samples, "seed": payload.seed,
        "subsampling_strategy": "uniform_random", "background_constraints_enabled": False,
    }
    eligible = [variable.identifier for variable in specification.variables if variable.discovery_eligible and "ignored" not in variable.roles]
    created: list[dict[str, Any]] = []
    for window in payload.windows:
        start, end = window.start_row, window.end_row
        reasons: list[str] = []
        if start < 0 or end <= start or end > len(data):
            reasons.append(f"Window [{start}, {end}) must satisfy 0 <= start < end <= {len(data)}.")
        elif end - start < 20:
            reasons.append(f"Window [{start}, {end}) has {end-start} rows; generic discovery requires at least 20 observations.")
        result: dict[str, Any] | None = None
        if not reasons:
            discovery_request = GenericDiscoveryRequest(
                method=payload.method, selected_variables=payload.selected_variables,
                alpha=payload.alpha, max_samples=payload.max_samples, seed=payload.seed,
                start_row=start, end_row=end,
            )
            try:
                result = investigate_generic_dataset(dataset_id, discovery_request, request)
                if result.get("status") != "SUCCESS" or result.get("graph") is None:
                    reasons.extend(result.get("capability_warnings", []))
                    if not reasons:
                        reasons.append(f"Discovery returned status {result.get('status')!r} without a successful graph.")
            except HTTPException as exc:
                reasons.append(str(exc.detail))
            except (TypeError, ValueError) as exc:
                reasons.append(str(exc))
        selected = result.get("selected_variables", []) if result else payload.selected_variables or eligible
        snapshot: dict[str, Any] = {
            "status": "SUCCESS" if not reasons else "FAILED",
            "series_id": payload.series_id,
            "dataset_id": dataset_id,
            "dataset_fingerprint": fingerprint,
            "specification_identifier": specification.identifier,
            "specification_version": specification.version,
            "window_start_row": start,
            "window_end_row": end,
            "window": result.get("window") if result else {"start_row": start, "end_row": end},
            "method": payload.method,
            "selected_variables": [item["identifier"] if isinstance(item, dict) else item for item in selected],
            "variable_metadata": result.get("selected_variables", []) if result else [],
            "discovery_configuration": result.get("discovery_configuration", config_summary) if result else config_summary,
            "assumptions": result.get("assumptions", []) if result else [],
            "warnings": result.get("capability_warnings", []) if result else [],
            "limitations": result.get("limitations", []) if result else [],
            "failure_reasons": reasons,
            "investigation_id": result.get("investigation_id") if result else None,
            "report_reference": result.get("investigation_id") if result else None,
            "graph": result.get("graph") if result and not reasons else None,
            "discovery_report": result.get("discovery_report") if result else None,
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            snapshot_id = registry.register_graph_snapshot(dataset_id, snapshot)
            created.append(registry.get_graph_snapshot(dataset_id, snapshot_id))
        except SnapshotStoreError as exc:
            logger.exception("Could not persist graph snapshot for dataset %s", dataset_id)
            raise HTTPException(status_code=500, detail={"code": "graph_snapshot_storage_error", "message": "The graph snapshot could not be stored."}) from exc
    created.sort(key=lambda item: (item["window_start_row"], item["window_end_row"], item["snapshot_id"]))
    return {"dataset_id": dataset_id, "dataset_fingerprint": fingerprint, "specification_identifier": specification.identifier,
            "specification_version": specification.version, "series_id": payload.series_id, "snapshot_count": len(created), "snapshots": created}


@app.get("/api/datasets/{dataset_id}/graph-snapshots")
def list_graph_snapshots(dataset_id: str, request: Request, series_id: str | None = Query(default=None)) -> dict[str, Any]:
    registry: SessionRegistry = request.app.state.session_registry
    try:
        snapshots = registry.list_graph_snapshots(dataset_id, series_id=series_id)
        if snapshots:
            fingerprint = snapshots[0]["dataset_fingerprint"]
        else:
            stored_for_dataset = registry.list_graph_snapshots(dataset_id) if series_id is not None else ()
            if stored_for_dataset:
                fingerprint = stored_for_dataset[0]["dataset_fingerprint"]
            else:
                try:
                    fingerprint = registry.get_dataset_fingerprint(dataset_id)
                except KeyError as exc:
                    raise HTTPException(status_code=404, detail={"code": "unknown_dataset", "message": str(exc)}) from exc
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "unknown_dataset", "message": str(exc)}) from exc
    except SnapshotStoreError as exc:
        logger.exception("Could not list graph snapshots for dataset %s", dataset_id)
        raise HTTPException(status_code=500, detail={"code": "graph_snapshot_storage_error", "message": "Graph snapshots could not be loaded."}) from exc
    return {"dataset_id": dataset_id, "dataset_fingerprint": fingerprint, "series_id": series_id,
            "snapshot_count": len(snapshots), "snapshots": list(snapshots)}


@app.get("/api/datasets/{dataset_id}/graph-snapshots/{snapshot_id}")
def get_graph_snapshot(dataset_id: str, snapshot_id: str, request: Request) -> dict[str, Any]:
    try:
        return request.app.state.session_registry.get_graph_snapshot(dataset_id, snapshot_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "unknown_snapshot_or_dataset", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "snapshot_provenance_mismatch", "message": str(exc)}) from exc
    except SnapshotStoreError as exc:
        logger.exception("Could not retrieve graph snapshot %s for dataset %s", snapshot_id, dataset_id)
        raise HTTPException(status_code=500, detail={"code": "graph_snapshot_storage_error", "message": "The graph snapshot could not be loaded."}) from exc


@app.post("/api/datasets/{dataset_id}/graph-snapshots/compare")
def compare_dataset_graph_snapshots(dataset_id: str, payload: GraphSnapshotCompareRequest, request: Request) -> dict[str, Any]:
    from causaltwin.graph_snapshots import compare_graph_snapshots
    registry: SessionRegistry = request.app.state.session_registry
    try:
        earlier = registry.get_graph_snapshot(dataset_id, payload.earlier_snapshot_id)
        later = registry.get_graph_snapshot(dataset_id, payload.later_snapshot_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "unknown_snapshot", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "snapshot_provenance_mismatch", "message": str(exc)}) from exc
    except SnapshotStoreError as exc:
        logger.exception("Could not load graph snapshots for comparison in dataset %s", dataset_id)
        raise HTTPException(status_code=500, detail={"code": "graph_snapshot_storage_error", "message": "Graph snapshots could not be loaded for comparison."}) from exc
    return compare_graph_snapshots(earlier, later)


@app.post("/api/datasets/{dataset_id}/effects")
def estimate_generic_effect(
    dataset_id: str,
    payload: GenericEffectRequest,
    request: Request,
) -> dict[str, Any]:
    """Identify and, when requested and supported, estimate a generic total effect."""
    registry: SessionRegistry = request.app.state.session_registry
    try:
        data = registry.get_dataset(dataset_id)
        specification = registry.get_dataset_specification(dataset_id)
        fingerprint = registry.get_dataset_fingerprint(dataset_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_dataset", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=422,
            detail={"code": "invalid_dataset_id", "message": str(exc)},
        ) from exc
    if specification is None:
        raise HTTPException(
            status_code=422,
            detail={"code": "dataset_specification_required", "message": "This dataset has no registered DatasetSpec."},
        )

    try:
        report = registry.get_report(payload.investigation_id, dataset_id=dataset_id)
    except KeyError as exc:
        raise HTTPException(
            status_code=404,
            detail={"code": "unknown_investigation", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        raise HTTPException(
            status_code=409,
            detail={"code": "investigation_dataset_mismatch", "message": str(exc)},
        ) from exc
    if (
        report.dataset_specification_identifier != specification.identifier
        or report.dataset_specification_version != specification.version
        or report.source_dataset_fingerprint != fingerprint
    ):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "investigation_specification_mismatch",
                "message": "The investigation provenance does not match this dataset's current specification and fingerprint.",
            },
        )

    report_start = report.window_start_row if report.window_start_row is not None else 0
    report_end = report.window_end_row if report.window_end_row is not None else len(data)
    if payload.start_row is not None and (payload.start_row, payload.end_row) != (report_start, report_end):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "incompatible_analysis_window",
                "message": "Effect analysis must use the exact row window used to discover this graph.",
                "discovery_window": {"start_row": report_start, "end_row": report_end},
            },
        )

    declared = specification.variable_map
    unknown = [name for name in (payload.treatment, payload.outcome) if name not in declared]
    if unknown:
        raise HTTPException(
            status_code=422,
            detail={"code": "undeclared_effect_variable", "message": f"Variables are not declared in DatasetSpec: {unknown}."},
        )
    treatment_spec = declared[payload.treatment]
    outcome_spec = declared[payload.outcome]
    selected_metadata = {
        "treatment": {
            "identifier": treatment_spec.identifier,
            "display_name": treatment_spec.display_name,
            "data_type": treatment_spec.data_type,
            "unit": treatment_spec.unit,
        },
        "outcome": {
            "identifier": outcome_spec.identifier,
            "display_name": outcome_spec.display_name,
            "data_type": outcome_spec.data_type,
            "unit": outcome_spec.unit,
        },
    }
    graph_payload = {
        "status": report.status,
        "variables": list(report.variables),
        "edges": [edge.to_dict() for edge in report.edges],
        "endpoint_semantics": {
            "TAIL": "tail endpoint",
            "ARROW": "arrow endpoint",
            "CIRCLE": "unresolved endpoint",
            "notation": "Original PAG/CPDAG endpoint marks are preserved; variable roles and names do not orient edges.",
        },
    }

    def unsupported(reason: str) -> dict[str, Any]:
        return {
            "status": "UNSUPPORTED",
            "dataset_id": dataset_id,
            "investigation_id": payload.investigation_id,
            "specification_identifier": specification.identifier,
            "specification_version": specification.version,
            "dataset_fingerprint": fingerprint,
            **selected_metadata,
            "identification": {"status": "NOT_RUN", "reason": reason},
            "estimation": {"status": "SKIPPED", "reason": reason},
            "graph": graph_payload,
            "effect": None,
            "evidence_classification": "observational_analysis_not_an_executed_intervention",
            "limitations": [reason],
        }

    if "actionable" not in treatment_spec.roles or not treatment_spec.intervention_eligible:
        return unsupported(
            f"Treatment {payload.treatment!r} is not explicitly declared actionable and intervention-eligible."
        )
    if "outcome" not in outcome_spec.roles:
        return unsupported(f"Outcome {payload.outcome!r} is not explicitly declared with the outcome role.")
    if not treatment_spec.estimation_eligible or not outcome_spec.estimation_eligible:
        return unsupported("Both treatment and outcome must be explicitly marked estimation_eligible in DatasetSpec.")

    supported_types = {"continuous", "binary"}
    if treatment_spec.data_type not in supported_types:
        return unsupported(
            f"Treatment type {treatment_spec.data_type!r} is unsupported by the existing numeric estimator."
        )
    if outcome_spec.data_type not in supported_types:
        return unsupported(
            f"Outcome type {outcome_spec.data_type!r} is unsupported; only explicitly declared continuous and binary outcomes are supported."
        )
    if payload.treatment not in report.variables or payload.outcome not in report.variables:
        return unsupported("The selected treatment and outcome must both be present in the discovered graph.")
    if report.status != "SUCCESS":
        reason = report.reason or "Discovery did not produce a usable graph."
        return {
            "status": "DISCOVERY_INSUFFICIENT",
            "dataset_id": dataset_id,
            "investigation_id": payload.investigation_id,
            "specification_identifier": specification.identifier,
            "specification_version": specification.version,
            "dataset_fingerprint": fingerprint,
            **selected_metadata,
            "identification": {"status": "NOT_RUN", "reason": reason},
            "estimation": {"status": "SKIPPED", "reason": "Identification was not run because discovery was insufficient."},
            "graph": graph_payload,
            "effect": None,
            "evidence_classification": "observational_analysis_not_an_executed_intervention",
            "limitations": [reason],
        }

    if payload.target_value is not None:
        if treatment_spec.data_type == "binary":
            if payload.target_value not in (0, 1) or payload.baseline_value not in (0, 1):
                raise HTTPException(
                    status_code=422,
                    detail={"code": "binary_contrast_required", "message": "Binary treatments require target_value and baseline_value, each exactly 0 or 1."},
                )
        constraints = treatment_spec.validation
        for name, value in (("target_value", payload.target_value), ("baseline_value", payload.baseline_value)):
            if value is None or constraints is None:
                continue
            if constraints.minimum is not None and float(value) < constraints.minimum:
                raise HTTPException(status_code=422, detail={"code": "contrast_outside_declared_constraints", "message": f"{name} is below the DatasetSpec minimum {constraints.minimum}."})
            if constraints.maximum is not None and float(value) > constraints.maximum:
                raise HTTPException(status_code=422, detail={"code": "contrast_outside_declared_constraints", "message": f"{name} is above the DatasetSpec maximum {constraints.maximum}."})
            if constraints.allowed_values is not None and value not in constraints.allowed_values:
                raise HTTPException(status_code=422, detail={"code": "contrast_outside_declared_constraints", "message": f"{name} is not in the DatasetSpec allowed_values."})

    try:
        scm = SCMBuilder().fit(data, report, dataset_version=dataset_id)
        try:
            model_id = registry.register_scm(
                scm, dataset_id=dataset_id, report_id=payload.investigation_id
            )
        except ValueError as exc:
            if not str(exc).startswith("Duplicate model_id"):
                raise
            existing_scm = registry.get_scm(
                scm.model_id, dataset_id=dataset_id, report_id=payload.investigation_id
            )
            if existing_scm.to_dict() != scm.to_dict():
                raise
            model_id = scm.model_id

        identification = InterventionIdentifier().identify(
            scm, report, payload.treatment, payload.outcome
        )
        identification_id = registry.register_identification(
            identification,
            model_id=model_id,
            report_id=payload.investigation_id,
        )
    except (KeyError, TypeError, ValueError) as exc:
        logger.exception("Generic effect identification failed for dataset %s", dataset_id)
        raise HTTPException(
            status_code=422,
            detail={"code": "generic_identification_failed", "message": str(exc)},
        ) from exc

    identification_payload = identification.to_dict()
    estimate_payload: dict[str, Any]
    estimate_obj = None
    if identification.status != "IDENTIFIED":
        estimation_status = {
            "status": "SKIPPED",
            "reason": f"Identification returned {identification.status}; estimation was not run.",
        }
    elif payload.target_value is None:
        estimation_status = {
            "status": "NOT_REQUESTED",
            "reason": "Identification completed, but target_value was not supplied.",
        }
    elif treatment_spec.data_type == "binary" and payload.baseline_value is None:
        estimation_status = {
            "status": "SKIPPED",
            "reason": "Binary treatment estimation requires an explicit baseline_value of 0 or 1.",
        }
    else:
        try:
            estimate_obj = CausalEffectEstimator().estimate(
                data,
                identification,
                scm,
                target_value=float(payload.target_value),
                baseline_value=(float(payload.baseline_value) if payload.baseline_value is not None else None),
                single_regime_confirmed=payload.single_regime_confirmed,
                temporal_continuity_confirmed=payload.temporal_continuity_confirmed,
                discovery_report=report,
                treatment_type=treatment_spec.data_type,
                outcome_type=outcome_spec.data_type,
            )
            estimate_payload = estimate_obj.to_dict()
            estimate_payload["status"] = estimate_obj.status
            estimation_status = estimate_payload
        except (TypeError, ValueError) as exc:
            logger.info("Generic effect estimation validation abstained: %s", exc)
            estimation_status = {
                "status": "ABSTAINED",
                "reason": f"Estimator validation did not permit an estimate: {exc}",
                "estimated_effect": None,
            }

    if identification.status != "IDENTIFIED":
        overall_status = "IDENTIFICATION_NOT_SUPPORTED"
    elif estimate_obj is None and estimation_status["status"] == "NOT_REQUESTED":
        overall_status = "IDENTIFIED_ESTIMATION_NOT_REQUESTED"
    elif estimate_obj is not None and estimate_obj.status == "ESTIMATED":
        overall_status = "ESTIMATED"
    else:
        overall_status = "ESTIMATION_ABSTAINED"

    effect = None
    support_diagnostics: dict[str, Any] = {"status": "NOT_REACHED"}
    if estimate_obj is not None:
        support_diagnostics = {
            "status": "REPORTED" if estimate_obj.diagnostics else "NOT_REACHED",
            "diagnostics": dict(estimate_obj.diagnostics),
            "reasoning": list(estimate_obj.reasoning),
            "limitations": list(estimate_obj.limitations),
            "interpretation": "These are the estimator's returned diagnostics; no extra pass/fail conclusions are inferred here.",
        }
        if estimate_obj.status == "ESTIMATED":
            effect = {
                "estimated_effect": estimate_obj.estimated_effect,
                "estimated_target_mean": estimate_obj.estimated_target_mean,
                "estimated_baseline_mean": estimate_obj.estimated_baseline_mean,
                "ci_lower": estimate_obj.ci_lower,
                "ci_upper": estimate_obj.ci_upper,
                "outcome_unit": outcome_spec.unit,
                "effect_unit": (
                    "probability difference"
                    if outcome_spec.data_type == "binary"
                    else outcome_spec.unit
                ),
                "estimator_name": estimate_obj.estimator_name,
                "bootstrap_method": estimate_obj.bootstrap_method,
            }
    elif identification.status != "IDENTIFIED":
        estimation_status = {
            "status": "SKIPPED",
            "reason": f"Identification returned {identification.status}; estimation was not run.",
        }

    assumptions = list(identification.assumptions)
    limitations = list(scm.limitations)
    if estimate_obj is not None:
        assumptions.extend(item for item in estimate_obj.assumptions if item not in assumptions)
        limitations.extend(item for item in estimate_obj.limitations if item not in limitations)
    if treatment_spec.data_type == "binary" and payload.target_value is not None:
        limitations.append("Binary treatment contrasts are modeled numerically by the existing additive estimator; interpret only the declared 0/1 contrast.")

    return {
        "status": overall_status,
        "dataset_id": dataset_id,
        "investigation_id": payload.investigation_id,
        "specification_identifier": specification.identifier,
        "specification_version": specification.version,
        "dataset_fingerprint": fingerprint,
        **selected_metadata,
        "graph": graph_payload,
        "treatment_contrast": {
            "target_value": float(payload.target_value) if payload.target_value is not None else None,
            "baseline_value": (
                estimate_obj.baseline_value if estimate_obj is not None
                else (float(payload.baseline_value) if payload.baseline_value is not None else None)
            ),
            "treatment_unit": treatment_spec.unit,
        },
        "analysis_window": {"start_row": report_start, "end_row": report_end},
        "identification": identification_payload,
        "identification_id": identification_id,
        "estimation": estimation_status,
        "effect": effect,
        "adjustment_set": list(identification.adjustment_set or ()),
        "support_and_positivity": support_diagnostics,
        "assumptions": assumptions,
        "limitations": limitations,
        "evidence_classification": "observationally_estimated_effect_not_an_executed_intervention",
        "actual_intervention_executed": False,
        "identification_and_estimation_are_separate": True,
    }


@app.post("/api/datasets/{dataset_id}/interventions/simulate")
def simulate_generic_intervention(
    dataset_id: str,
    payload: GenericSimulationRequest,
    request: Request,
) -> dict[str, Any]:
    """Run a fitted-mechanism what-if simulation for a generic dataset."""
    registry: SessionRegistry = request.app.state.session_registry
    try:
        data = registry.get_dataset(dataset_id)
        specification = registry.get_dataset_specification(dataset_id)
        fingerprint = registry.get_dataset_fingerprint(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "unknown_dataset", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_dataset_id", "message": str(exc)}) from exc
    if specification is None:
        raise HTTPException(status_code=422, detail={"code": "dataset_specification_required", "message": "This dataset has no registered DatasetSpec."})

    try:
        report = registry.get_report(payload.investigation_id, dataset_id=dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "unknown_investigation", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "investigation_dataset_mismatch", "message": str(exc)}) from exc
    if (
        report.dataset_specification_identifier != specification.identifier
        or report.dataset_specification_version != specification.version
        or report.source_dataset_fingerprint != fingerprint
    ):
        raise HTTPException(
            status_code=409,
            detail={"code": "investigation_specification_mismatch", "message": "The investigation fingerprint or specification version does not match this dataset."},
        )

    report_start = report.window_start_row if report.window_start_row is not None else 0
    report_end = report.window_end_row if report.window_end_row is not None else len(data)
    if payload.start_row is not None and (payload.start_row, payload.end_row) != (report_start, report_end):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "incompatible_analysis_window",
                "message": "Simulation must use the exact row window used to discover the graph.",
                "discovery_window": {"start_row": report_start, "end_row": report_end},
            },
        )
    declared = specification.variable_map
    unknown = [name for name in (payload.treatment, payload.outcome) if name not in declared]
    if unknown:
        raise HTTPException(status_code=422, detail={"code": "undeclared_simulation_variable", "message": f"Variables are not declared in DatasetSpec: {unknown}."})
    treatment_spec = declared[payload.treatment]
    outcome_spec = declared[payload.outcome]
    if treatment_spec.data_type == "binary" and (
        payload.target_value not in (0, 1) or payload.baseline_value not in (0, 1)
    ):
        raise HTTPException(status_code=422, detail={"code": "binary_contrast_required", "message": "Binary treatment values must both be exactly 0 or 1."})
    for variable_spec, value, label in (
        (treatment_spec, float(payload.target_value), "target_value"),
        (treatment_spec, float(payload.baseline_value), "baseline_value"),
    ):
        constraints = variable_spec.validation
        if constraints is None:
            continue
        if constraints.minimum is not None and value < constraints.minimum:
            raise HTTPException(status_code=422, detail={"code": "value_outside_declared_constraints", "message": f"{label} is below the declared minimum {constraints.minimum}."})
        if constraints.maximum is not None and value > constraints.maximum:
            raise HTTPException(status_code=422, detail={"code": "value_outside_declared_constraints", "message": f"{label} is above the declared maximum {constraints.maximum}."})
        if constraints.allowed_values is not None and value not in constraints.allowed_values:
            raise HTTPException(status_code=422, detail={"code": "value_outside_declared_constraints", "message": f"{label} is not in the declared allowed_values."})

    simulation = FittedDAGSimulationProvider().simulate(
        data,
        report,
        specification,
        treatment=payload.treatment,
        outcome=payload.outcome,
        target_value=float(payload.target_value),
        baseline_value=float(payload.baseline_value),
        single_regime_confirmed=payload.single_regime_confirmed,
        temporal_continuity_confirmed=payload.temporal_continuity_confirmed,
        dataset_version=dataset_id,
    )
    model_id = None
    identification_id = None
    if simulation.partial_scm is not None:
        try:
            try:
                model_id = registry.register_scm(
                    simulation.partial_scm,
                    dataset_id=dataset_id,
                    report_id=payload.investigation_id,
                )
            except ValueError as exc:
                if not str(exc).startswith("Duplicate model_id"):
                    raise
                existing = registry.get_scm(
                    simulation.partial_scm.model_id,
                    dataset_id=dataset_id,
                    report_id=payload.investigation_id,
                )
                if existing.to_dict() != simulation.partial_scm.to_dict():
                    raise
                model_id = simulation.partial_scm.model_id
            if simulation.identification_result is not None:
                identification_id = registry.register_identification(
                    simulation.identification_result,
                    model_id=model_id,
                    report_id=payload.investigation_id,
                )
        except (KeyError, TypeError, ValueError) as exc:
            logger.exception("Could not retain generic simulation lineage")
            raise HTTPException(
                status_code=500,
                detail={"code": "simulation_lineage_failed", "message": "The model-based simulation artifacts could not be linked to the registered dataset."},
            ) from exc

    result = simulation.to_dict()
    result.update(
        {
            "dataset_id": dataset_id,
            "dataset_fingerprint": fingerprint,
            "investigation_id": payload.investigation_id,
            "specification_identifier": specification.identifier,
            "specification_version": specification.version,
            "model_id": model_id,
            "identification_id": identification_id,
            "treatment_metadata": {
                "display_name": treatment_spec.display_name,
                "data_type": treatment_spec.data_type,
                "unit": treatment_spec.unit,
            },
            "outcome_metadata": {
                "display_name": outcome_spec.display_name,
                "data_type": outcome_spec.data_type,
                "unit": outcome_spec.unit,
            },
            "treatment_unit": treatment_spec.unit,
            "outcome_unit": (
                "probability" if outcome_spec.data_type == "binary" else outcome_spec.unit
            ),
            "estimated_difference_unit": (
                "probability difference" if outcome_spec.data_type == "binary" else outcome_spec.unit
            ),
            "analysis_window": {"start_row": report_start, "end_row": report_end},
            "evidence_classification": "model_based_observational_simulation_not_an_executed_intervention",
        }
    )
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        logger.exception("Generic simulation report was not strict-JSON serializable")
        raise HTTPException(status_code=500, detail={"code": "simulation_serialization_failed", "message": "The simulation report could not be serialized safely."}) from exc
    return result


@app.post("/api/datasets/{dataset_id}/interventions/recommend")
def recommend_generic_intervention(
    dataset_id: str,
    payload: GenericRecommendationRequest,
    request: Request,
) -> dict[str, Any]:
    """Rank only explicitly supplied candidates using the generic simulation provider."""
    registry: SessionRegistry = request.app.state.session_registry
    try:
        data = registry.get_dataset(dataset_id)
        specification = registry.get_dataset_specification(dataset_id)
        fingerprint = registry.get_dataset_fingerprint(dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "unknown_dataset", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail={"code": "invalid_dataset_id", "message": str(exc)}) from exc
    if specification is None:
        raise HTTPException(status_code=422, detail={"code": "dataset_specification_required", "message": "This dataset has no registered DatasetSpec."})
    try:
        report = registry.get_report(payload.investigation_id, dataset_id=dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail={"code": "unknown_investigation", "message": str(exc)}) from exc
    except ValueError as exc:
        raise HTTPException(status_code=409, detail={"code": "investigation_dataset_mismatch", "message": str(exc)}) from exc
    if (
        report.dataset_specification_identifier != specification.identifier
        or report.dataset_specification_version != specification.version
        or report.source_dataset_fingerprint != fingerprint
    ):
        raise HTTPException(
            status_code=409,
            detail={"code": "investigation_specification_mismatch", "message": "The investigation fingerprint or specification version does not match this dataset."},
        )

    report_start = report.window_start_row if report.window_start_row is not None else 0
    report_end = report.window_end_row if report.window_end_row is not None else len(data)
    if payload.start_row is not None and (payload.start_row, payload.end_row) != (report_start, report_end):
        raise HTTPException(
            status_code=409,
            detail={
                "code": "incompatible_analysis_window",
                "message": "Recommendation must use the exact row window used to discover the graph.",
                "discovery_window": {"start_row": report_start, "end_row": report_end},
            },
        )
    declared = specification.variable_map
    unknown = [name for name in (payload.treatment, payload.outcome) if name not in declared]
    if unknown:
        raise HTTPException(status_code=422, detail={"code": "undeclared_recommendation_variable", "message": f"Variables are not declared in DatasetSpec: {unknown}."})
    treatment_spec = declared[payload.treatment]
    if "actionable" not in treatment_spec.roles or not treatment_spec.intervention_eligible:
        raise HTTPException(status_code=422, detail={"code": "treatment_not_actionable", "message": "Treatment must be explicitly declared actionable and intervention-eligible."})
    if treatment_spec.data_type == "binary":
        if float(payload.baseline_value) not in (0.0, 1.0) or any(float(value) not in (0.0, 1.0) for value in payload.candidate_values):
            raise HTTPException(status_code=422, detail={"code": "invalid_binary_candidate", "message": "Binary treatment candidates and baseline must each be exactly 0 or 1; interpolation is not allowed."})
    value_constraints = treatment_spec.validation
    values_to_check = [("baseline_value", float(payload.baseline_value))] + [
        (f"candidate_values[{index}]", float(value))
        for index, value in enumerate(payload.candidate_values)
    ]
    if value_constraints is not None:
        for label, value in values_to_check:
            if value_constraints.minimum is not None and value < value_constraints.minimum:
                raise HTTPException(status_code=422, detail={"code": "candidate_outside_declared_constraints", "message": f"{label} is below the declared minimum {value_constraints.minimum}."})
            if value_constraints.maximum is not None and value > value_constraints.maximum:
                raise HTTPException(status_code=422, detail={"code": "candidate_outside_declared_constraints", "message": f"{label} is above the declared maximum {value_constraints.maximum}."})
            if value_constraints.allowed_values is not None and value not in value_constraints.allowed_values:
                raise HTTPException(status_code=422, detail={"code": "candidate_outside_declared_constraints", "message": f"{label} is not in the declared allowed_values."})

    recommendation = FittedDAGRecommendationProvider().recommend(
        data,
        report,
        specification,
        dataset_id=dataset_id,
        investigation_id=payload.investigation_id,
        treatment=payload.treatment,
        outcome=payload.outcome,
        baseline_value=float(payload.baseline_value),
        candidate_values=tuple(float(value) for value in payload.candidate_values),
        goal=payload.goal,
        outcome_threshold=float(payload.outcome_threshold),
        start_row=report_start,
        end_row=report_end,
        single_regime_confirmed=payload.single_regime_confirmed,
        temporal_continuity_confirmed=payload.temporal_continuity_confirmed,
    )
    model_id = None
    identification_id = None
    artifact = next(
        (
            item for item in recommendation.simulation_artifacts
            if item.partial_scm is not None and item.identification_result is not None
        ),
        None,
    )
    if artifact is not None:
        try:
            try:
                model_id = registry.register_scm(
                    artifact.partial_scm,
                    dataset_id=dataset_id,
                    report_id=payload.investigation_id,
                )
            except ValueError as exc:
                if not str(exc).startswith("Duplicate model_id"):
                    raise
                existing = registry.get_scm(
                    artifact.partial_scm.model_id,
                    dataset_id=dataset_id,
                    report_id=payload.investigation_id,
                )
                if existing.to_dict() != artifact.partial_scm.to_dict():
                    raise
                model_id = artifact.partial_scm.model_id
            identification_id = registry.register_identification(
                artifact.identification_result,
                model_id=model_id,
                report_id=payload.investigation_id,
            )
        except (KeyError, TypeError, ValueError) as exc:
            logger.exception("Could not retain generic recommendation lineage")
            raise HTTPException(status_code=500, detail={"code": "recommendation_lineage_failed", "message": "The recommendation artifacts could not be linked to the registered dataset."}) from exc

    result = recommendation.to_dict()
    result.update(
        {
            "dataset_id": dataset_id,
            "dataset_fingerprint": fingerprint,
            "investigation_id": payload.investigation_id,
            "specification_identifier": specification.identifier,
            "specification_version": specification.version,
            "model_id": model_id,
            "identification_id": identification_id,
            "treatment_metadata": {
                "display_name": treatment_spec.display_name,
                "data_type": treatment_spec.data_type,
                "unit": treatment_spec.unit,
            },
            "outcome_metadata": {
                "display_name": declared[payload.outcome].display_name,
                "data_type": declared[payload.outcome].data_type,
                "unit": declared[payload.outcome].unit,
            },
            "treatment_unit": treatment_spec.unit,
            "outcome_unit": "probability" if declared[payload.outcome].data_type == "binary" else declared[payload.outcome].unit,
        }
    )
    try:
        json.dumps(result, allow_nan=False)
    except (TypeError, ValueError) as exc:
        logger.exception("Generic recommendation report was not strict-JSON serializable")
        raise HTTPException(status_code=500, detail={"code": "recommendation_serialization_failed", "message": "The recommendation report could not be serialized safely."}) from exc
    return result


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
                detail="Required precomputed evidence is missing or unavailable.",
            )
        try:
            with path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(f"Invalid JSON constant {value}.")))
            json.dumps(payload, allow_nan=False)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
            logger.exception("Could not read precomputed evidence category %s", category)
            raise HTTPException(
                status_code=503,
                detail="Precomputed evidence is invalid and cannot be served.",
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
        logger.exception("Precomputed evidence response could not be serialized safely")
        raise HTTPException(status_code=503, detail="Precomputed evidence cannot be served safely.") from exc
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
        dataset_id = registry.register_dataset(
            data, specification=FACTORY_DATASET_SPECIFICATION
        )
        registry.register_simulator_scenario(dataset_id, configuration=config.to_dict(), seed=actual_seed, n_observations=len(data))
    except (TypeError, ValueError, RuntimeError) as exc:
        logger.exception("Unable to generate factory demo telemetry")
        raise HTTPException(status_code=500, detail="Factory demo telemetry could not be generated.") from exc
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
        logger.exception("Investigation report could not be serialized safely")
        raise HTTPException(
            status_code=500,
            detail="Investigation report could not be serialized safely.",
        ) from exc

    return Response(content=serialized_report, media_type="application/json")


if (_FRONTEND_DIST / "index.html").is_file():
    app.mount("/assets", StaticFiles(directory=_FRONTEND_DIST / "assets"), name="frontend-assets")

    @app.get("/{frontend_path:path}", include_in_schema=False)
    def frontend_app(frontend_path: str) -> FileResponse:
        """Serve the built single-page app after API routes have been registered."""
        candidate = (_FRONTEND_DIST / frontend_path).resolve()
        try:
            candidate.relative_to(_FRONTEND_DIST.resolve())
        except ValueError as exc:
            raise HTTPException(status_code=404, detail="Not found.") from exc
        if candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(_FRONTEND_DIST / "index.html")
