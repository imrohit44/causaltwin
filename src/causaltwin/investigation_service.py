"""Cross-store orchestration for persisted CausalTwin investigations.

This service validates lineage and records workflow references. Discovery,
identification, estimation, and prediction remain in their existing components.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Mapping
import uuid

from causaltwin._fingerprints import compute_dataset_fingerprint
from causaltwin.engineer_graph_store import EngineerGraphStore, EngineerGraphStoreError
from causaltwin.engineer_graph_validation import validate_registered_engineer_dag
from causaltwin.investigation import (
    EngineerDeclaredGraphReference,
    GraphReference,
    Investigation,
    InvestigationEvent,
    ObservationalGraphReference,
    VariableMapping,
)
from causaltwin.investigation_store import (
    DuplicateInvestigationEventError,
    InvestigationRevisionError,
    InvestigationStore,
    InvestigationStoreError,
)
from causaltwin.mcp.session import SessionRegistry
from causaltwin.simulation.conditional_prediction import ConditionalPredictionReport
from causaltwin.simulation.generic import ModelBasedSimulationReport
from causaltwin.observational_run_store import (
    DuplicateObservationalSimulationRunError,
    ObservationalSimulationRun,
    ObservationalSimulationRunStore,
    ObservationalSimulationRunStoreError,
    new_observational_run_id,
    observational_graph_fingerprint,
    observational_report_fingerprint,
)
from causaltwin.prediction_run_store import (
    ConditionalPredictionRun,
    DuplicatePredictionRunError,
    PredictionRunStore,
    PredictionRunStoreError,
)
from causaltwin.snapshot_store import SQLiteGraphSnapshotStore, SnapshotStoreError
from causaltwin.specification import DatasetSpecification


class InvestigationServiceError(RuntimeError):
    """A required workflow dependency could not be used safely."""


class InvestigationNotFoundError(KeyError):
    """An investigation or referenced dataset could not be found."""


class InvestigationSpecificationError(ValueError):
    """A registered dataset is missing a required specification."""


class InvestigationLineageError(ValueError):
    """A dataset, specification, graph, or analysis reference has stale lineage."""


class InvestigationReferenceError(ValueError):
    """A referenced graph or analysis artifact is unknown or incompatible."""


class InvestigationStateConflictError(InvestigationReferenceError):
    """A requested confirmation or reference conflicts with workflow state."""


@dataclass(frozen=True)
class PredictionRunRecordingResult:
    """Outcome of storing a report and linking it to investigation history."""

    status: str
    run: ConditionalPredictionRun
    event: InvestigationEvent | None
    reconciliation_required: bool
    message: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"RECORDED", "PARTIAL_FAILURE"}:
            raise ValueError("status must be RECORDED or PARTIAL_FAILURE.")
        if (self.status == "RECORDED") != (self.event is not None):
            raise ValueError("event presence must agree with recording status.")
        if self.reconciliation_required != (self.status == "PARTIAL_FAILURE"):
            raise ValueError("reconciliation_required must agree with recording status.")


@dataclass(frozen=True)
class ObservationalSimulationRecordingResult:
    """Outcome of persisting an observational run and linking its history event."""

    status: str
    run: ObservationalSimulationRun
    event: InvestigationEvent | None
    reconciliation_required: bool
    message: str | None = None

    def __post_init__(self) -> None:
        if self.status not in {"RECORDED", "PARTIAL_FAILURE"}:
            raise ValueError("status must be RECORDED or PARTIAL_FAILURE.")
        if (self.status == "RECORDED") != (self.event is not None):
            raise ValueError("event presence must agree with recording status.")
        if self.reconciliation_required != (self.status == "PARTIAL_FAILURE"):
            raise ValueError("reconciliation_required must agree with recording status.")


class InvestigationOrchestrator:
    """Coordinate durable investigation state with the existing registries.

    There are intentionally no cross-store transactions. The service resolves
    and validates external records immediately before recording references.
    Referenced stores are append-only in normal operation; any later use must
    repeat lineage validation because SQLite databases are not transactionally
    coupled to the investigation database. If an out-of-band deletion or
    corruption occurs after validation but before an investigation write, the
    stores cannot provide atomic rollback across databases: the event write is
    atomic in the investigation store, but a committed reference can later be
    unresolved. Every later operation that consumes that reference must resolve
    and validate it again; the historical event is retained and never rewritten.
    """

    def __init__(
        self,
        registry: SessionRegistry,
        investigation_store: InvestigationStore,
        engineer_graph_store: EngineerGraphStore,
        *,
        snapshot_store: SQLiteGraphSnapshotStore | None = None,
        prediction_run_store: PredictionRunStore | None = None,
        observational_run_store: ObservationalSimulationRunStore | None = None,
    ) -> None:
        if not isinstance(registry, SessionRegistry):
            raise TypeError("registry must be a SessionRegistry.")
        if not isinstance(investigation_store, InvestigationStore):
            raise TypeError("investigation_store must be an InvestigationStore.")
        if not isinstance(engineer_graph_store, EngineerGraphStore):
            raise TypeError("engineer_graph_store must be an EngineerGraphStore.")
        if snapshot_store is not None and not isinstance(snapshot_store, SQLiteGraphSnapshotStore):
            raise TypeError("snapshot_store must be a SQLiteGraphSnapshotStore or None.")
        if prediction_run_store is not None and not isinstance(prediction_run_store, PredictionRunStore):
            raise TypeError("prediction_run_store must be a PredictionRunStore or None.")
        if observational_run_store is not None and not isinstance(observational_run_store, ObservationalSimulationRunStore):
            raise TypeError("observational_run_store must be an ObservationalSimulationRunStore or None.")
        self.registry = registry
        self.investigation_store = investigation_store
        self.engineer_graph_store = engineer_graph_store
        self.snapshot_store = snapshot_store
        self.prediction_run_store = prediction_run_store
        self.observational_run_store = observational_run_store

    @staticmethod
    def _now(value: datetime | None) -> datetime:
        result = value or datetime.now(timezone.utc)
        if not isinstance(result, datetime) or result.utcoffset() is None:
            raise ValueError("now must be a timezone-aware datetime.")
        return result.astimezone(timezone.utc)

    @staticmethod
    def _event_id(value: str | None) -> str:
        return value or f"event_{uuid.uuid4().hex}"

    def _resolve_dataset(self, dataset_id: str) -> tuple[Any, DatasetSpecification, str]:
        try:
            data = self.registry.get_dataset(dataset_id)
            specification = self.registry.get_dataset_specification(dataset_id)
            registered_fingerprint = self.registry.get_dataset_fingerprint(dataset_id)
        except KeyError as exc:
            raise InvestigationNotFoundError(f"Unknown registered dataset {dataset_id!r}.") from exc
        except Exception as exc:
            raise InvestigationServiceError("Registered dataset state could not be loaded safely.") from exc
        if specification is None:
            raise InvestigationSpecificationError("An Investigation requires a registered DatasetSpecification.")
        try:
            recomputed = compute_dataset_fingerprint(data)
        except Exception as exc:
            raise InvestigationServiceError("Registered dataset contents could not be fingerprinted safely.") from exc
        if recomputed != registered_fingerprint:
            raise InvestigationLineageError("Registered dataset contents do not match the registry fingerprint.")
        return data, specification, registered_fingerprint

    def _get_current(self, investigation_id: str) -> Investigation:
        investigation = self.investigation_store.get(investigation_id)
        if investigation is None:
            raise InvestigationNotFoundError(f"Unknown investigation {investigation_id!r}.")
        _, specification, fingerprint = self._resolve_dataset(investigation.dataset_id)
        self._require_investigation_lineage(investigation, specification, fingerprint)
        return investigation

    @staticmethod
    def _require_investigation_lineage(
        investigation: Investigation, specification: DatasetSpecification, fingerprint: str
    ) -> None:
        if (
            investigation.dataset_fingerprint != fingerprint
            or investigation.specification_id != specification.identifier
            or investigation.specification_version != specification.version
        ):
            raise InvestigationLineageError("Investigation lineage no longer matches its registered dataset.")

    def _event(
        self,
        investigation: Investigation,
        event_type: str,
        *,
        actor: str,
        source: str,
        payload: Mapping[str, Any],
        provenance: Mapping[str, Any] | None,
        timestamp: datetime,
        event_id: str | None,
    ) -> InvestigationEvent:
        return InvestigationEvent(
            event_id=self._event_id(event_id),
            investigation_id=investigation.investigation_id,
            revision=investigation.revision,
            event_type=event_type,  # type: ignore[arg-type]
            timestamp=timestamp,
            actor=actor,
            source=source,
            payload=payload,
            provenance=provenance or {},
        )

    def _revise(
        self,
        investigation: Investigation,
        *,
        event_type: str,
        actor: str,
        source: str,
        payload: Mapping[str, Any],
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
        event_id: str | None = None,
        **changes: Any,
    ) -> Investigation:
        timestamp = self._now(now)
        updated = Investigation(
            **{
                **investigation.__dict__,
                **changes,
                "revision": investigation.revision + 1,
                "updated_at": timestamp,
            }
        )
        event = self._event(
            updated,
            event_type,
            actor=actor,
            source=source,
            payload=payload,
            provenance=provenance,
            timestamp=timestamp,
            event_id=event_id,
        )
        self.investigation_store.update(updated, event)
        return updated

    def create(
        self,
        dataset_id: str,
        problem_statement: str,
        *,
        investigation_id: str,
        actor: str,
        source: str,
        assumptions: tuple[str, ...] = (),
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
    ) -> Investigation:
        """Create revision 1 bound to the exact registered dataset lineage."""
        _, specification, fingerprint = self._resolve_dataset(dataset_id)
        timestamp = self._now(now)
        investigation = Investigation(
            investigation_id=investigation_id,
            revision=1,
            problem_statement=problem_statement,
            dataset_id=dataset_id,
            dataset_fingerprint=fingerprint,
            specification_id=specification.identifier,
            specification_version=specification.version,
            confirmed_outcome_variable=None,
            confirmed_objective=None,
            variable_mappings=(),
            selected_graph=None,
            status="DRAFT",
            created_at=timestamp,
            updated_at=timestamp,
            provenance={**dict(provenance or {}), "actor": actor, "source": source},
            assumptions=assumptions,
        )
        self.investigation_store.create(investigation, actor=actor, source=source)
        return investigation

    def get(self, investigation_id: str) -> Investigation | None:
        return self.investigation_store.get(investigation_id)

    def get_history(self, investigation_id: str) -> tuple[InvestigationEvent, ...]:
        return self.investigation_store.get_history(investigation_id)

    def record_problem_interpretation(
        self,
        investigation_id: str,
        interpretation: str,
        *,
        actor: str,
        source: str,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
        event_id: str | None = None,
    ) -> InvestigationEvent:
        """Store an interpretation suggestion without changing confirmed state."""
        if not isinstance(interpretation, str) or not interpretation.strip():
            raise ValueError("interpretation must be a non-empty suggestion.")
        investigation = self._get_current(investigation_id)
        timestamp = self._now(now)
        event = self._event(
            investigation,
            "PROBLEM_INTERPRETATION_SUGGESTED",
            actor=actor,
            source=source,
            payload={"suggestion": interpretation, "confirmed": False},
            provenance=provenance,
            timestamp=timestamp,
            event_id=event_id,
        )
        self.investigation_store.append_event(event)
        return event

    def record_outcome(
        self,
        investigation_id: str,
        outcome_variable: str,
        *,
        confirmed: bool,
        actor: str,
        source: str,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
        event_id: str | None = None,
    ) -> Investigation | InvestigationEvent:
        if not isinstance(outcome_variable, str) or not outcome_variable.strip():
            raise ValueError("outcome_variable must be a non-empty declared identifier.")
        investigation = self._get_current(investigation_id)
        data, specification, fingerprint = self._resolve_dataset(investigation.dataset_id)
        self._require_investigation_lineage(investigation, specification, fingerprint)
        variable = specification.variable_map.get(outcome_variable)
        if variable is None or outcome_variable not in data.columns:
            raise InvestigationReferenceError("Outcome suggestion must reference a declared variable present in the dataset.")
        if not confirmed:
            timestamp = self._now(now)
            event = self._event(
                investigation,
                "OUTCOME_SUGGESTED",
                actor=actor,
                source=source,
                payload={"outcome_variable": outcome_variable, "confirmed": False},
                provenance=provenance,
                timestamp=timestamp,
                event_id=event_id,
            )
            self.investigation_store.append_event(event)
            return event
        if "outcome" not in variable.roles or "observed" not in variable.roles:
            raise InvestigationReferenceError("A confirmed outcome must be declared as an observed outcome in DatasetSpecification.")
        event_type = "OUTCOME_CONFIRMED" if investigation.confirmed_outcome_variable is None else "OUTCOME_CHANGED"
        return self._revise(
            investigation,
            event_type=event_type,
            actor=actor,
            source=source,
            payload={"outcome_variable": outcome_variable, "confirmed": True},
            provenance=provenance,
            now=now,
            event_id=event_id,
            confirmed_outcome_variable=outcome_variable,
        )

    def confirm_outcome_suggestion(
        self,
        investigation_id: str,
        outcome_variable: str,
        suggestion_event_id: str,
        *,
        actor: str,
        source: str,
        confirmed_at: datetime,
        received_at: datetime | None = None,
    ) -> Investigation:
        self._require_matching_suggestion(
            investigation_id, suggestion_event_id, "OUTCOME_SUGGESTED",
            lambda payload: payload.get("confirmed") is False and payload.get("outcome_variable") == outcome_variable,
        )
        return self.record_outcome(
            investigation_id, outcome_variable, confirmed=True, actor=actor, source=source,
            now=confirmed_at,
            provenance={"suggestion_event_id": suggestion_event_id,
                        "server_received_at": self._now(received_at).isoformat() if received_at else datetime.now(timezone.utc).isoformat()},
        )

    def record_objective(
        self,
        investigation_id: str,
        objective: str,
        *,
        confirmed: bool,
        actor: str,
        source: str,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
        event_id: str | None = None,
    ) -> Investigation | InvestigationEvent:
        if not isinstance(objective, str) or not objective.strip():
            raise ValueError("objective must be a non-empty value.")
        investigation = self._get_current(investigation_id)
        if not confirmed:
            timestamp = self._now(now)
            event = self._event(
                investigation,
                "OBJECTIVE_SUGGESTED",
                actor=actor,
                source=source,
                payload={"objective_suggestion": objective, "confirmed": False},
                provenance=provenance,
                timestamp=timestamp,
                event_id=event_id,
            )
            self.investigation_store.append_event(event)
            return event
        event_type = "OBJECTIVE_CONFIRMED" if investigation.confirmed_objective is None else "OBJECTIVE_CHANGED"
        return self._revise(
            investigation,
            event_type=event_type,
            actor=actor,
            source=source,
            payload={"objective": objective, "confirmed": True},
            provenance=provenance,
            now=now,
            event_id=event_id,
            confirmed_objective=objective,
        )

    def confirm_objective_suggestion(
        self,
        investigation_id: str,
        objective: str,
        suggestion_event_id: str,
        *,
        actor: str,
        source: str,
        confirmed_at: datetime,
        received_at: datetime | None = None,
    ) -> Investigation:
        self._require_matching_suggestion(
            investigation_id, suggestion_event_id, "OBJECTIVE_SUGGESTED",
            lambda payload: payload.get("confirmed") is False and payload.get("objective_suggestion") == objective,
        )
        return self.record_objective(
            investigation_id, objective, confirmed=True, actor=actor, source=source,
            now=confirmed_at,
            provenance={"suggestion_event_id": suggestion_event_id,
                        "server_received_at": self._now(received_at).isoformat() if received_at else datetime.now(timezone.utc).isoformat()},
        )

    def _require_matching_suggestion(
        self,
        investigation_id: str,
        suggestion_event_id: str,
        event_type: str,
        matches: Any,
    ) -> InvestigationEvent:
        investigation = self._get_current(investigation_id)
        try:
            history = self.investigation_store.get_history(investigation_id)
        except KeyError as exc:
            raise InvestigationNotFoundError(f"Unknown investigation {investigation_id!r}.") from exc
        matched: InvestigationEvent | None = None
        for event in history:
            if (
                event.event_id == suggestion_event_id
                and event.investigation_id == investigation.investigation_id
                and event.event_type == event_type
                and matches(event.payload)
            ):
                matched = event
                break
        if matched is not None:
            already_consumed = any(
                event.provenance.get("suggestion_event_id") == suggestion_event_id
                for event in history
            )
            if not already_consumed:
                return matched
        raise InvestigationStateConflictError("The suggestion event does not match this investigation and value.")

    def confirm_variable_mapping_suggestion(
        self,
        investigation_id: str,
        source_column: str,
        variable_id: str,
        suggestion_event_id: str,
        *,
        actor: str,
        source: str,
        confirmed_at: datetime,
        received_at: datetime | None = None,
    ) -> Investigation:
        def matches(payload: Mapping[str, Any]) -> bool:
            mapping = payload.get("mapping")
            return (
                isinstance(mapping, Mapping)
                and mapping.get("source_column") == source_column
                and mapping.get("variable_id") == variable_id
                and mapping.get("status") == "SUGGESTED"
            )

        self._require_matching_suggestion(
            investigation_id, suggestion_event_id, "VARIABLE_MAPPING_SUGGESTED", matches
        )
        investigation = self._get_current(investigation_id)
        has_suggestion = any(
            mapping.source_column == source_column
            and mapping.variable_id == variable_id
            and mapping.status == "SUGGESTED"
            for mapping in investigation.variable_mappings
        )
        if not has_suggestion:
            raise InvestigationStateConflictError("The matching mapping suggestion is no longer pending confirmation.")
        return self.record_variable_mapping(
            investigation_id, source_column, variable_id, confirmed=True, actor=actor, source=source,
            now=confirmed_at,
            provenance={"suggestion_event_id": suggestion_event_id,
                        "server_received_at": self._now(received_at).isoformat() if received_at else datetime.now(timezone.utc).isoformat()},
        )

    def record_variable_mapping(
        self,
        investigation_id: str,
        source_column: str,
        variable_id: str,
        *,
        confirmed: bool,
        actor: str,
        source: str,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
        event_id: str | None = None,
    ) -> Investigation:
        if not isinstance(source_column, str) or not source_column.strip():
            raise ValueError("source_column must be a non-empty column name.")
        if not isinstance(variable_id, str) or not variable_id.strip():
            raise ValueError("variable_id must be a non-empty declared identifier.")
        investigation = self._get_current(investigation_id)
        data, specification, fingerprint = self._resolve_dataset(investigation.dataset_id)
        self._require_investigation_lineage(investigation, specification, fingerprint)
        if variable_id not in specification.variable_map:
            raise InvestigationReferenceError("Mapping target is not declared in DatasetSpecification.")
        if source_column not in data.columns:
            raise InvestigationReferenceError("Mapping source column is not present in the registered dataset.")
        timestamp = self._now(now)
        status = "CONFIRMED" if confirmed else "SUGGESTED"
        mapping = VariableMapping(
            source_column=source_column,
            variable_id=variable_id,
            status=status,
            provenance={**dict(provenance or {}), "actor": actor, "source": source},
            confirmed_by=actor if confirmed else None,
            confirmed_at=timestamp if confirmed else None,
        )
        mappings = list(investigation.variable_mappings)
        if confirmed:
            # A confirmation supersedes the matching suggestion; it does not
            # silently rewrite a different confirmed mapping.
            mappings = [
                item for item in mappings
                if not (item.source_column == source_column and item.variable_id == variable_id and item.status == "SUGGESTED")
            ]
        mappings.append(mapping)
        return self._revise(
            investigation,
            event_type="VARIABLE_MAPPING_CONFIRMED" if confirmed else "VARIABLE_MAPPING_SUGGESTED",
            actor=actor,
            source=source,
            payload={"mapping": mapping.to_dict()},
            provenance=provenance,
            now=timestamp,
            event_id=event_id,
            variable_mappings=tuple(mappings),
        )

    def _validate_graph_reference(self, investigation: Investigation, reference: GraphReference) -> None:
        _, specification, fingerprint = self._resolve_dataset(investigation.dataset_id)
        self._require_investigation_lineage(investigation, specification, fingerprint)
        if (
            reference.dataset_id != investigation.dataset_id
            or reference.dataset_fingerprint != fingerprint
            or reference.specification_id != specification.identifier
            or reference.specification_version != specification.version
        ):
            raise InvestigationLineageError("Graph reference does not match the investigation's current dataset lineage.")

        if isinstance(reference, EngineerDeclaredGraphReference):
            try:
                graph = self.engineer_graph_store.get(reference.graph_id)
            except EngineerGraphStoreError as exc:
                raise InvestigationServiceError("Engineer-declared graph storage is unavailable or corrupt.") from exc
            if graph is None:
                raise InvestigationReferenceError("Engineer-declared graph was not found.")
            if (
                graph.dataset_id != reference.dataset_id
                or graph.dataset_fingerprint != reference.dataset_fingerprint
                or graph.specification_identifier != reference.specification_id
                or graph.specification_version != reference.specification_version
                or graph.version != reference.graph_version
                or graph.fingerprint != reference.graph_fingerprint
            ):
                raise InvestigationLineageError("Stored engineer graph identity or lineage differs from the requested reference.")
            compatibility = validate_registered_engineer_dag(graph, self.registry)
            if not compatibility.compatible:
                raise InvestigationLineageError("Engineer graph is incompatible with the current registered dataset.")
            return

        if reference.snapshot_id is not None:
            if self.snapshot_store is None:
                raise InvestigationReferenceError("Snapshot reference cannot be resolved without the snapshot store.")
            try:
                snapshot = self.snapshot_store.get(reference.dataset_id, reference.snapshot_id)
            except SnapshotStoreError as exc:
                raise InvestigationServiceError("Discovered graph snapshot storage is unavailable or corrupt.") from exc
            if snapshot is None:
                raise InvestigationReferenceError("Discovered graph snapshot was not found.")
            if (
                snapshot.get("status") != "SUCCESS"
                or not isinstance(snapshot.get("graph"), Mapping)
                or not isinstance(snapshot.get("discovery_report"), Mapping)
                or snapshot.get("dataset_fingerprint") != reference.dataset_fingerprint
                or snapshot.get("specification_identifier") != reference.specification_id
                or snapshot.get("specification_version") != reference.specification_version
                or snapshot.get("report_reference") != reference.report_id
            ):
                raise InvestigationLineageError("Discovered snapshot does not match the requested report and dataset lineage.")
            return

        try:
            report = self.registry.get_report(reference.report_id, dataset_id=reference.dataset_id)
        except KeyError as exc:
            raise InvestigationReferenceError("Observational discovery report was not found.") from exc
        except ValueError as exc:
            raise InvestigationLineageError("Observational discovery report belongs to a different dataset.") from exc
        if (
            report.source_dataset_fingerprint != reference.dataset_fingerprint
            or report.dataset_specification_identifier != reference.specification_id
            or report.dataset_specification_version != reference.specification_version
        ):
            raise InvestigationLineageError("Discovery report provenance does not match the investigation dataset.")
        if report.status != "SUCCESS":
            raise InvestigationReferenceError("An observational graph reference must identify a successful discovery report.")

    def attach_graph(
        self,
        investigation_id: str,
        reference: GraphReference,
        *,
        actor: str,
        source: str,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
        event_id: str | None = None,
    ) -> Investigation:
        investigation = self._get_current(investigation_id)
        if not isinstance(reference, (ObservationalGraphReference, EngineerDeclaredGraphReference)):
            raise TypeError("reference must be an observational or engineer-declared graph reference.")
        self._validate_graph_reference(investigation, reference)
        replacing = investigation.selected_graph is not None
        return self._revise(
            investigation,
            event_type="GRAPH_REPLACED" if replacing else "GRAPH_SELECTED",
            actor=actor,
            source=source,
            payload={
                "graph_reference": reference.to_dict(),
                "reference_lineage_validation": "PASSED",
                "causal_truth_validated": False,
            },
            provenance=provenance,
            now=now,
            event_id=event_id,
            selected_graph=reference,
            status="ACTIVE",
        )

    def attach_graph_by_id(
        self,
        investigation_id: str,
        *,
        kind: str,
        actor: str,
        source: str,
        graph_id: str | None = None,
        report_id: str | None = None,
        snapshot_id: str | None = None,
        now: datetime | None = None,
    ) -> Investigation:
        """Resolve identifiers server-side, then attach a lineage-bound reference."""
        investigation = self._get_current(investigation_id)
        _, specification, fingerprint = self._resolve_dataset(investigation.dataset_id)
        if kind == "ENGINEER_DECLARED":
            if not graph_id or report_id is not None or snapshot_id is not None:
                raise InvestigationReferenceError("Engineer graph attachment requires only graph_id.")
            try:
                graph = self.engineer_graph_store.get(graph_id)
            except EngineerGraphStoreError as exc:
                raise InvestigationServiceError("Engineer graph storage is unavailable or corrupt.") from exc
            if graph is None:
                raise InvestigationNotFoundError(f"Unknown engineer-declared graph {graph_id!r}.")
            reference: GraphReference = EngineerDeclaredGraphReference(
                dataset_id=graph.dataset_id,
                dataset_fingerprint=graph.dataset_fingerprint,
                specification_id=graph.specification_identifier,
                specification_version=graph.specification_version,
                graph_id=graph.graph_id,
                graph_version=graph.version,
                graph_fingerprint=graph.fingerprint,
            )
        elif kind == "OBSERVATIONAL_DISCOVERY":
            if graph_id is not None or (report_id is None and snapshot_id is None):
                raise InvestigationReferenceError("Observational attachment requires report_id or snapshot_id.")
            snapshot = None
            if snapshot_id is not None:
                if self.snapshot_store is None:
                    raise InvestigationReferenceError("Snapshot references are unavailable without the snapshot store.")
                try:
                    snapshot = self.snapshot_store.get(investigation.dataset_id, snapshot_id)
                except SnapshotStoreError as exc:
                    raise InvestigationServiceError("Graph snapshot storage is unavailable or corrupt.") from exc
                if snapshot is None:
                    raise InvestigationNotFoundError(f"Unknown graph snapshot {snapshot_id!r}.")
                stored_report_id = snapshot.get("report_reference")
                if report_id is not None and report_id != stored_report_id:
                    raise InvestigationLineageError("Snapshot and report identifiers do not match.")
                report_id = stored_report_id
                if not isinstance(report_id, str) or not report_id:
                    raise InvestigationReferenceError("Snapshot has no successful discovery report reference.")
                dataset_id = snapshot.get("dataset_id")
                dataset_fingerprint = snapshot.get("dataset_fingerprint")
                specification_id = snapshot.get("specification_identifier")
                specification_version = snapshot.get("specification_version")
            else:
                try:
                    self.registry.get_report(report_id, dataset_id=investigation.dataset_id)
                except KeyError as exc:
                    raise InvestigationNotFoundError(f"Unknown discovery report {report_id!r}.") from exc
                except ValueError as exc:
                    raise InvestigationLineageError("Discovery report belongs to another dataset.") from exc
                dataset_id, dataset_fingerprint = investigation.dataset_id, fingerprint
                specification_id, specification_version = specification.identifier, specification.version
            reference = ObservationalGraphReference(
                dataset_id=dataset_id,
                dataset_fingerprint=dataset_fingerprint,
                specification_id=specification_id,
                specification_version=specification_version,
                report_id=report_id,
                snapshot_id=snapshot_id,
            )
        else:
            raise InvestigationReferenceError("Graph reference kind must be ENGINEER_DECLARED or OBSERVATIONAL_DISCOVERY.")
        return self.attach_graph(
            investigation_id, reference, actor=actor, source=source, now=now,
            provenance={"reference_resolved_server_side": True},
        )

    def attach_discovery_run(
        self,
        investigation_id: str,
        report_id: str,
        *,
        actor: str,
        source: str,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
        event_id: str | None = None,
    ) -> InvestigationEvent:
        investigation = self._get_current(investigation_id)
        if not isinstance(investigation.selected_graph, ObservationalGraphReference):
            raise InvestigationReferenceError("A discovery run can be attached only when an observational graph is selected.")
        reference = investigation.selected_graph
        self._validate_graph_reference(investigation, reference)
        if reference.report_id != report_id:
            raise InvestigationReferenceError("Analysis report ID does not match the selected observational graph reference.")
        if reference.snapshot_id is not None:
            if self.snapshot_store is None:
                raise InvestigationReferenceError("Snapshot reference cannot be resolved without the snapshot store.")
            try:
                snapshot = self.snapshot_store.get(investigation.dataset_id, reference.snapshot_id)
            except SnapshotStoreError as exc:
                raise InvestigationServiceError("Discovered graph snapshot storage is unavailable or corrupt.") from exc
            report_payload = snapshot.get("discovery_report") if snapshot else None
            if not isinstance(report_payload, Mapping):
                raise InvestigationReferenceError("The selected snapshot does not contain its discovery report.")
            status = report_payload.get("status")
        else:
            report = self.registry.get_report(report_id, dataset_id=investigation.dataset_id)
            if (
                report.source_dataset_fingerprint != investigation.dataset_fingerprint
                or report.dataset_specification_identifier != investigation.specification_id
                or report.dataset_specification_version != investigation.specification_version
            ):
                raise InvestigationLineageError("Discovery analysis provenance no longer matches the investigation.")
            status = report.status
        event = self._event(
            investigation,
            "ANALYSIS_RUN_ATTACHED",
            actor=actor,
            source=source,
            payload={
                "analysis_type": "OBSERVATIONAL_DISCOVERY",
                "reference_id": reference.snapshot_id or report_id,
                "status": status,
                "evidence_classification": "observational_discovery_not_causal_identification",
            },
            provenance={**dict(provenance or {}), "dataset_fingerprint": investigation.dataset_fingerprint,
                        "specification_id": investigation.specification_id,
                        "specification_version": investigation.specification_version},
            timestamp=self._now(now),
            event_id=event_id,
        )
        self.investigation_store.append_event(event)
        return event

    def confirm_graph_assumptions(
        self,
        investigation_id: str,
        confirmed_assumptions: Sequence[str],
        *,
        actor: str,
        source: str,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
        event_id: str | None = None,
    ) -> InvestigationEvent:
        """Record explicit confirmation of assumptions on a selected declared graph."""
        if isinstance(confirmed_assumptions, (str, bytes, bytearray)) or not isinstance(confirmed_assumptions, Sequence):
            raise TypeError("confirmed_assumptions must be an ordered sequence of declared assumption strings.")
        confirmed = tuple(confirmed_assumptions)
        if any(not isinstance(item, str) or not item.strip() for item in confirmed):
            raise ValueError("confirmed_assumptions must contain non-empty strings.")
        investigation = self._get_current(investigation_id)
        selected = investigation.selected_graph
        if not isinstance(selected, EngineerDeclaredGraphReference):
            raise InvestigationReferenceError("Only assumptions on a selected engineer-declared graph can be confirmed here.")
        self._validate_graph_reference(investigation, selected)
        graph = self.engineer_graph_store.get(selected.graph_id)
        if graph is None:
            raise InvestigationReferenceError("Engineer-declared graph was not found.")
        if len(set(confirmed)) != len(confirmed) or any(item not in graph.assumptions for item in confirmed):
            raise InvestigationReferenceError("Confirmed assumptions must be unique values present in the selected declaration.")
        event = self._event(
            investigation,
            "GRAPH_ASSUMPTIONS_CONFIRMED",
            actor=actor,
            source=source,
            payload={
                "graph_id": graph.graph_id,
                "graph_fingerprint": graph.fingerprint,
                "confirmed_assumptions": list(confirmed),
                "causal_truth_validated": False,
            },
            provenance=provenance,
            timestamp=self._now(now),
            event_id=event_id,
        )
        self.investigation_store.append_event(event)
        return event

    def attach_conditional_prediction(
        self,
        investigation_id: str,
        report: ConditionalPredictionReport,
        *,
        actor: str,
        source: str,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
        event_id: str | None = None,
    ) -> InvestigationEvent:
        """Record a content-addressed reference to an actual provider report.

        The numerical prediction payload is not copied into history; this event
        stores its fingerprint, status, and evidence classification only.
        """
        if not isinstance(report, ConditionalPredictionReport):
            raise TypeError("report must be a ConditionalPredictionReport.")
        investigation = self._get_current(investigation_id)
        selected = investigation.selected_graph
        if not isinstance(selected, EngineerDeclaredGraphReference):
            raise InvestigationReferenceError("Conditional prediction requires a selected engineer-declared graph.")
        self._validate_graph_reference(investigation, selected)
        if (
            report.dataset_id != investigation.dataset_id
            or report.dataset_fingerprint != investigation.dataset_fingerprint
            or report.specification_id != investigation.specification_id
            or report.specification_version != investigation.specification_version
            or report.engineer_graph_id != selected.graph_id
            or report.engineer_graph_version != selected.graph_version
            or report.engineer_graph_fingerprint != selected.graph_fingerprint
            or report.graph_origin != "ENGINEER_DECLARED"
        ):
            raise InvestigationLineageError("Conditional prediction report provenance does not match the selected graph and dataset.")
        serialized = json.dumps(report.to_dict(), sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        report_fingerprint = hashlib.sha256(serialized.encode("utf-8")).hexdigest()
        event = self._event(
            investigation,
            "ANALYSIS_RUN_ATTACHED",
            actor=actor,
            source=source,
            payload={
                "analysis_type": "ENGINEER_CONDITIONAL_PREDICTION",
                "reference_id": f"conditional-prediction-sha256:{report_fingerprint}",
                "report_fingerprint": report_fingerprint,
                "status": report.status,
                "evidence_classification": report.evidence_classification,
                "actual_intervention_executed": report.actual_intervention_executed,
                "formal_identification_claimed": False,
            },
            provenance={**dict(provenance or {}), "dataset_fingerprint": investigation.dataset_fingerprint,
                        "specification_id": investigation.specification_id,
                        "specification_version": investigation.specification_version,
                        "engineer_graph_id": selected.graph_id,
                        "engineer_graph_fingerprint": selected.graph_fingerprint},
            timestamp=self._now(now),
            event_id=event_id,
        )
        self.investigation_store.append_event(event)
        return event

    @staticmethod
    def _prediction_report_fingerprint(report: ConditionalPredictionReport) -> tuple[dict[str, Any], str]:
        payload = report.to_dict()
        serialized = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        return payload, hashlib.sha256(serialized.encode("utf-8")).hexdigest()

    def _validate_prediction_report(
        self,
        investigation: Investigation,
        selected: EngineerDeclaredGraphReference,
        report: ConditionalPredictionReport,
    ) -> tuple[dict[str, Any], str]:
        self._validate_graph_reference(investigation, selected)
        if (
            report.dataset_id != investigation.dataset_id
            or report.dataset_fingerprint != investigation.dataset_fingerprint
            or report.specification_id != investigation.specification_id
            or report.specification_version != investigation.specification_version
            or report.engineer_graph_id != selected.graph_id
            or report.engineer_graph_version != selected.graph_version
            or report.engineer_graph_fingerprint != selected.graph_fingerprint
            or report.graph_origin != "ENGINEER_DECLARED"
        ):
            raise InvestigationLineageError("Conditional prediction report provenance does not match the selected graph and dataset.")
        return self._prediction_report_fingerprint(report)

    def _require_prediction_run_store(self) -> PredictionRunStore:
        if self.prediction_run_store is None:
            raise InvestigationServiceError("Conditional prediction run persistence is not configured.")
        return self.prediction_run_store

    @staticmethod
    def _same_run_result(
        existing: ConditionalPredictionRun,
        *,
        investigation: Investigation,
        selected: EngineerDeclaredGraphReference,
        report_fingerprint: str,
    ) -> bool:
        return (
            existing.investigation_id == investigation.investigation_id
            and existing.dataset_id == investigation.dataset_id
            and existing.dataset_fingerprint == investigation.dataset_fingerprint
            and existing.specification_id == investigation.specification_id
            and existing.specification_version == investigation.specification_version
            and existing.graph_id == selected.graph_id
            and existing.graph_version == selected.graph_version
            and existing.graph_fingerprint == selected.graph_fingerprint
            and existing.graph_origin == "ENGINEER_DECLARED"
            and existing.report_fingerprint == report_fingerprint
        )

    def record_conditional_prediction_run(
        self,
        investigation_id: str,
        report: ConditionalPredictionReport,
        *,
        actor: str,
        source: str,
        run_id: str | None = None,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
    ) -> PredictionRunRecordingResult:
        """Persist the full report, then append its audit reference to history.

        Supplying ``run_id`` again is the retry path: an identical prior run is
        reused and its missing event is reconciled without inserting a duplicate.
        """
        if not isinstance(report, ConditionalPredictionReport):
            raise TypeError("report must be a ConditionalPredictionReport.")
        store = self._require_prediction_run_store()
        investigation = self._get_current(investigation_id)
        selected = investigation.selected_graph
        if not isinstance(selected, EngineerDeclaredGraphReference):
            raise InvestigationReferenceError("Conditional prediction requires a selected engineer-declared graph.")
        report_payload, report_fingerprint = self._validate_prediction_report(investigation, selected, report)

        if run_id is None:
            run_id = f"prediction_run_{uuid.uuid4().hex}"
        try:
            existing = store.get(run_id)
        except PredictionRunStoreError as exc:
            raise InvestigationServiceError("Conditional prediction run storage could not be read safely.") from exc
        if existing is not None:
            if not self._same_run_result(
                existing, investigation=investigation, selected=selected, report_fingerprint=report_fingerprint
            ):
                raise InvestigationReferenceError("run_id already refers to a different prediction result or lineage.")
            return self._reconcile_prediction_run(existing, actor=actor, source=source, provenance=provenance, now=now)

        created_at = self._now(now)
        run = ConditionalPredictionRun(
            run_id=run_id,
            investigation_id=investigation.investigation_id,
            investigation_revision=investigation.revision,
            dataset_id=investigation.dataset_id,
            dataset_fingerprint=investigation.dataset_fingerprint,
            specification_id=investigation.specification_id,
            specification_version=investigation.specification_version,
            graph_id=selected.graph_id,
            graph_version=selected.graph_version,
            graph_fingerprint=selected.graph_fingerprint,
            graph_origin="ENGINEER_DECLARED",
            treatment=report.treatment,
            outcome=report.outcome,
            baseline_value=report.baseline_value,
            target_value=report.target_value,
            created_at=created_at,
            report=report_payload,
            report_fingerprint=report_fingerprint,
        )
        # Re-resolve the mutable registry boundary immediately before the first
        # durable write. The dataset and declaration stores are independent.
        latest = self._get_current(investigation_id)
        if latest.selected_graph != selected:
            raise InvestigationLineageError("The selected engineer graph changed while the prediction run was being recorded.")
        self._validate_graph_reference(latest, selected)
        try:
            store.register(run)
        except DuplicatePredictionRunError:
            # Another request may have won the unique-ID race. Only an identical
            # report and lineage can turn this into an idempotent retry.
            try:
                existing = store.get(run_id)
            except PredictionRunStoreError as exc:
                raise InvestigationServiceError("Prediction run was not confirmed after a duplicate-ID race.") from exc
            if existing is None or not self._same_run_result(
                existing, investigation=investigation, selected=selected, report_fingerprint=report_fingerprint
            ):
                raise
            run = existing
        except PredictionRunStoreError as exc:
            # A commit may have succeeded before the connection reported an
            # error. Recover only if the exact immutable payload is now present.
            try:
                existing = store.get(run_id)
            except PredictionRunStoreError:
                existing = None
            if existing is None or not self._same_run_result(
                existing, investigation=investigation, selected=selected, report_fingerprint=report_fingerprint
            ):
                raise InvestigationServiceError("Conditional prediction report could not be persisted safely.") from exc
            run = existing
        return self._reconcile_prediction_run(run, actor=actor, source=source, provenance=provenance, now=now)

    def _reconcile_prediction_run(
        self,
        run: ConditionalPredictionRun,
        *,
        actor: str,
        source: str,
        provenance: Mapping[str, Any] | None,
        now: datetime | None,
    ) -> PredictionRunRecordingResult:
        # Validate all durable references before entering the retryable write
        # boundary. Permanent lineage/state errors must never look like a
        # transient event-store outage.
        investigation = self._get_current(run.investigation_id)
        selected = investigation.selected_graph
        if not isinstance(selected, EngineerDeclaredGraphReference):
            raise InvestigationReferenceError("The run requires its engineer-declared graph to remain selected.")
        if not self._same_run_result(
            run,
            investigation=investigation,
            selected=selected,
            report_fingerprint=run.report_fingerprint,
        ):
            raise InvestigationLineageError("Prediction run lineage no longer matches the current investigation graph and dataset.")
        self._validate_graph_reference(investigation, selected)

        try:
            history = self.investigation_store.get_history(run.investigation_id)
        except KeyError as exc:
            raise InvestigationNotFoundError(f"Unknown investigation {run.investigation_id!r}.") from exc
        matching_events = [
            event for event in history
            if event.event_type == "CONDITIONAL_PREDICTION_RUN_RECORDED"
            and event.payload.get("run_id") == run.run_id
        ]
        if matching_events:
            return self._validate_prediction_run_event(matching_events[0], run)

        event = self._event(
            investigation,
            "CONDITIONAL_PREDICTION_RUN_RECORDED",
            actor=actor,
            source=source,
            payload={
                "run_id": run.run_id,
                "run_investigation_revision": run.investigation_revision,
                "status": run.report["status"],
                "report_fingerprint": run.report_fingerprint,
                "evidence_classification": run.report["evidence_classification"],
                "actual_intervention_executed": False,
                "formal_identification_claimed": False,
            },
            provenance={
                **dict(provenance or {}),
                "dataset_id": run.dataset_id,
                "dataset_fingerprint": run.dataset_fingerprint,
                "specification_id": run.specification_id,
                "specification_version": run.specification_version,
                "graph_id": run.graph_id,
                "graph_version": run.graph_version,
                "graph_fingerprint": run.graph_fingerprint,
            },
            timestamp=self._now(now),
            event_id=f"prediction_event_{run.run_id}",
        )
        try:
            self.investigation_store.append_event(event)
        except DuplicateInvestigationEventError:
            # Concurrent idempotent reconcilers may race after both observed
            # no event. Confirm that the existing event is exactly this run.
            try:
                history = self.investigation_store.get_history(run.investigation_id)
            except InvestigationStoreError as exc:
                return self._partial_prediction_event_failure(run, exc)
            except KeyError as exc:
                raise InvestigationNotFoundError(f"Unknown investigation {run.investigation_id!r}.") from exc
            matching = next((item for item in history if item.event_id == event.event_id), None)
            if matching is not None:
                return self._validate_prediction_run_event(matching, run)
            raise InvestigationReferenceError("The deterministic prediction event ID conflicts with another event.")
        except InvestigationRevisionError as exc:
            raise InvestigationStateConflictError("Investigation changed while the prediction event was being appended.") from exc
        except KeyError as exc:
            raise InvestigationNotFoundError(f"Unknown investigation {run.investigation_id!r}.") from exc
        except (InvestigationStoreError, OSError) as exc:
            return self._partial_prediction_event_failure(run, exc)
        return PredictionRunRecordingResult("RECORDED", run, event, False)

    @staticmethod
    def _validate_prediction_run_event(
        event: InvestigationEvent, run: ConditionalPredictionRun
    ) -> PredictionRunRecordingResult:
        if (
            event.event_type != "CONDITIONAL_PREDICTION_RUN_RECORDED"
            or event.payload.get("run_id") != run.run_id
            or event.payload.get("report_fingerprint") != run.report_fingerprint
            or event.payload.get("status") != run.report.get("status")
            or event.investigation_id != run.investigation_id
        ):
            raise InvestigationReferenceError("An existing prediction-run event conflicts with the persisted report.")
        return PredictionRunRecordingResult("RECORDED", run, event, False)

    @staticmethod
    def _partial_prediction_event_failure(
        run: ConditionalPredictionRun, exc: Exception
    ) -> PredictionRunRecordingResult:
        """Keep the durable run and expose only retryable event-store failures as partial."""
        return PredictionRunRecordingResult(
            status="PARTIAL_FAILURE",
            run=run,
            event=None,
            reconciliation_required=True,
            message=(
                "Prediction run is persisted, but its investigation event could not be confirmed "
                f"({type(exc).__name__}). Retry reconciliation with run_id={run.run_id}."
            ),
        )

    def reconcile_prediction_run(
        self,
        run_id: str,
        *,
        actor: str,
        source: str,
        investigation_id: str | None = None,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
    ) -> PredictionRunRecordingResult:
        """Retry the history link for a previously persisted prediction run."""
        store = self._require_prediction_run_store()
        try:
            run = store.get(run_id)
        except PredictionRunStoreError as exc:
            raise InvestigationServiceError("Conditional prediction run could not be retrieved safely.") from exc
        if run is None:
            raise InvestigationNotFoundError(f"Unknown prediction run {run_id!r}.")
        if investigation_id is not None and run.investigation_id != investigation_id:
            raise InvestigationStateConflictError("Prediction run belongs to another investigation.")
        return self._reconcile_prediction_run(run, actor=actor, source=source, provenance=provenance, now=now)

    def get_prediction_run(self, run_id: str) -> ConditionalPredictionRun | None:
        """Retrieve a complete, integrity-checked prediction result."""
        try:
            return self._require_prediction_run_store().get(run_id)
        except PredictionRunStoreError as exc:
            raise InvestigationServiceError("Conditional prediction run could not be retrieved safely.") from exc

    def list_prediction_runs(self, investigation_id: str) -> tuple[ConditionalPredictionRun, ...]:
        """List complete prediction reports in deterministic store order."""
        if self.investigation_store.get(investigation_id) is None:
            raise InvestigationNotFoundError(f"Unknown investigation {investigation_id!r}.")
        try:
            return self._require_prediction_run_store().list_by_investigation(investigation_id)
        except PredictionRunStoreError as exc:
            raise InvestigationServiceError("Conditional prediction runs could not be listed safely.") from exc

    def list_all_prediction_runs(self, investigation_id: str) -> tuple[tuple[str, Any], ...]:
        """List both native run types with an explicit evidence discriminator."""
        if self.investigation_store.get(investigation_id) is None:
            raise InvestigationNotFoundError(f"Unknown investigation {investigation_id!r}.")
        conditional = self.list_prediction_runs(investigation_id)
        observational = self.list_observational_simulation_runs(investigation_id)
        items = [("ENGINEER_DECLARED_CONDITIONAL", run) for run in conditional]
        items.extend(("OBSERVATIONAL_SIMULATION", run) for run in observational)
        items.sort(key=lambda item: (
            item[1].investigation_revision, item[1].created_at, item[1].run_id, item[0]
        ))
        return tuple(items)

    def get_investigation_prediction_run(
        self, investigation_id: str, run_id: str
    ) -> tuple[str, ConditionalPredictionRun | ObservationalSimulationRun] | None:
        """Retrieve a run of either type while enforcing investigation ownership."""
        if self.investigation_store.get(investigation_id) is None:
            raise InvestigationNotFoundError(f"Unknown investigation {investigation_id!r}.")
        conditional = self.get_prediction_run(run_id)
        observational = self.get_observational_simulation_run(run_id)
        if conditional is not None:
            kind, run = "ENGINEER_DECLARED_CONDITIONAL", conditional
        elif observational is not None:
            kind, run = "OBSERVATIONAL_SIMULATION", observational
        else:
            return None
        if run.investigation_id != investigation_id:
            raise InvestigationStateConflictError("Prediction run belongs to another investigation.")
        return kind, run

    def reconcile_investigation_prediction_run(
        self,
        investigation_id: str,
        run_id: str,
        *,
        actor: str,
        source: str,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
    ) -> tuple[str, PredictionRunRecordingResult | ObservationalSimulationRecordingResult]:
        """Reconcile an existing run through its own type-specific path."""
        resolved = self.get_investigation_prediction_run(investigation_id, run_id)
        if resolved is None:
            raise InvestigationNotFoundError(f"Unknown prediction run {run_id!r}.")
        kind, _run = resolved
        if kind == "OBSERVATIONAL_SIMULATION":
            result = self.reconcile_observational_simulation_run(
                run_id, investigation_id=investigation_id, actor=actor, source=source,
                provenance=provenance, now=now,
            )
        else:
            result = self.reconcile_prediction_run(
                run_id, investigation_id=investigation_id, actor=actor, source=source,
                provenance=provenance, now=now,
            )
        return kind, result

    def _require_observational_run_store(self) -> ObservationalSimulationRunStore:
        if self.observational_run_store is None:
            raise InvestigationServiceError("Observational simulation run persistence is not configured.")
        return self.observational_run_store

    def _resolve_observational_discovery(
        self, investigation: Investigation, reference: ObservationalGraphReference
    ) -> tuple[Mapping[str, Any], tuple[dict[str, Any], ...]]:
        """Resolve the selected report and validate its server-side provenance."""
        self._validate_graph_reference(investigation, reference)
        if reference.snapshot_id is not None:
            if self.snapshot_store is None:
                raise InvestigationReferenceError("The selected graph snapshot cannot be resolved without the snapshot store.")
            try:
                snapshot = self.snapshot_store.get(reference.dataset_id, reference.snapshot_id)
            except SnapshotStoreError as exc:
                raise InvestigationServiceError("Discovered graph snapshot storage is unavailable or corrupt.") from exc
            if snapshot is None:
                raise InvestigationNotFoundError(f"Unknown graph snapshot {reference.snapshot_id!r}.")
            raw_report = snapshot.get("discovery_report")
            if (
                snapshot.get("report_reference") != reference.report_id
                or not isinstance(raw_report, Mapping)
                or raw_report.get("status") != "SUCCESS"
            ):
                raise InvestigationLineageError("The selected snapshot does not contain its referenced successful discovery report.")
            if (
                snapshot.get("dataset_id") != investigation.dataset_id
                or snapshot.get("dataset_fingerprint") != investigation.dataset_fingerprint
                or snapshot.get("specification_identifier") != investigation.specification_id
                or snapshot.get("specification_version") != investigation.specification_version
            ):
                raise InvestigationLineageError("The selected snapshot provenance no longer matches the investigation.")
            raw_edges = raw_report.get("edges")
            if not isinstance(raw_edges, (tuple, list)) or any(not isinstance(edge, Mapping) for edge in raw_edges):
                raise InvestigationLineageError("The selected snapshot discovery report has invalid edge provenance.")
            return raw_report, tuple(dict(edge) for edge in raw_edges)

        try:
            report = self.registry.get_report(reference.report_id, dataset_id=reference.dataset_id)
        except KeyError as exc:
            raise InvestigationNotFoundError(f"Unknown discovery report {reference.report_id!r}.") from exc
        except ValueError as exc:
            raise InvestigationLineageError("The discovery report belongs to a different dataset.") from exc
        if report.status != "SUCCESS":
            raise InvestigationReferenceError("The attached observational graph must refer to a successful discovery report.")
        if (
            report.source_dataset_fingerprint != investigation.dataset_fingerprint
            or report.dataset_specification_identifier != investigation.specification_id
            or report.dataset_specification_version != investigation.specification_version
        ):
            raise InvestigationLineageError("Discovery report dataset or specification provenance has changed.")
        payload = report.to_dict()
        payload["report_id"] = reference.report_id
        return payload, tuple(edge.to_dict() for edge in report.edges)

    @staticmethod
    def _validate_observational_graph_provenance(
        graph_provenance: Mapping[str, Any] | None,
        status: str,
        discovery_payload: Mapping[str, Any],
        discovery_edges: tuple[dict[str, Any], ...],
    ) -> None:
        if not isinstance(graph_provenance, Mapping):
            raise InvestigationLineageError("Simulation report is missing observational graph provenance.")
        expected_fields = {
            "algorithm": discovery_payload.get("algorithm"),
            "ci_test": discovery_payload.get("ci_test"),
            "background_knowledge_constraints_enabled": discovery_payload.get("enforce_setpoint_tiers"),
            "edge_count": len(discovery_edges),
        }
        if any(graph_provenance.get(key) != value for key, value in expected_fields.items()):
            raise InvestigationLineageError("Simulation report provenance does not match the attached discovery report.")
        if "edges" in graph_provenance and graph_provenance.get("edges") != list(discovery_edges):
            raise InvestigationLineageError("Simulation report edge marks do not match the attached observational graph.")
        if status == "SIMULATED":
            if "edges" not in graph_provenance:
                raise InvestigationLineageError("A completed simulation report must retain the directed graph edges it used.")
            if discovery_payload.get("enforce_setpoint_tiers") is True:
                raise InvestigationLineageError("A completed simulation cannot use a report with background-knowledge orientations.")
            if graph_provenance.get("orientation_provenance") != "returned graph endpoints from discovery; no background constraints used":
                raise InvestigationLineageError("Simulation report orientation provenance is inconsistent with the discovery report.")

    @staticmethod
    def _validate_observational_report_graph(
        report: ModelBasedSimulationReport,
        discovery_payload: Mapping[str, Any],
        discovery_edges: tuple[dict[str, Any], ...],
    ) -> None:
        InvestigationOrchestrator._validate_observational_graph_provenance(
            report.graph_provenance, report.status, discovery_payload, discovery_edges
        )

    def _resolve_and_validate_observational_run_context(
        self,
        investigation_id: str,
        report: ModelBasedSimulationReport,
    ) -> tuple[Investigation, ObservationalGraphReference, Mapping[str, Any], tuple[dict[str, Any], ...], str]:
        if not isinstance(report, ModelBasedSimulationReport):
            raise TypeError("report must be a native ModelBasedSimulationReport.")
        investigation = self._get_current(investigation_id)
        _, specification, fingerprint = self._resolve_dataset(investigation.dataset_id)
        self._require_investigation_lineage(investigation, specification, fingerprint)
        selected = investigation.selected_graph
        if not isinstance(selected, ObservationalGraphReference):
            raise InvestigationReferenceError("Observational simulation requires an attached observational discovery graph.")
        discovery_payload, discovery_edges = self._resolve_observational_discovery(investigation, selected)
        self._validate_observational_report_graph(report, discovery_payload, discovery_edges)
        discovery = self.registry.get_report(selected.report_id, dataset_id=selected.dataset_id)
        graph_fingerprint = observational_graph_fingerprint(
            discovery,
            discovery_report_id=selected.report_id,
            graph_snapshot_id=selected.snapshot_id,
            dataset_id=investigation.dataset_id,
            dataset_fingerprint=investigation.dataset_fingerprint,
            specification_id=investigation.specification_id,
            specification_version=investigation.specification_version,
        )
        return investigation, selected, discovery_payload, discovery_edges, graph_fingerprint

    def resolve_observational_simulation_context(
        self, investigation_id: str
    ) -> tuple[Any, DatasetSpecification, Any, ObservationalGraphReference, str]:
        """Resolve current measurement data and the exact attached discovery report.

        This is the server-side input boundary for the observational provider;
        clients cannot choose a report, dataset, or graph at prediction time.
        """
        investigation = self._get_current(investigation_id)
        selected = investigation.selected_graph
        if not isinstance(selected, ObservationalGraphReference):
            raise InvestigationReferenceError("Observational simulation requires an attached observational discovery graph.")
        data, specification, fingerprint = self._resolve_dataset(investigation.dataset_id)
        self._require_investigation_lineage(investigation, specification, fingerprint)
        try:
            report = self.registry.get_report(selected.report_id, dataset_id=selected.dataset_id)
        except KeyError as exc:
            raise InvestigationNotFoundError(f"Unknown discovery report {selected.report_id!r}.") from exc
        except ValueError as exc:
            raise InvestigationLineageError("The discovery report belongs to another dataset.") from exc
        if report.status != "SUCCESS":
            raise InvestigationReferenceError("Observational prediction requires a successful discovery report.")
        self._resolve_observational_discovery(investigation, selected)
        if selected.snapshot_id is not None:
            if self.snapshot_store is None:
                raise InvestigationReferenceError("Snapshot storage is unavailable for the selected graph reference.")
            snapshot = self.snapshot_store.get(selected.dataset_id, selected.snapshot_id)
            snapshot_report = snapshot.get("discovery_report") if snapshot else None
            if not isinstance(snapshot_report, Mapping) or dict(snapshot_report) != report.to_dict():
                raise InvestigationLineageError("The snapshot's discovery report differs from the registered report.")
        graph_fingerprint = observational_graph_fingerprint(
            report,
            discovery_report_id=selected.report_id,
            graph_snapshot_id=selected.snapshot_id,
            dataset_id=investigation.dataset_id,
            dataset_fingerprint=fingerprint,
            specification_id=specification.identifier,
            specification_version=specification.version,
        )
        return data, specification, report, selected, graph_fingerprint

    @staticmethod
    def _same_observational_run(
        existing: ObservationalSimulationRun,
        *,
        investigation: Investigation,
        selected: ObservationalGraphReference,
        report_fingerprint: str,
        graph_fingerprint: str | None = None,
    ) -> bool:
        return (
            existing.investigation_id == investigation.investigation_id
            and existing.dataset_id == investigation.dataset_id
            and existing.dataset_fingerprint == investigation.dataset_fingerprint
            and existing.specification_id == investigation.specification_id
            and existing.specification_version == investigation.specification_version
            and existing.discovery_report_id == selected.report_id
            and existing.graph_snapshot_id == selected.snapshot_id
            and existing.prediction_kind == "OBSERVATIONAL_MODEL_SIMULATION"
            and existing.graph_origin == "OBSERVATIONAL_DISCOVERY"
            and existing.report_fingerprint == report_fingerprint
            and (graph_fingerprint is None or existing.graph_fingerprint == graph_fingerprint)
        )

    def record_observational_simulation_run(
        self,
        investigation_id: str,
        report: ModelBasedSimulationReport,
        *,
        actor: str,
        source: str,
        run_id: str | None = None,
        graph_fingerprint: str,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
    ) -> ObservationalSimulationRecordingResult:
        """Persist a native observational simulation report and link its event.

        Retrying with the same run ID reuses an identical immutable record and
        only retries the event link. Graph and dataset lineage are resolved from
        current server-side stores on every call.
        """
        store = self._require_observational_run_store()
        investigation, selected, discovery_payload, discovery_edges, current_graph_fingerprint = self._resolve_and_validate_observational_run_context(
            investigation_id, report
        )
        if graph_fingerprint != current_graph_fingerprint:
            raise InvestigationLineageError("The observational graph changed between provider execution and run persistence.")
        report_payload = report.to_dict()
        report_fingerprint = observational_report_fingerprint(report_payload)
        if run_id is None:
            run_id = new_observational_run_id()
        try:
            existing = store.get(run_id)
        except ObservationalSimulationRunStoreError as exc:
            raise InvestigationServiceError("Observational simulation run storage could not be read safely.") from exc
        except ValueError as exc:
            raise InvestigationReferenceError("run_id is already used by another prediction run type.") from exc
        if existing is not None:
            if not self._same_observational_run(
                existing, investigation=investigation, selected=selected, report_fingerprint=report_fingerprint,
                graph_fingerprint=graph_fingerprint,
            ):
                raise InvestigationReferenceError("run_id already refers to a different observational result or lineage.")
            return self._reconcile_observational_simulation_run(
                existing, actor=actor, source=source, provenance=provenance, now=now
            )

        run = ObservationalSimulationRun.from_report(
            run_id=run_id,
            investigation_id=investigation.investigation_id,
            investigation_revision=investigation.revision,
            dataset_id=investigation.dataset_id,
            dataset_fingerprint=investigation.dataset_fingerprint,
            specification_id=investigation.specification_id,
            specification_version=investigation.specification_version,
            discovery_report_id=selected.report_id,
            graph_snapshot_id=selected.snapshot_id,
            report=report,
            graph_fingerprint=graph_fingerprint,
            created_at=self._now(now),
        )
        latest, latest_selected, latest_payload, latest_edges, latest_graph_fingerprint = self._resolve_and_validate_observational_run_context(
            investigation_id, report
        )
        if latest_selected != selected or latest_graph_fingerprint != graph_fingerprint:
            raise InvestigationLineageError("The selected observational graph changed while the simulation run was being recorded.")
        self._validate_observational_report_graph(report, latest_payload, latest_edges)
        try:
            store.register(run)
        except DuplicateObservationalSimulationRunError as exc:
            # A collision with an engineer run is a permanent identity conflict;
            # an identical observational insert is an idempotent retry.
            try:
                existing = store.get(run_id)
            except ObservationalSimulationRunStoreError as read_exc:
                raise InvestigationServiceError("Observational run could not be confirmed after a duplicate-ID race.") from read_exc
            if existing is None or not self._same_observational_run(
                existing, investigation=latest, selected=latest_selected, report_fingerprint=report_fingerprint,
                graph_fingerprint=graph_fingerprint,
            ):
                raise InvestigationReferenceError("run_id is already used by a different prediction run.") from exc
            run = existing
        except ObservationalSimulationRunStoreError as exc:
            # Recover a commit whose acknowledgement was lost, without ever
            # deleting the durable report.
            try:
                existing = store.get(run_id)
            except ObservationalSimulationRunStoreError:
                existing = None
            if existing is None or not self._same_observational_run(
                existing, investigation=latest, selected=latest_selected, report_fingerprint=report_fingerprint,
                graph_fingerprint=graph_fingerprint,
            ):
                raise InvestigationServiceError("Observational simulation report could not be persisted safely.") from exc
            run = existing
        return self._reconcile_observational_simulation_run(
            run, actor=actor, source=source, provenance=provenance, now=now
        )

    def _reconcile_observational_simulation_run(
        self,
        run: ObservationalSimulationRun,
        *,
        actor: str,
        source: str,
        provenance: Mapping[str, Any] | None,
        now: datetime | None,
    ) -> ObservationalSimulationRecordingResult:
        investigation = self._get_current(run.investigation_id)
        selected = investigation.selected_graph
        if not isinstance(selected, ObservationalGraphReference):
            raise InvestigationReferenceError("The persisted observational run no longer has its observational graph selected.")
        if not self._same_observational_run(
            run, investigation=investigation, selected=selected, report_fingerprint=run.report_fingerprint
        ):
            raise InvestigationLineageError("Observational run lineage no longer matches the investigation and selected graph.")
        discovery_payload, discovery_edges = self._resolve_observational_discovery(investigation, selected)
        report_mapping = run.to_dict()["report"]
        # Recheck the immutable report against the currently resolved discovery
        # artifact before retrying its history link.
        self._validate_observational_graph_provenance(
            report_mapping.get("graph_provenance"), run.status, discovery_payload, discovery_edges
        )

        try:
            history = self.investigation_store.get_history(run.investigation_id)
        except KeyError as exc:
            raise InvestigationNotFoundError(f"Unknown investigation {run.investigation_id!r}.") from exc
        except (InvestigationStoreError, OSError) as exc:
            return self._partial_observational_event_failure(run, exc)
        matching = [
            event for event in history
            if event.event_type == "OBSERVATIONAL_SIMULATION_RUN_RECORDED"
            and event.payload.get("run_id") == run.run_id
        ]
        if matching:
            return self._validate_observational_run_event(matching[0], run)

        event = self._event(
            investigation,
            "OBSERVATIONAL_SIMULATION_RUN_RECORDED",
            actor=actor,
            source=source,
            payload={
                "run_id": run.run_id,
                "run_investigation_revision": run.investigation_revision,
                "prediction_kind": run.prediction_kind,
                "graph_origin": run.graph_origin,
                "discovery_report_id": run.discovery_report_id,
                "graph_snapshot_id": run.graph_snapshot_id,
                "graph_fingerprint": run.graph_fingerprint,
                "status": run.status,
                "report_fingerprint": run.report_fingerprint,
                "actual_intervention_executed": False,
                "evidence_classification": "observational_model_based_simulation",
            },
            provenance={
                **dict(provenance or {}),
                "dataset_id": run.dataset_id,
                "dataset_fingerprint": run.dataset_fingerprint,
                "specification_id": run.specification_id,
                "specification_version": run.specification_version,
                "discovery_report_id": run.discovery_report_id,
                "graph_snapshot_id": run.graph_snapshot_id,
                "graph_fingerprint": run.graph_fingerprint,
                "graph_origin": run.graph_origin,
            },
            timestamp=self._now(now),
            event_id=f"observational_simulation_event_{run.run_id}",
        )
        try:
            self.investigation_store.append_event(event)
        except DuplicateInvestigationEventError:
            try:
                history = self.investigation_store.get_history(run.investigation_id)
            except KeyError as exc:
                raise InvestigationNotFoundError(f"Unknown investigation {run.investigation_id!r}.") from exc
            except (InvestigationStoreError, OSError) as exc:
                return self._partial_observational_event_failure(run, exc)
            existing = next((item for item in history if item.event_id == event.event_id), None)
            if existing is not None:
                return self._validate_observational_run_event(existing, run)
            raise InvestigationReferenceError("The deterministic observational simulation event ID conflicts with another event.")
        except InvestigationRevisionError as exc:
            raise InvestigationStateConflictError("Investigation changed while the observational simulation event was being appended.") from exc
        except KeyError as exc:
            raise InvestigationNotFoundError(f"Unknown investigation {run.investigation_id!r}.") from exc
        except (InvestigationStoreError, OSError) as exc:
            return self._partial_observational_event_failure(run, exc)
        return ObservationalSimulationRecordingResult("RECORDED", run, event, False)

    @staticmethod
    def _validate_observational_run_event(
        event: InvestigationEvent, run: ObservationalSimulationRun
    ) -> ObservationalSimulationRecordingResult:
        if (
            event.event_type != "OBSERVATIONAL_SIMULATION_RUN_RECORDED"
            or event.investigation_id != run.investigation_id
            or event.payload.get("run_id") != run.run_id
            or event.payload.get("run_investigation_revision") != run.investigation_revision
            or event.payload.get("status") != run.status
            or event.payload.get("report_fingerprint") != run.report_fingerprint
            or event.payload.get("discovery_report_id") != run.discovery_report_id
            or event.payload.get("graph_snapshot_id") != run.graph_snapshot_id
            or event.payload.get("graph_fingerprint") != run.graph_fingerprint
            or event.payload.get("graph_origin") != "OBSERVATIONAL_DISCOVERY"
        ):
            raise InvestigationReferenceError("An existing observational-run event conflicts with the persisted report.")
        return ObservationalSimulationRecordingResult("RECORDED", run, event, False)

    @staticmethod
    def _partial_observational_event_failure(
        run: ObservationalSimulationRun, exc: Exception
    ) -> ObservationalSimulationRecordingResult:
        return ObservationalSimulationRecordingResult(
            status="PARTIAL_FAILURE",
            run=run,
            event=None,
            reconciliation_required=True,
            message=(
                "Observational simulation run is persisted, but its investigation event could not be confirmed "
                f"({type(exc).__name__}). Retry observational reconciliation with run_id={run.run_id}."
            ),
        )

    def reconcile_observational_simulation_run(
        self,
        run_id: str,
        *,
        actor: str,
        source: str,
        investigation_id: str | None = None,
        provenance: Mapping[str, Any] | None = None,
        now: datetime | None = None,
    ) -> ObservationalSimulationRecordingResult:
        """Retry only the event link for an existing observational run."""
        try:
            run = self._require_observational_run_store().get(run_id)
        except ObservationalSimulationRunStoreError as exc:
            raise InvestigationServiceError("Observational simulation run could not be retrieved safely.") from exc
        if run is None:
            raise InvestigationNotFoundError(f"Unknown observational simulation run {run_id!r}.")
        if investigation_id is not None and run.investigation_id != investigation_id:
            raise InvestigationStateConflictError("Observational simulation run belongs to another investigation.")
        return self._reconcile_observational_simulation_run(
            run, actor=actor, source=source, provenance=provenance, now=now
        )

    def get_observational_simulation_run(self, run_id: str) -> ObservationalSimulationRun | None:
        try:
            return self._require_observational_run_store().get(run_id)
        except ObservationalSimulationRunStoreError as exc:
            raise InvestigationServiceError("Observational simulation run could not be retrieved safely.") from exc

    def list_observational_simulation_runs(
        self, investigation_id: str
    ) -> tuple[ObservationalSimulationRun, ...]:
        if self.investigation_store.get(investigation_id) is None:
            raise InvestigationNotFoundError(f"Unknown investigation {investigation_id!r}.")
        try:
            return self._require_observational_run_store().list_by_investigation(investigation_id)
        except ObservationalSimulationRunStoreError as exc:
            raise InvestigationServiceError("Observational simulation runs could not be listed safely.") from exc
