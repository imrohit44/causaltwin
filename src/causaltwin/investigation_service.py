"""Cross-store orchestration for persisted CausalTwin investigations.

This service validates lineage and records workflow references. Discovery,
identification, estimation, and prediction remain in their existing components.
"""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from collections.abc import Sequence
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
from causaltwin.investigation_store import InvestigationStore
from causaltwin.mcp.session import SessionRegistry
from causaltwin.simulation.conditional_prediction import ConditionalPredictionReport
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
    ) -> None:
        if not isinstance(registry, SessionRegistry):
            raise TypeError("registry must be a SessionRegistry.")
        if not isinstance(investigation_store, InvestigationStore):
            raise TypeError("investigation_store must be an InvestigationStore.")
        if not isinstance(engineer_graph_store, EngineerGraphStore):
            raise TypeError("engineer_graph_store must be an EngineerGraphStore.")
        if snapshot_store is not None and not isinstance(snapshot_store, SQLiteGraphSnapshotStore):
            raise TypeError("snapshot_store must be a SQLiteGraphSnapshotStore or None.")
        self.registry = registry
        self.investigation_store = investigation_store
        self.engineer_graph_store = engineer_graph_store
        self.snapshot_store = snapshot_store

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
