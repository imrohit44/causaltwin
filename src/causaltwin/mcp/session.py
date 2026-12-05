"""In-memory session artifact registry for CausalTwin."""

from __future__ import annotations

import copy
from dataclasses import dataclass
import json
import uuid

import pandas as pd

from causaltwin.discovery.models import DiscoveryReport
from causaltwin.scm.builder import compute_dataset_fingerprint
from causaltwin.scm.consistency import (
    validate_discovery_report,
    validate_discovery_scm_consistency,
)
from causaltwin.scm.estimator import FORBIDDEN_HIDDEN_COLUMNS
from causaltwin.scm.identifier import InterventionIdentificationResult
from causaltwin.scm.models import PartialSCM
from causaltwin.specification import DatasetSpecification
from causaltwin.snapshot_store import DuplicateSnapshotIdError, SQLiteGraphSnapshotStore
from causaltwin.dataset_store import DatasetStoreError, SQLiteDatasetStore


def _validate_handle_id(handle_id: object, label: str) -> str:
    """Validate that a handle ID is a non-empty string without surrounding whitespace."""
    if not isinstance(handle_id, str):
        raise ValueError(f"{label} must be a non-empty string.")
    if not handle_id or handle_id.strip() != handle_id or any(ch.isspace() for ch in handle_id):
        raise ValueError(f"{label} must be a non-empty string without whitespace.")
    return handle_id


@dataclass(frozen=True)
class _DatasetEntry:
    dataset_id: str
    data: pd.DataFrame | None
    fingerprint: str
    row_count: int
    specification: DatasetSpecification | None = None
    source_metadata: dict[str, object] | None = None


@dataclass(frozen=True)
class _SimulatorScenarioEntry:
    dataset_id: str
    configuration: dict[str, object]
    seed: int
    n_observations: int


@dataclass(frozen=True)
class _ReportEntry:
    report_id: str
    dataset_id: str
    report: DiscoveryReport


@dataclass(frozen=True)
class _SCMEntry:
    model_id: str
    dataset_id: str
    report_id: str
    scm: PartialSCM


@dataclass(frozen=True)
class _IdentificationEntry:
    identification_id: str
    model_id: str
    report_id: str
    dataset_id: str
    result: InterventionIdentificationResult


@dataclass(frozen=True)
class _EventStreamEntry:
    stream_id: str
    dataset_id: str
    dataset_fingerprint: str
    specification_identifier: str
    specification_version: str
    stream: object


@dataclass(frozen=True)
class _GraphSnapshotEntry:
    snapshot_id: str
    dataset_id: str
    dataset_fingerprint: str
    specification_identifier: str
    specification_version: str
    series_id: str | None
    window_start_row: int
    window_end_row: int
    snapshot: dict[str, object]


class SessionRegistry:
    """Registry for session artifacts with optional durable dataset contents."""

    def __init__(self, *, graph_snapshot_store: SQLiteGraphSnapshotStore | None = None, dataset_store: SQLiteDatasetStore | None = None) -> None:
        self._datasets: dict[str, _DatasetEntry] = {}
        self._simulator_scenarios: dict[str, _SimulatorScenarioEntry] = {}
        self._reports: dict[str, _ReportEntry] = {}
        self._scms: dict[str, _SCMEntry] = {}
        self._identifications: dict[str, _IdentificationEntry] = {}
        self._event_streams: dict[str, _EventStreamEntry] = {}
        self._graph_snapshots: dict[str, _GraphSnapshotEntry] = {}
        self._graph_snapshot_store: SQLiteGraphSnapshotStore | None = None
        self._dataset_store = dataset_store
        self._current_dataset_id: str | None = None
        if graph_snapshot_store is not None:
            self.set_graph_snapshot_store(graph_snapshot_store)

    def set_dataset_store(self, store: SQLiteDatasetStore) -> None:
        """Attach durable storage and migrate any datasets already registered."""
        if not isinstance(store, SQLiteDatasetStore):
            raise TypeError("store must be a SQLiteDatasetStore.")
        if self._dataset_store is store:
            return
        for entry in self._datasets.values():
            if entry.data is not None:
                spec_json = None if entry.specification is None else json.dumps(entry.specification.to_dict(), allow_nan=False, separators=(",", ":"))
                store.insert(entry.dataset_id, entry.data, entry.fingerprint, specification_json=spec_json, source_metadata=entry.source_metadata or {})
        self._dataset_store = store

    @property
    def dataset_store(self) -> SQLiteDatasetStore | None:
        return self._dataset_store

    @property
    def graph_snapshot_store(self) -> SQLiteGraphSnapshotStore | None:
        """Return the configured local snapshot store, if persistence is enabled."""
        return self._graph_snapshot_store

    def set_graph_snapshot_store(self, store: SQLiteGraphSnapshotStore) -> None:
        """Attach persistent storage and migrate any snapshots already in this session."""
        if not isinstance(store, SQLiteGraphSnapshotStore):
            raise TypeError("store must be a SQLiteGraphSnapshotStore.")
        if self._graph_snapshot_store is store:
            return
        # Preserve records created before storage was attached. A conflicting ID
        # aborts attachment explicitly; no in-memory record is silently dropped.
        for snapshot_id, entry in self._graph_snapshots.items():
            store.migrate_existing(snapshot_id, entry.snapshot)
        self._graph_snapshot_store = store

    @property
    def current_dataset_id(self) -> str | None:
        """Return the most recently registered dataset in this registry."""
        return self._current_dataset_id

    def _next_handle(self, prefix: str, existing: dict[str, object]) -> str:
        while True:
            candidate = f"{prefix}_{uuid.uuid4().hex[:12]}"
            if candidate not in existing:
                return candidate

    def register_dataset(
        self,
        data: pd.DataFrame,
        *,
        dataset_id: str | None = None,
        specification: DatasetSpecification | None = None,
        source_metadata: dict[str, object] | None = None,
    ) -> str:
        """Register an observable DataFrame and return its opaque dataset_id."""
        if not isinstance(data, pd.DataFrame):
            raise TypeError("data must be a pandas DataFrame.")
        if specification is not None and not isinstance(specification, DatasetSpecification):
            raise TypeError("specification must be a DatasetSpecification or None.")
        snapshot = data.copy(deep=True)
        hidden_present = sorted(FORBIDDEN_HIDDEN_COLUMNS & set(map(str, snapshot.columns)))
        if hidden_present:
            raise ValueError(
                f"Forbidden simulator/ground-truth columns cannot be registered: {hidden_present}."
            )

        fingerprint = compute_dataset_fingerprint(snapshot)
        metadata = copy.deepcopy(source_metadata or {})
        specification_json = None if specification is None else json.dumps(specification.to_dict(), allow_nan=False, separators=(",", ":"))
        if dataset_id is None:
            while True:
                handle = self._next_handle("ds", self._datasets)
                try:
                    if self._dataset_store is not None:
                        self._dataset_store.insert(handle, snapshot, fingerprint, specification_json=specification_json, source_metadata=metadata)
                    break
                except ValueError:
                    continue
        else:
            handle = _validate_handle_id(dataset_id, "dataset_id")
            if handle in self._datasets:
                raise ValueError(f"Duplicate dataset_id {handle!r}.")
            if self._dataset_store is not None:
                self._dataset_store.insert(handle, snapshot, fingerprint, specification_json=specification_json, source_metadata=metadata)
        self._datasets[handle] = _DatasetEntry(
            dataset_id=handle,
            data=None if self._dataset_store is not None else snapshot,
            fingerprint=fingerprint,
            row_count=len(snapshot),
            specification=specification,
            source_metadata=metadata,
        )
        self._current_dataset_id = handle
        return handle

    def get_dataset(self, dataset_id: str) -> pd.DataFrame:
        """Retrieve the exact registered DataFrame for `dataset_id`."""
        handle, entry = self._resolve_dataset(dataset_id)
        if entry.data is not None:
            return entry.data.copy(deep=True)
        if self._dataset_store is None:
            raise DatasetStoreError("The registered dataset contents are unavailable.")
        stored = self._dataset_store.get(handle)
        if stored is None:
            raise KeyError(f"Unknown dataset_id {handle!r}.")
        data = stored["data"]
        if compute_dataset_fingerprint(data) != entry.fingerprint or stored["fingerprint"] != entry.fingerprint:
            raise DatasetStoreError(f"Stored dataset {handle!r} failed its fingerprint check; upload it again.")
        return data.copy(deep=True)

    def _resolve_dataset(self, dataset_id: str) -> tuple[str, _DatasetEntry]:
        handle = _validate_handle_id(dataset_id, "dataset_id")
        entry = self._datasets.get(handle)
        if entry is not None:
            return handle, entry
        if self._dataset_store is None:
            raise KeyError(f"Unknown dataset_id {handle!r}.")
        stored = self._dataset_store.get(handle)
        if stored is None:
            raise KeyError(f"Unknown dataset_id {handle!r}.")
        specification = None
        if stored["specification_json"] is not None:
            try:
                from causaltwin.generic_ingestion import dataset_specification_from_json
                specification = dataset_specification_from_json(stored["specification_json"])
            except (TypeError, ValueError) as exc:
                raise DatasetStoreError(
                    f"Stored dataset {handle!r} has an invalid specification; upload it again."
                ) from exc
        data = stored["data"]
        fingerprint = compute_dataset_fingerprint(data)
        if fingerprint != stored["fingerprint"]:
            raise DatasetStoreError(f"Stored dataset {handle!r} failed its fingerprint check; upload it again.")
        entry = _DatasetEntry(
            dataset_id=handle, data=None, fingerprint=fingerprint, row_count=len(data),
            specification=specification, source_metadata=stored["source_metadata"],
        )
        self._datasets[handle] = entry
        self._current_dataset_id = handle
        return handle, entry

    def get_dataset_specification(self, dataset_id: str) -> DatasetSpecification | None:
        """Retrieve a dataset's explicitly registered specification, if it has one."""
        _, entry = self._resolve_dataset(dataset_id)
        return entry.specification

    def get_dataset_fingerprint(self, dataset_id: str) -> str:
        """Return the immutable fingerprint associated with a registered dataset."""
        _, entry = self._resolve_dataset(dataset_id)
        return entry.fingerprint

    def register_event_stream(self, dataset_id: str, stream: object) -> str:
        """Store event records separately and bind them to the exact dataset contract."""
        handle, entry = self._resolve_dataset(dataset_id)
        if entry.specification is None or entry.specification.events is None:
            raise ValueError("Dataset has no declared event specification.")
        stream_id = self._next_handle("evt", self._event_streams)
        self._event_streams[stream_id] = _EventStreamEntry(
            stream_id, handle, entry.fingerprint, entry.specification.identifier,
            entry.specification.version, copy.deepcopy(stream),
        )
        return stream_id

    def get_event_stream(self, dataset_id: str, stream_id: str) -> object:
        """Retrieve a separately stored stream after verifying dataset/spec provenance."""
        handle = _validate_handle_id(dataset_id, "dataset_id")
        stream_key = _validate_handle_id(stream_id, "event_stream_id")
        dataset = self._datasets.get(handle)
        if dataset is None and self._dataset_store is not None:
            _, dataset = self._resolve_dataset(handle)
        stream = self._event_streams.get(stream_key)
        if dataset is None:
            raise KeyError(f"Unknown dataset_id {handle!r}.")
        if stream is None:
            raise KeyError(f"Unknown event_stream_id {stream_key!r}.")
        if stream.dataset_id != handle or stream.dataset_fingerprint != dataset.fingerprint:
            raise ValueError("Event stream provenance does not match the dataset.")
        spec = dataset.specification
        if spec is None or stream.specification_identifier != spec.identifier or stream.specification_version != spec.version:
            raise ValueError("Event stream specification provenance does not match the registered dataset.")
        return copy.deepcopy(stream.stream)

    def register_graph_snapshot(self, dataset_id: str, snapshot: dict[str, object]) -> str:
        """Append an immutable, provenance-bound graph snapshot."""
        handle = _validate_handle_id(dataset_id, "dataset_id")
        dataset = self._datasets.get(handle)
        if dataset is None and self._dataset_store is not None:
            _, dataset = self._resolve_dataset(handle)
        if dataset is None:
            raise KeyError(f"Unknown dataset_id {handle!r}.")
        specification = dataset.specification
        if specification is None:
            raise ValueError("Graph snapshots require a registered DatasetSpec.")
        if snapshot.get("dataset_fingerprint") != dataset.fingerprint:
            raise ValueError("Snapshot dataset fingerprint does not match the registered dataset.")
        if snapshot.get("specification_identifier") != specification.identifier or snapshot.get("specification_version") != specification.version:
            raise ValueError("Snapshot specification provenance does not match the registered dataset.")
        frozen_payload = copy.deepcopy(snapshot)
        if self._graph_snapshot_store is None:
            snapshot_id = self._next_handle("snap", self._graph_snapshots)
        else:
            while True:
                snapshot_id = self._next_handle("snap", self._graph_snapshots)
                frozen_payload["snapshot_id"] = snapshot_id
                try:
                    self._graph_snapshot_store.insert(snapshot_id, frozen_payload)
                    break
                except DuplicateSnapshotIdError:
                    continue
        frozen_payload["snapshot_id"] = snapshot_id
        self._graph_snapshots[snapshot_id] = _GraphSnapshotEntry(
            snapshot_id=snapshot_id, dataset_id=handle, dataset_fingerprint=dataset.fingerprint,
            specification_identifier=specification.identifier,
            specification_version=specification.version,
            series_id=snapshot.get("series_id") if isinstance(snapshot.get("series_id"), str) else None,
            window_start_row=int(snapshot.get("window_start_row", 0)),
            window_end_row=int(snapshot.get("window_end_row", 0)),
            snapshot=frozen_payload,
        )
        return snapshot_id

    def get_graph_snapshot(self, dataset_id: str, snapshot_id: str) -> dict[str, object]:
        handle = _validate_handle_id(dataset_id, "dataset_id")
        snapshot_key = _validate_handle_id(snapshot_id, "snapshot_id")
        if self._graph_snapshot_store is not None:
            stored = self._graph_snapshot_store.get(handle, snapshot_key)
            if stored is None:
                raise KeyError(f"Unknown snapshot_id {snapshot_key!r} for dataset_id {handle!r}.")
            return stored
        dataset = self._datasets.get(handle)
        if dataset is None and self._dataset_store is not None:
            _, dataset = self._resolve_dataset(handle)
        entry = self._graph_snapshots.get(snapshot_key)
        if dataset is None:
            raise KeyError(f"Unknown dataset_id {handle!r}.")
        if entry is None:
            raise KeyError(f"Unknown snapshot_id {snapshot_key!r}.")
        if entry.dataset_id != handle or entry.dataset_fingerprint != dataset.fingerprint:
            raise ValueError("Snapshot does not belong to the current dataset fingerprint.")
        specification = dataset.specification
        if specification is None or entry.specification_identifier != specification.identifier or entry.specification_version != specification.version:
            raise ValueError("Snapshot does not belong to the current dataset specification version.")
        return copy.deepcopy(entry.snapshot)

    def list_graph_snapshots(self, dataset_id: str, *, series_id: str | None = None) -> tuple[dict[str, object], ...]:
        handle = _validate_handle_id(dataset_id, "dataset_id")
        if self._graph_snapshot_store is not None:
            return self._graph_snapshot_store.list(handle, series_id=series_id)
        self._resolve_dataset(handle)
        entries = [entry for entry in self._graph_snapshots.values() if entry.dataset_id == handle and (series_id is None or entry.series_id == series_id)]
        entries.sort(key=lambda entry: (entry.window_start_row, entry.window_end_row, entry.snapshot_id))
        return tuple(copy.deepcopy(entry.snapshot) for entry in entries)

    def register_simulator_scenario(
        self,
        dataset_id: str,
        *,
        configuration: dict[str, object],
        seed: int,
        n_observations: int,
    ) -> None:
        """Associate authorized simulator configuration with its registered dataset."""
        handle = _validate_handle_id(dataset_id, "dataset_id")
        self._resolve_dataset(handle)
        if not isinstance(configuration, dict):
            raise TypeError("configuration must be a dictionary.")
        if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
            raise ValueError("seed must be a non-negative integer.")
        if (
            isinstance(n_observations, bool)
            or not isinstance(n_observations, int)
            or n_observations <= 0
        ):
            raise ValueError("n_observations must be a positive integer.")
        if n_observations != self._datasets[handle].row_count:
            raise ValueError(
                "n_observations must match the registered simulator dataset row count."
            )
        self._simulator_scenarios[handle] = _SimulatorScenarioEntry(
            dataset_id=handle,
            configuration=copy.deepcopy(configuration),
            seed=seed,
            n_observations=n_observations,
        )

    def get_simulator_scenario(
        self, dataset_id: str | None = None
    ) -> dict[str, object]:
        """Resolve the selected simulator scenario without falling back across datasets."""
        if dataset_id is None:
            handle = self._current_dataset_id
            if handle is None:
                raise KeyError("No dataset is selected in this session.")
        else:
            handle = _validate_handle_id(dataset_id, "dataset_id")
            self._resolve_dataset(handle)

        scenario = self._simulator_scenarios.get(handle)
        if scenario is None:
            raise ValueError(
                f"dataset_id {handle!r} has no simulator scenario context."
            )
        return {
            "scenario_id": scenario.dataset_id,
            "configuration": copy.deepcopy(scenario.configuration),
            "seed": scenario.seed,
            "n_observations": scenario.n_observations,
        }

    def register_report(
        self,
        report: DiscoveryReport,
        *,
        dataset_id: str,
        report_id: str | None = None,
        reuse_identical: bool = False,
    ) -> str:
        """Register a DiscoveryReport linked to its source `dataset_id`."""
        if not isinstance(report, DiscoveryReport):
            raise TypeError("report must be a DiscoveryReport.")
        report_snapshot = copy.deepcopy(report)
        ds_handle = _validate_handle_id(dataset_id, "dataset_id")
        _, ds_entry = self._resolve_dataset(ds_handle)
        data = self.get_dataset(ds_handle)

        validate_discovery_report(
            report_snapshot,
            row_count=len(data),
            data_columns=tuple(str(column) for column in data.columns),
            dataset_fingerprint=ds_entry.fingerprint,
        )

        # Integrated investigations may be repeated with the same inputs. Reuse
        # that exact report so its deterministic PartialSCM keeps valid lineage.
        # Explicitly supplied report IDs retain the registry's strict semantics.
        if reuse_identical and report_id is None:
            report_payload = report_snapshot.to_dict()
            for existing in self._reports.values():
                if (
                    existing.dataset_id == ds_handle
                    and existing.report.to_dict() == report_payload
                ):
                    return existing.report_id

        handle = (
            self._next_handle("rep", self._reports)
            if report_id is None
            else _validate_handle_id(report_id, "report_id")
        )
        if handle in self._reports:
            raise ValueError(f"Duplicate report_id {handle!r}.")

        self._reports[handle] = _ReportEntry(
            report_id=handle, dataset_id=ds_handle, report=report_snapshot
        )
        return handle

    def get_report(
        self, report_id: str, *, dataset_id: str | None = None
    ) -> DiscoveryReport:
        """Retrieve a DiscoveryReport, optionally verifying its parent `dataset_id`."""
        handle = _validate_handle_id(report_id, "report_id")
        entry = self._reports.get(handle)
        if entry is None:
            raise KeyError(f"Unknown report_id {handle!r}.")
        if dataset_id is not None:
            ds_handle = _validate_handle_id(dataset_id, "dataset_id")
            if entry.dataset_id != ds_handle:
                raise ValueError(
                    f"report_id {handle!r} belongs to dataset_id {entry.dataset_id!r}, not {ds_handle!r}."
                )
        return copy.deepcopy(entry.report)

    def register_scm(
        self,
        scm: PartialSCM,
        *,
        dataset_id: str,
        report_id: str,
        model_id: str | None = None,
    ) -> str:
        """Register a PartialSCM linked to its source `dataset_id` and `report_id`."""
        if not isinstance(scm, PartialSCM):
            raise TypeError("scm must be a PartialSCM.")
        ds_handle = _validate_handle_id(dataset_id, "dataset_id")
        rep_handle = _validate_handle_id(report_id, "report_id")

        _, ds_entry = self._resolve_dataset(ds_handle)
        rep_entry = self._reports.get(rep_handle)
        if rep_entry is None:
            raise KeyError(f"Unknown report_id {rep_handle!r}.")

        if rep_entry.dataset_id != ds_handle:
            raise ValueError(
                f"report_id {rep_handle!r} is linked to dataset_id {rep_entry.dataset_id!r}, not {ds_handle!r}."
            )
        if scm.data_provenance.dataset_fingerprint != ds_entry.fingerprint:
            raise ValueError(
                f"PartialSCM dataset_fingerprint does not match dataset_id {ds_handle!r}."
            )
        rep = rep_entry.report
        validate_discovery_scm_consistency(
            rep,
            scm,
            dataset_fingerprint=ds_entry.fingerprint,
        )

        intrinsic_model_id = _validate_handle_id(scm.model_id, "model_id")
        if model_id is not None:
            requested_model_id = _validate_handle_id(model_id, "model_id")
            if requested_model_id != intrinsic_model_id:
                raise ValueError(
                    f"model_id {requested_model_id!r} must match PartialSCM.model_id "
                    f"{intrinsic_model_id!r}."
                )
        handle = intrinsic_model_id
        if handle in self._scms:
            raise ValueError(f"Duplicate model_id {handle!r}.")

        self._scms[handle] = _SCMEntry(
            model_id=handle,
            dataset_id=ds_handle,
            report_id=rep_handle,
            scm=scm,
        )
        return handle

    def get_scm(
        self,
        model_id: str,
        *,
        dataset_id: str | None = None,
        report_id: str | None = None,
    ) -> PartialSCM:
        """Retrieve a PartialSCM, optionally verifying its parent `dataset_id` and `report_id`."""
        handle = _validate_handle_id(model_id, "model_id")
        entry = self._scms.get(handle)
        if entry is None:
            raise KeyError(f"Unknown model_id {handle!r}.")
        if dataset_id is not None:
            ds_handle = _validate_handle_id(dataset_id, "dataset_id")
            if entry.dataset_id != ds_handle:
                raise ValueError(
                    f"model_id {handle!r} belongs to dataset_id {entry.dataset_id!r}, not {ds_handle!r}."
                )
        if report_id is not None:
            rep_handle = _validate_handle_id(report_id, "report_id")
            if entry.report_id != rep_handle:
                raise ValueError(
                    f"model_id {handle!r} belongs to report_id {entry.report_id!r}, not {rep_handle!r}."
                )
        return entry.scm

    def register_identification(
        self,
        result: InterventionIdentificationResult,
        *,
        model_id: str,
        report_id: str,
        identification_id: str | None = None,
    ) -> str:
        """Register an InterventionIdentificationResult linked to its `model_id` and `report_id`."""
        if not isinstance(result, InterventionIdentificationResult):
            raise TypeError("result must be an InterventionIdentificationResult.")
        result_snapshot = copy.deepcopy(result)
        scm_handle = _validate_handle_id(model_id, "model_id")
        rep_handle = _validate_handle_id(report_id, "report_id")

        scm_entry = self._scms.get(scm_handle)
        if scm_entry is None:
            raise KeyError(f"Unknown model_id {scm_handle!r}.")
        rep_entry = self._reports.get(rep_handle)
        if rep_entry is None:
            raise KeyError(f"Unknown report_id {rep_handle!r}.")

        if scm_entry.report_id != rep_handle:
            raise ValueError(
                f"model_id {scm_handle!r} is linked to report_id {scm_entry.report_id!r}, not {rep_handle!r}."
            )
        if result_snapshot.model_id != scm_entry.scm.model_id:
            raise ValueError(
                f"InterventionIdentificationResult.model_id ({result_snapshot.model_id!r}) does not match "
                f"PartialSCM.model_id ({scm_entry.scm.model_id!r})."
            )
        if (
            result_snapshot.treatment not in rep_entry.report.variables
            or result_snapshot.outcome not in rep_entry.report.variables
        ):
            raise ValueError(
                f"Identification variables ({result_snapshot.treatment!r}, {result_snapshot.outcome!r}) are not in report_id {rep_handle!r}."
            )

        handle = (
            self._next_handle("id", self._identifications)
            if identification_id is None
            else _validate_handle_id(identification_id, "identification_id")
        )
        if handle in self._identifications:
            raise ValueError(f"Duplicate identification_id {handle!r}.")

        self._identifications[handle] = _IdentificationEntry(
            identification_id=handle,
            model_id=scm_handle,
            report_id=rep_handle,
            dataset_id=scm_entry.dataset_id,
            result=result_snapshot,
        )
        return handle

    def get_identification(
        self,
        identification_id: str,
        *,
        model_id: str | None = None,
        report_id: str | None = None,
        dataset_id: str | None = None,
    ) -> InterventionIdentificationResult:
        """Retrieve an InterventionIdentificationResult, optionally verifying lineage handles."""
        handle = _validate_handle_id(identification_id, "identification_id")
        entry = self._identifications.get(handle)
        if entry is None:
            raise KeyError(f"Unknown identification_id {handle!r}.")
        if model_id is not None:
            scm_handle = _validate_handle_id(model_id, "model_id")
            if entry.model_id != scm_handle:
                raise ValueError(
                    f"identification_id {handle!r} belongs to model_id {entry.model_id!r}, not {scm_handle!r}."
                )
        if report_id is not None:
            rep_handle = _validate_handle_id(report_id, "report_id")
            if entry.report_id != rep_handle:
                raise ValueError(
                    f"identification_id {handle!r} belongs to report_id {entry.report_id!r}, not {rep_handle!r}."
                )
        if dataset_id is not None:
            ds_handle = _validate_handle_id(dataset_id, "dataset_id")
            if entry.dataset_id != ds_handle:
                raise ValueError(
                    f"identification_id {handle!r} belongs to dataset_id {entry.dataset_id!r}, not {ds_handle!r}."
                )
        return copy.deepcopy(entry.result)

    def list_handles(self) -> dict[str, tuple[str, ...]]:
        """Return registered opaque handle IDs grouped by artifact type."""
        dataset_ids = set(self._datasets)
        if self._dataset_store is not None:
            dataset_ids.update(self._dataset_store.list_ids())
        return {
            "dataset_ids": tuple(sorted(dataset_ids)),
            "report_ids": tuple(self._reports.keys()),
            "model_ids": tuple(self._scms.keys()),
            "identification_ids": tuple(self._identifications.keys()),
        }
