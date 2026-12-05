"""Append-only SQLite persistence for investigation revisions and events."""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
import hashlib
import os
from pathlib import Path
import sqlite3
import uuid
from typing import Any

from causaltwin.investigation import (
    Investigation,
    InvestigationEvent,
    event_from_dict,
    investigation_from_dict,
)

_SCHEMA_VERSION = 1


class InvestigationStoreError(RuntimeError):
    """An investigation is corrupt or cannot be stored safely."""


class DuplicateInvestigationError(ValueError):
    """An investigation ID already exists."""


class DuplicateInvestigationEventError(ValueError):
    """An immutable investigation event ID already exists."""


class InvestigationRevisionError(ValueError):
    """An investigation update does not follow the current revision."""


def default_investigation_database_path() -> Path:
    configured = os.environ.get("CAUSALTWIN_INVESTIGATION_DB")
    if configured:
        return Path(configured).expanduser().resolve()
    if os.name == "nt":
        root = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        return (root / "CausalTwin" / "investigations.sqlite3").resolve()
    if os.sys.platform == "darwin":
        return (Path.home() / "Library" / "Application Support" / "CausalTwin" / "investigations.sqlite3").resolve()
    root = Path(os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    return (root / "causaltwin" / "investigations.sqlite3").expanduser().resolve()


def _strict_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ValueError("Investigation payload is not strict JSON serializable.") from exc


def _payload_fingerprint(value: Any) -> str:
    return hashlib.sha256(_strict_json(value).encode("utf-8")).hexdigest()


class InvestigationStore:
    """Durable store for immutable full-state revisions and append-only events.

    An investigation is created at revision 1. Updates must provide exactly the
    next revision and one event for that revision. Event-only records attach to
    the current revision. The identity and dataset lineage never change.
    """

    def __init__(self, database_path: str | Path | None = None) -> None:
        if database_path is not None and str(database_path) == ":memory:":
            raise ValueError("Investigation storage requires a filesystem database path, not :memory:.")
        self.path = Path(database_path).expanduser().resolve() if database_path is not None else default_investigation_database_path()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._initialize()
        except (OSError, sqlite3.Error) as exc:
            raise InvestigationStoreError("Could not initialize the investigation database.") from exc

    def _connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30, isolation_level=None)
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA busy_timeout = 30000")
        connection.execute("PRAGMA foreign_keys = ON")
        return connection

    def _initialize(self) -> None:
        with closing(self._connect()) as connection:
            connection.execute("PRAGMA journal_mode = WAL")
            connection.execute("PRAGMA synchronous = FULL")
            connection.execute("BEGIN IMMEDIATE")
            try:
                connection.execute("""CREATE TABLE IF NOT EXISTS investigation_store_meta (
                    singleton INTEGER PRIMARY KEY CHECK (singleton = 1),
                    schema_version INTEGER NOT NULL
                )""")
                row = connection.execute(
                    "SELECT schema_version FROM investigation_store_meta WHERE singleton = 1"
                ).fetchone()
                if row is None:
                    connection.execute(
                        "INSERT INTO investigation_store_meta(singleton, schema_version) VALUES (1, ?)",
                        (_SCHEMA_VERSION,),
                    )
                else:
                    raw = row["schema_version"]
                    try:
                        version = int(raw)
                    except (TypeError, ValueError, OverflowError) as exc:
                        raise InvestigationStoreError("Stored investigation schema version is invalid.") from exc
                    if isinstance(raw, bool) or not isinstance(raw, int):
                        cause = ValueError("schema_version metadata must be stored as an integer.")
                        raise InvestigationStoreError("Stored investigation schema version is invalid.") from cause
                    if version != _SCHEMA_VERSION:
                        raise InvestigationStoreError(
                            f"Unsupported investigation schema version {version}; expected {_SCHEMA_VERSION}."
                        )

                connection.execute("""CREATE TABLE IF NOT EXISTS investigations (
                    investigation_id TEXT PRIMARY KEY,
                    current_revision INTEGER NOT NULL CHECK (current_revision >= 1),
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    dataset_id TEXT NOT NULL,
                    dataset_fingerprint TEXT NOT NULL,
                    specification_id TEXT NOT NULL,
                    specification_version TEXT NOT NULL
                )""")
                connection.execute("""CREATE TABLE IF NOT EXISTS investigation_revisions (
                    investigation_id TEXT NOT NULL,
                    revision INTEGER NOT NULL CHECK (revision >= 1),
                    payload_json TEXT NOT NULL,
                    record_fingerprint TEXT NOT NULL,
                    PRIMARY KEY (investigation_id, revision),
                    FOREIGN KEY (investigation_id) REFERENCES investigations(investigation_id)
                )""")
                connection.execute("""CREATE TABLE IF NOT EXISTS investigation_events (
                    event_id TEXT PRIMARY KEY,
                    investigation_id TEXT NOT NULL,
                    revision INTEGER NOT NULL CHECK (revision >= 1),
                    event_type TEXT NOT NULL,
                    timestamp TEXT NOT NULL,
                    payload_json TEXT NOT NULL,
                    event_fingerprint TEXT NOT NULL,
                    FOREIGN KEY (investigation_id, revision)
                        REFERENCES investigation_revisions(investigation_id, revision)
                )""")
                connection.execute("CREATE INDEX IF NOT EXISTS idx_investigation_events_history ON investigation_events(investigation_id, revision, timestamp, event_id)")
                connection.execute("""CREATE TRIGGER IF NOT EXISTS investigation_revisions_no_update
                    BEFORE UPDATE ON investigation_revisions BEGIN
                    SELECT RAISE(ABORT, 'investigation revisions are immutable'); END""")
                connection.execute("""CREATE TRIGGER IF NOT EXISTS investigation_revisions_no_delete
                    BEFORE DELETE ON investigation_revisions BEGIN
                    SELECT RAISE(ABORT, 'investigation revisions are immutable'); END""")
                connection.execute("""CREATE TRIGGER IF NOT EXISTS investigation_events_no_update
                    BEFORE UPDATE ON investigation_events BEGIN
                    SELECT RAISE(ABORT, 'investigation events are immutable'); END""")
                connection.execute("""CREATE TRIGGER IF NOT EXISTS investigation_events_no_delete
                    BEFORE DELETE ON investigation_events BEGIN
                    SELECT RAISE(ABORT, 'investigation events are immutable'); END""")
                connection.commit()
            except Exception:
                connection.rollback()
                raise

    def close(self) -> None:
        """Close hook; each operation owns and closes its own SQLite connection."""

    @staticmethod
    def _insert_event(connection: sqlite3.Connection, event: InvestigationEvent) -> None:
        payload = _strict_json(event.to_dict())
        connection.execute(
            """INSERT INTO investigation_events(
                event_id, investigation_id, revision, event_type, timestamp, payload_json, event_fingerprint
            ) VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (event.event_id, event.investigation_id, event.revision, event.event_type, event.timestamp.isoformat(), payload, _payload_fingerprint(event.to_dict())),
        )

    @staticmethod
    def _new_created_event(investigation: Investigation, actor: str, source: str) -> InvestigationEvent:
        return InvestigationEvent(
            event_id=f"event_{uuid.uuid4().hex}",
            investigation_id=investigation.investigation_id,
            revision=1,
            event_type="INVESTIGATION_CREATED",
            timestamp=investigation.created_at,
            actor=actor,
            source=source,
            payload={"revision": 1},
            provenance={"origin": "investigation_store.create"},
        )

    def create(self, investigation: Investigation, *, actor: str = "system", source: str = "investigation_store") -> str:
        if not isinstance(investigation, Investigation):
            raise TypeError("investigation must be an Investigation.")
        if investigation.revision != 1:
            raise InvestigationRevisionError("A new investigation must begin at revision 1.")
        event = self._new_created_event(investigation, actor, source)
        payload = _strict_json(investigation.to_dict())
        try:
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    connection.execute(
                        """INSERT INTO investigations(
                            investigation_id, current_revision, created_at, updated_at,
                            dataset_id, dataset_fingerprint, specification_id, specification_version
                        ) VALUES (?, 1, ?, ?, ?, ?, ?, ?)""",
                        (investigation.investigation_id, investigation.created_at.isoformat(), investigation.updated_at.isoformat(),
                         investigation.dataset_id, investigation.dataset_fingerprint,
                         investigation.specification_id, investigation.specification_version),
                    )
                    connection.execute(
                        "INSERT INTO investigation_revisions(investigation_id, revision, payload_json, record_fingerprint) VALUES (?, 1, ?, ?)",
                        (investigation.investigation_id, payload, investigation.fingerprint),
                    )
                    self._insert_event(connection, event)
                    connection.commit()
                except sqlite3.IntegrityError as exc:
                    connection.rollback()
                    if "investigation_id" in str(exc).lower() or "unique constraint" in str(exc).lower():
                        raise DuplicateInvestigationError(
                            f"Investigation ID {investigation.investigation_id!r} already exists."
                        ) from exc
                    raise
                except Exception:
                    connection.rollback()
                    raise
            return investigation.investigation_id
        except (DuplicateInvestigationError, InvestigationRevisionError):
            raise
        except (sqlite3.Error, OSError) as exc:
            raise InvestigationStoreError("Could not create the investigation safely.") from exc

    def update(self, investigation: Investigation, event: InvestigationEvent) -> int:
        """Append the next full-state revision and its event atomically."""
        if not isinstance(investigation, Investigation) or not isinstance(event, InvestigationEvent):
            raise TypeError("update requires an Investigation and InvestigationEvent.")
        if investigation.investigation_id != event.investigation_id:
            raise InvestigationRevisionError("Investigation and event IDs must match.")
        if event.revision != investigation.revision:
            raise InvestigationRevisionError("The update event revision must match the investigation revision.")
        if investigation.revision <= 1 or event.event_type == "INVESTIGATION_CREATED":
            raise InvestigationRevisionError("Updates require a non-creation event at a later revision.")
        payload = _strict_json(investigation.to_dict())
        try:
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    head = connection.execute(
                        "SELECT * FROM investigations WHERE investigation_id = ?",
                        (investigation.investigation_id,),
                    ).fetchone()
                    if head is None:
                        raise KeyError(f"Unknown investigation_id {investigation.investigation_id!r}.")
                    expected = int(head["current_revision"]) + 1
                    if investigation.revision != expected:
                        raise InvestigationRevisionError(
                            f"Expected revision {expected}, got {investigation.revision}."
                        )
                    if (
                        investigation.created_at.isoformat() != head["created_at"]
                        or investigation.dataset_id != head["dataset_id"]
                        or investigation.dataset_fingerprint != head["dataset_fingerprint"]
                        or investigation.specification_id != head["specification_id"]
                        or investigation.specification_version != head["specification_version"]
                    ):
                        raise InvestigationRevisionError("Investigation identity and dataset lineage are immutable.")
                    if investigation.updated_at.isoformat() < head["updated_at"]:
                        raise InvestigationRevisionError("updated_at must not precede the latest stored revision.")
                    connection.execute(
                        "INSERT INTO investigation_revisions(investigation_id, revision, payload_json, record_fingerprint) VALUES (?, ?, ?, ?)",
                        (investigation.investigation_id, investigation.revision, payload, investigation.fingerprint),
                    )
                    self._insert_event(connection, event)
                    connection.execute(
                        "UPDATE investigations SET current_revision = ?, updated_at = ? WHERE investigation_id = ?",
                        (investigation.revision, investigation.updated_at.isoformat(), investigation.investigation_id),
                    )
                    connection.commit()
                except sqlite3.IntegrityError as exc:
                    connection.rollback()
                    if "event_id" in str(exc).lower() or "unique constraint failed: investigation_events" in str(exc).lower():
                        raise DuplicateInvestigationEventError(f"Event ID {event.event_id!r} already exists.") from exc
                    raise
                except Exception:
                    connection.rollback()
                    raise
            return investigation.revision
        except (KeyError, InvestigationRevisionError, DuplicateInvestigationEventError):
            raise
        except (sqlite3.Error, OSError) as exc:
            raise InvestigationStoreError("Could not append the investigation revision safely.") from exc

    def append_event(self, event: InvestigationEvent) -> str:
        """Append an event to the current revision without changing its snapshot."""
        if not isinstance(event, InvestigationEvent):
            raise TypeError("event must be an InvestigationEvent.")
        if event.event_type == "INVESTIGATION_CREATED":
            raise InvestigationRevisionError("INVESTIGATION_CREATED is generated only during create().")
        try:
            with closing(self._connect()) as connection:
                connection.execute("BEGIN IMMEDIATE")
                try:
                    row = connection.execute(
                        "SELECT current_revision FROM investigations WHERE investigation_id = ?",
                        (event.investigation_id,),
                    ).fetchone()
                    if row is None:
                        raise KeyError(f"Unknown investigation_id {event.investigation_id!r}.")
                    if event.revision != int(row["current_revision"]):
                        raise InvestigationRevisionError(
                            f"Event revision must equal current revision {row['current_revision']}."
                        )
                    self._insert_event(connection, event)
                    connection.commit()
                except sqlite3.IntegrityError as exc:
                    connection.rollback()
                    if "event_id" in str(exc).lower() or "unique constraint failed: investigation_events" in str(exc).lower():
                        raise DuplicateInvestigationEventError(f"Event ID {event.event_id!r} already exists.") from exc
                    raise
                except Exception:
                    connection.rollback()
                    raise
            return event.event_id
        except (KeyError, InvestigationRevisionError, DuplicateInvestigationEventError):
            raise
        except (sqlite3.Error, OSError) as exc:
            raise InvestigationStoreError("Could not append the investigation event safely.") from exc

    @staticmethod
    def _decode_investigation(payload_json: str, expected_fingerprint: str) -> Investigation:
        try:
            payload = json.loads(payload_json, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            if not isinstance(payload, dict):
                raise ValueError("Investigation payload must be an object.")
            investigation = investigation_from_dict(payload)
            if investigation.fingerprint != expected_fingerprint:
                raise ValueError("Investigation payload fingerprint does not match.")
            return investigation
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise InvestigationStoreError("Stored investigation record is corrupt or inconsistent.") from exc

    @staticmethod
    def _decode_event(payload_json: str, expected_fingerprint: str) -> InvestigationEvent:
        try:
            payload = json.loads(payload_json, parse_constant=lambda value: (_ for _ in ()).throw(ValueError(value)))
            if not isinstance(payload, dict):
                raise ValueError("Investigation event payload must be an object.")
            event = event_from_dict(payload)
            if _payload_fingerprint(event.to_dict()) != expected_fingerprint:
                raise ValueError("Investigation event payload fingerprint does not match.")
            return event
        except (json.JSONDecodeError, KeyError, TypeError, ValueError, OverflowError) as exc:
            raise InvestigationStoreError("Stored investigation event is corrupt or inconsistent.") from exc

    def get_revision(self, investigation_id: str, revision: int) -> Investigation | None:
        if isinstance(revision, bool) or not isinstance(revision, int) or revision < 1:
            raise ValueError("revision must be a positive integer.")
        try:
            with closing(self._connect()) as connection:
                row = connection.execute(
                    "SELECT payload_json, record_fingerprint FROM investigation_revisions WHERE investigation_id = ? AND revision = ?",
                    (investigation_id, revision),
                ).fetchone()
            return self._decode_investigation(row["payload_json"], row["record_fingerprint"]) if row is not None else None
        except InvestigationStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise InvestigationStoreError("Could not retrieve the investigation revision safely.") from exc

    def get(self, investigation_id: str) -> Investigation | None:
        try:
            with closing(self._connect()) as connection:
                head = connection.execute(
                    "SELECT * FROM investigations WHERE investigation_id = ?", (investigation_id,)
                ).fetchone()
                if head is None:
                    return None
                row = connection.execute(
                    "SELECT payload_json, record_fingerprint FROM investigation_revisions WHERE investigation_id = ? AND revision = ?",
                    (investigation_id, head["current_revision"]),
                ).fetchone()
            if row is None:
                raise InvestigationStoreError("Stored investigation head references a missing revision.")
            investigation = self._decode_investigation(row["payload_json"], row["record_fingerprint"])
            expected = {
                "investigation_id": investigation.investigation_id,
                "current_revision": investigation.revision,
                "created_at": investigation.created_at.isoformat(),
                "updated_at": investigation.updated_at.isoformat(),
                "dataset_id": investigation.dataset_id,
                "dataset_fingerprint": investigation.dataset_fingerprint,
                "specification_id": investigation.specification_id,
                "specification_version": investigation.specification_version,
            }
            if any(head[key] != value for key, value in expected.items()):
                raise InvestigationStoreError("Investigation head metadata does not match its latest revision.")
            return investigation
        except InvestigationStoreError:
            raise
        except (sqlite3.Error, OSError) as exc:
            raise InvestigationStoreError("Could not retrieve the investigation safely.") from exc

    def get_history(self, investigation_id: str) -> tuple[InvestigationEvent, ...]:
        try:
            with closing(self._connect()) as connection:
                exists = connection.execute(
                    "SELECT 1 FROM investigations WHERE investigation_id = ?", (investigation_id,)
                ).fetchone()
                if exists is None:
                    raise KeyError(f"Unknown investigation_id {investigation_id!r}.")
                rows = connection.execute(
                    "SELECT event_id, investigation_id, revision, event_type, timestamp, payload_json, event_fingerprint "
                    "FROM investigation_events WHERE investigation_id = ? "
                    "ORDER BY revision, timestamp, event_id",
                    (investigation_id,),
                ).fetchall()
            events: list[InvestigationEvent] = []
            for row in rows:
                event = self._decode_event(row["payload_json"], row["event_fingerprint"])
                if any(row[key] != getattr(event, attr) and not (key == "timestamp" and row[key] == event.timestamp.isoformat()) for key, attr in (
                    ("event_id", "event_id"), ("investigation_id", "investigation_id"),
                    ("revision", "revision"), ("event_type", "event_type"), ("timestamp", "timestamp"),
                )):
                    raise InvestigationStoreError("Investigation event columns do not match the event payload.")
                events.append(event)
            return tuple(events)
        except (KeyError, InvestigationStoreError):
            raise
        except (sqlite3.Error, OSError) as exc:
            raise InvestigationStoreError("Could not retrieve investigation history safely.") from exc
