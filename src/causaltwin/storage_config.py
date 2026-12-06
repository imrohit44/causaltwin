"""Shared configuration checks for local SQLite persistence paths."""

from __future__ import annotations

import os
from pathlib import Path
import tempfile


RENDER_DATA_MOUNT = Path("/var/data")
RENDER_SQLITE_PATH_VARIABLES = (
    "CAUSALTWIN_DATASET_DB",
    "CAUSALTWIN_GRAPH_SNAPSHOT_DB",
    "CAUSALTWIN_ENGINEER_GRAPH_DB",
    "CAUSALTWIN_INVESTIGATION_DB",
    "CAUSALTWIN_PREDICTION_RUN_DB",
)
RENDER_EPHEMERAL_SQLITE_FLAG = "CAUSALTWIN_ALLOW_EPHEMERAL_SQLITE"
RENDER_EPHEMERAL_SQLITE_DIRECTORY = Path(tempfile.gettempdir()) / "causaltwin-ephemeral-sqlite"
_RENDER_EPHEMERAL_DATABASE_NAMES = {
    "CAUSALTWIN_DATASET_DB": "datasets.sqlite3",
    "CAUSALTWIN_GRAPH_SNAPSHOT_DB": "graph-snapshots.sqlite3",
    "CAUSALTWIN_ENGINEER_GRAPH_DB": "engineer-graphs.sqlite3",
    "CAUSALTWIN_INVESTIGATION_DB": "investigations.sqlite3",
    "CAUSALTWIN_PREDICTION_RUN_DB": "prediction-runs.sqlite3",
}


class PersistentStorageConfigurationError(RuntimeError):
    """Storage paths are missing, unsafe, or not on the required data mount."""


def render_ephemeral_sqlite_is_active() -> bool:
    """Whether Render explicitly opted into temporary storage with no paths set.

    This mode is intentionally non-durable. SQLite files live under the
    instance's temporary directory and can disappear on restart, redeployment,
    or instance replacement.
    """
    if os.environ.get("RENDER", "").strip().lower() != "true":
        return False
    opted_in = os.environ.get(RENDER_EPHEMERAL_SQLITE_FLAG, "").strip().lower() == "true"
    paths_configured = any(
        os.environ.get(name, "").strip() for name in RENDER_SQLITE_PATH_VARIABLES
    )
    return opted_in and not paths_configured


def _render_ephemeral_database_path(variable: str) -> Path:
    filename = _RENDER_EPHEMERAL_DATABASE_NAMES.get(variable)
    if filename is None:
        raise ValueError(f"Unknown CausalTwin SQLite path variable: {variable!r}.")
    directory = RENDER_EPHEMERAL_SQLITE_DIRECTORY
    try:
        directory.mkdir(parents=True, exist_ok=True)
        if not directory.is_dir() or not os.access(directory, os.W_OK):
            raise OSError("temporary directory is not writable")
    except OSError as exc:
        raise PersistentStorageConfigurationError(
            "Render ephemeral SQLite mode was enabled, but its temporary directory is unavailable."
        ) from exc
    return (directory / filename).resolve()


def resolve_sqlite_database_path(variable: str, local_default: Path) -> Path:
    """Resolve an explicit production path or a normal local application path.

    Render's non-mounted filesystem is ephemeral. By default, all five paths
    must be configured under the service's mounted ``/var/data`` disk. The
    explicit ``CAUSALTWIN_ALLOW_EPHEMERAL_SQLITE=true`` opt-in permits a
    temporary, non-durable fallback only when none of the five paths is set.
    """
    if os.environ.get("RENDER", "").strip().lower() == "true":
        if render_ephemeral_sqlite_is_active():
            return _render_ephemeral_database_path(variable)

        configured: dict[str, Path] = {}
        missing: list[str] = []
        for name in RENDER_SQLITE_PATH_VARIABLES:
            raw = os.environ.get(name)
            if raw is None or not raw.strip():
                missing.append(name)
            else:
                configured[name] = Path(raw).expanduser().resolve()
        if missing:
            raise PersistentStorageConfigurationError(
                "Render requires explicit persistent SQLite paths for: " + ", ".join(missing) + "."
            )

        mount = RENDER_DATA_MOUNT.resolve()
        outside_mount = [name for name, path in configured.items()
                         if path == mount or not path.is_relative_to(mount)]
        if outside_mount:
            raise PersistentStorageConfigurationError(
                "Render SQLite paths must be files under /var/data; invalid configuration: "
                + ", ".join(outside_mount) + "."
            )
        if len(set(configured.values())) != len(RENDER_SQLITE_PATH_VARIABLES):
            raise PersistentStorageConfigurationError(
                "Render SQLite paths must be distinct; observational and engineer prediction runs share only "
                "CAUSALTWIN_PREDICTION_RUN_DB."
            )
        if not mount.is_dir() or not os.path.ismount(str(mount)):
            raise PersistentStorageConfigurationError(
                "Render persistent storage is unavailable: /var/data is not mounted."
            )
        if not os.access(mount, os.W_OK):
            raise PersistentStorageConfigurationError("Render persistent storage at /var/data is not writable.")
        return configured[variable]

    raw = os.environ.get(variable)
    if raw is not None and raw.strip():
        return Path(raw).expanduser().resolve()
    return local_default.expanduser().resolve()
