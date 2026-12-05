"""Shared configuration checks for local SQLite persistence paths."""

from __future__ import annotations

import os
from pathlib import Path


RENDER_DATA_MOUNT = Path("/var/data")
RENDER_SQLITE_PATH_VARIABLES = (
    "CAUSALTWIN_DATASET_DB",
    "CAUSALTWIN_GRAPH_SNAPSHOT_DB",
    "CAUSALTWIN_ENGINEER_GRAPH_DB",
    "CAUSALTWIN_INVESTIGATION_DB",
    "CAUSALTWIN_PREDICTION_RUN_DB",
)


class PersistentStorageConfigurationError(RuntimeError):
    """Production storage paths are missing, unsafe, or not on the data mount."""


def resolve_sqlite_database_path(variable: str, local_default: Path) -> Path:
    """Resolve an explicit production path or a normal local application path.

    Render's non-mounted filesystem is ephemeral. Do not silently use the
    platform home-directory defaults there: all durable SQLite files must be
    configured under the service's mounted ``/var/data`` disk.
    """
    if os.environ.get("RENDER", "").strip().lower() == "true":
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
