"""Regression checks for durable Render SQLite configuration."""

from __future__ import annotations

from pathlib import Path

import yaml

from causaltwin.dataset_store import default_dataset_database_path
from causaltwin.engineer_graph_store import default_engineer_graph_database_path
from causaltwin.investigation_store import default_investigation_database_path
from causaltwin.prediction_run_store import default_prediction_run_database_path
from causaltwin.snapshot_store import default_snapshot_database_path
from causaltwin.storage_config import (
    PersistentStorageConfigurationError,
    RENDER_SQLITE_PATH_VARIABLES,
)


def test_render_backend_preserves_service_commands_and_configures_unique_durable_database_paths(monkeypatch):
    config_path = Path(__file__).resolve().parents[1] / "render.yaml"
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    assert isinstance(config, dict)
    services = config.get("services")
    assert isinstance(services, list) and len(services) == 1
    service = services[0]

    assert service["name"] == "causaltwin-api"
    assert service["runtime"] == "python"
    assert service["buildCommand"] == "python -m pip install -e ."
    assert service["startCommand"] == "uvicorn api.server:app --host 0.0.0.0 --port $PORT --workers 1"
    assert service["healthCheckPath"] == "/api/ready"
    assert service["disk"] == {"name": "causaltwin-data", "mountPath": "/var/data", "sizeGB": 1}

    env = {item["key"]: item["value"] for item in service["envVars"]}
    expected = {
        "CAUSALTWIN_DATASET_DB": "/var/data/datasets.sqlite3",
        "CAUSALTWIN_GRAPH_SNAPSHOT_DB": "/var/data/graph-snapshots.sqlite3",
        "CAUSALTWIN_ENGINEER_GRAPH_DB": "/var/data/engineer-graphs.sqlite3",
        "CAUSALTWIN_INVESTIGATION_DB": "/var/data/investigations.sqlite3",
        "CAUSALTWIN_PREDICTION_RUN_DB": "/var/data/prediction-runs.sqlite3",
    }
    assert {key: env[key] for key in expected} == expected
    assert env["WEB_CONCURRENCY"] == "1"
    assert len(set(expected.values())) == len(expected)
    assert all(Path(value).parent == Path("/var/data") for value in expected.values())

    defaults = {
        "CAUSALTWIN_DATASET_DB": default_dataset_database_path,
        "CAUSALTWIN_GRAPH_SNAPSHOT_DB": default_snapshot_database_path,
        "CAUSALTWIN_ENGINEER_GRAPH_DB": default_engineer_graph_database_path,
        "CAUSALTWIN_INVESTIGATION_DB": default_investigation_database_path,
        "CAUSALTWIN_PREDICTION_RUN_DB": default_prediction_run_database_path,
    }
    for variable, path_getter in defaults.items():
        monkeypatch.setenv(variable, expected[variable])
        assert path_getter() == Path(expected[variable]).resolve()


def _configure_render_storage(monkeypatch, mount: Path) -> dict[str, Path]:
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setattr("causaltwin.storage_config.RENDER_DATA_MOUNT", mount)
    mount.mkdir(parents=True, exist_ok=True)
    monkeypatch.setattr("causaltwin.storage_config.os.path.ismount", lambda _path: True)
    configured = {}
    for index, variable in enumerate(RENDER_SQLITE_PATH_VARIABLES):
        path = mount / f"store-{index}.sqlite3"
        monkeypatch.setenv(variable, str(path))
        configured[variable] = path.resolve()
    return configured


def test_render_paths_do_not_fall_back_to_ephemeral_home_defaults(tmp_path, monkeypatch):
    mount = tmp_path / "persistent"
    configured = _configure_render_storage(monkeypatch, mount)
    monkeypatch.delenv("CAUSALTWIN_INVESTIGATION_DB")

    try:
        default_dataset_database_path()
    except PersistentStorageConfigurationError as exc:
        assert "CAUSALTWIN_INVESTIGATION_DB" in str(exc)
    else:
        raise AssertionError("Render storage silently accepted a missing database path")

    monkeypatch.setenv("CAUSALTWIN_INVESTIGATION_DB", str(configured["CAUSALTWIN_INVESTIGATION_DB"]))
    assert default_dataset_database_path() == configured["CAUSALTWIN_DATASET_DB"]


def test_render_paths_must_be_distinct_and_inside_the_mounted_disk(tmp_path, monkeypatch):
    mount = tmp_path / "persistent"
    configured = _configure_render_storage(monkeypatch, mount)
    monkeypatch.setenv("CAUSALTWIN_ENGINEER_GRAPH_DB", str(configured["CAUSALTWIN_DATASET_DB"]))
    try:
        default_dataset_database_path()
    except PersistentStorageConfigurationError as exc:
        assert "distinct" in str(exc)
    else:
        raise AssertionError("Render accepted colliding SQLite database paths")

    configured = _configure_render_storage(monkeypatch, mount)
    monkeypatch.setenv("CAUSALTWIN_DATASET_DB", str(tmp_path / "ephemeral.sqlite3"))
    try:
        default_dataset_database_path()
    except PersistentStorageConfigurationError as exc:
        assert "under /var/data" in str(exc)
    else:
        raise AssertionError("Render accepted a SQLite path outside the persistent mount")


def test_render_requires_the_persistent_mount_to_be_present(tmp_path, monkeypatch):
    _configure_render_storage(monkeypatch, tmp_path / "persistent")
    monkeypatch.setattr("causaltwin.storage_config.os.path.ismount", lambda _path: False)
    try:
        default_prediction_run_database_path()
    except PersistentStorageConfigurationError as exc:
        assert "not mounted" in str(exc)
    else:
        raise AssertionError("Render accepted an unmounted data directory")
