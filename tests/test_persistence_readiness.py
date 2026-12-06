from __future__ import annotations

from fastapi.testclient import TestClient

from api.server import app
from causaltwin.mcp.session import SessionRegistry
from causaltwin.storage_config import RENDER_SQLITE_PATH_VARIABLES


def test_health_is_liveness_and_readiness_checks_all_persistent_databases(tmp_path, monkeypatch):
    monkeypatch.delenv("RENDER", raising=False)
    paths = {
        "CAUSALTWIN_DATASET_DB": tmp_path / "datasets.sqlite3",
        "CAUSALTWIN_GRAPH_SNAPSHOT_DB": tmp_path / "snapshots.sqlite3",
        "CAUSALTWIN_ENGINEER_GRAPH_DB": tmp_path / "engineer.sqlite3",
        "CAUSALTWIN_INVESTIGATION_DB": tmp_path / "investigations.sqlite3",
        "CAUSALTWIN_PREDICTION_RUN_DB": tmp_path / "runs.sqlite3",
    }
    for variable, path in paths.items():
        monkeypatch.setenv(variable, str(path))
    app.state.session_registry = SessionRegistry()

    with TestClient(app) as client:
        assert client.get("/api/health").json() == {"status": "ok"}
        ready = client.get("/api/ready")
        assert ready.status_code == 200
        assert ready.json() == {"status": "ready", "persistence": "ready"}

        app.state.dataset_store.path = tmp_path / "missing-database.sqlite3"
        assert client.get("/api/health").status_code == 200
        unavailable = client.get("/api/ready")
        assert unavailable.status_code == 503
        assert unavailable.json()["persistence"] == "unavailable"


def test_render_ephemeral_opt_in_reports_non_durable_readiness(tmp_path, monkeypatch):
    monkeypatch.setenv("RENDER", "true")
    monkeypatch.setenv("CAUSALTWIN_ALLOW_EPHEMERAL_SQLITE", "true")
    for variable in RENDER_SQLITE_PATH_VARIABLES:
        monkeypatch.delenv(variable, raising=False)
    ephemeral_directory = tmp_path / "temporary" / "causaltwin"
    monkeypatch.setattr(
        "causaltwin.storage_config.RENDER_EPHEMERAL_SQLITE_DIRECTORY",
        ephemeral_directory,
    )
    monkeypatch.setattr(
        "causaltwin.storage_config.os.path.ismount",
        lambda _path: False,
    )
    app.state.session_registry = SessionRegistry()

    with TestClient(app) as client:
        response = client.get("/api/ready")
        assert response.status_code == 200
        assert response.json() == {"status": "ready", "persistence": "ephemeral"}
        paths = [
            app.state.dataset_store.path,
            app.state.graph_snapshot_store.path,
            app.state.engineer_graph_store.path,
            app.state.investigation_store.path,
            app.state.prediction_run_store.path,
        ]
        assert len({path.resolve() for path in paths}) == 5
        assert all(path.resolve().parent == ephemeral_directory.resolve() for path in paths)
