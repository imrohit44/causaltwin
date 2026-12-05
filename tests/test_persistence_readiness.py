from __future__ import annotations

from fastapi.testclient import TestClient

from api.server import app
from causaltwin.mcp.session import SessionRegistry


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
