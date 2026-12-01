"""Tests for the minimal CausalTwin MCP server foundation."""

from __future__ import annotations

import asyncio
import ast
import importlib
import os
from pathlib import Path
import subprocess
import sys

import pytest

from causaltwin.mcp import server as server_module


def _call_tool(server, arguments: dict[str, object]):
    return asyncio.run(server.call_tool("load_telemetry", arguments))


def _structured_result(result) -> dict[str, object]:
    assert isinstance(result, tuple)
    assert len(result) == 2
    structured = result[1]
    assert isinstance(structured, dict)
    return structured


def test_server_construction_name_and_registry_isolation() -> None:
    from causaltwin.mcp.session import SessionRegistry

    first = server_module.create_server()
    second = server_module.create_server()

    assert first.name == "causaltwin"
    assert second.name == "causaltwin"
    assert isinstance(first.session_registry, SessionRegistry)
    assert isinstance(second.session_registry, SessionRegistry)
    assert first.session_registry is not second.session_registry


def test_load_telemetry_csv_returns_registered_metadata(tmp_path) -> None:
    from causaltwin.scm.builder import compute_dataset_fingerprint

    csv_path = tmp_path / "readings.csv"
    csv_path.write_text(
        "machine_load,temperature,failure\n0.5,65.2,0\n0.7,79.1,1\n",
        encoding="utf-8",
    )
    server = server_module.create_server()

    tools = asyncio.run(server.list_tools())
    assert [tool.name for tool in tools] == ["load_telemetry"]
    metadata = _structured_result(
        _call_tool(server, {"source": "csv", "path": str(csv_path)})
    )

    registered = server.session_registry.get_dataset(metadata["dataset_id"])
    assert metadata == {
        "dataset_id": metadata["dataset_id"],
        "row_count": 2,
        "columns": ["machine_load", "temperature", "failure"],
        "dtypes": {
            "machine_load": "float64",
            "temperature": "float64",
            "failure": "int64",
        },
        "dataset_fingerprint": compute_dataset_fingerprint(registered),
    }
    assert len(registered) == 2
    assert list(registered.columns) == metadata["columns"]
    assert "data" not in metadata


def test_load_telemetry_csv_rejects_missing_and_invalid_sources(tmp_path) -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    with pytest.raises(ToolError, match="source"):
        _call_tool(server, {})
    with pytest.raises(ToolError, match="source"):
        _call_tool(server, {"source": "unknown"})
    with pytest.raises(ToolError, match="path is required"):
        _call_tool(server, {"source": "csv"})
    with pytest.raises(ToolError, match="does not exist"):
        _call_tool(server, {"source": "csv", "path": str(tmp_path / "missing.csv")})


def test_load_telemetry_csv_rejects_non_csv_and_non_observable_columns(tmp_path) -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    text_path = tmp_path / "readings.txt"
    text_path.write_text("machine_load\n0.5\n", encoding="utf-8")
    with pytest.raises(ToolError, match="\\.csv"):
        _call_tool(server, {"source": "csv", "path": str(text_path)})

    for column in ("internal_stress", "operator_note"):
        csv_path = tmp_path / f"{column}.csv"
        csv_path.write_text(f"machine_load,{column}\n0.5,1\n", encoding="utf-8")
        with pytest.raises(ToolError, match="unsupported columns"):
            _call_tool(server, {"source": "csv", "path": str(csv_path)})

    with pytest.raises(ToolError, match="not a URL"):
        _call_tool(server, {"source": "csv", "path": "https://example.test/data.csv"})


def test_load_telemetry_simulator_returns_observables_and_unique_handles() -> None:
    server = server_module.create_server()
    first = _structured_result(
        _call_tool(
            server,
            {"source": "simulator", "sample_count": 12, "seed": 23},
        )
    )
    second = _structured_result(
        _call_tool(
            server,
            {"source": "simulator", "sample_count": 12, "seed": 23},
        )
    )

    assert first["dataset_id"] != second["dataset_id"]
    assert first["row_count"] == 12
    assert first["columns"] == [
        "machine_load_setpoint",
        "machine_load",
        "coolant_setpoint",
        "coolant_flow",
        "temperature",
        "vibration",
        "pressure",
        "failure",
    ]
    assert set(first) == {
        "dataset_id",
        "row_count",
        "columns",
        "dtypes",
        "dataset_fingerprint",
    }
    data = server.session_registry.get_dataset(first["dataset_id"])
    assert list(data.columns) == first["columns"]
    assert not {
        "internal_stress",
        "failure_probability",
        "coolant_coefficient",
        "regime",
        "timestep",
    }.intersection(data.columns)


def test_load_telemetry_rejects_invalid_simulator_parameters() -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    with pytest.raises(ToolError, match="positive integer"):
        _call_tool(server, {"source": "simulator", "sample_count": 0})
    with pytest.raises(ToolError, match="non-negative integer"):
        _call_tool(server, {"source": "simulator", "seed": -1})
    with pytest.raises(ToolError):
        _call_tool(server, {"source": "simulator", "sample_count": True})


def test_main_runs_stdio_transport(monkeypatch) -> None:
    transports: list[str] = []

    class FakeServer:
        def run(self, *, transport: str) -> None:
            transports.append(transport)

    monkeypatch.setattr(server_module, "create_server", lambda: FakeServer())

    server_module.main()

    assert transports == ["stdio"]


def test_importing_server_does_not_write_to_stdout(capsys) -> None:
    importlib.reload(server_module)

    captured = capsys.readouterr()
    assert captured.out == ""


def test_server_does_not_import_simulator_or_evaluation_modules() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    server_path = repository_root / "src" / "causaltwin" / "mcp" / "server.py"
    tree = ast.parse(server_path.read_text(encoding="utf-8"))
    forbidden = ("causaltwin.evaluation",)

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules = [node.module]
        else:
            continue
        assert not any(
            module == prefix or module.startswith(f"{prefix}.")
            for module in imported_modules
            for prefix in forbidden
        )

    simulator_method = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_simulate_telemetry"
    )
    assert any(
        isinstance(node, ast.ImportFrom)
        and node.module == "causaltwin.engine.simulator"
        for node in ast.walk(simulator_method)
    )

    env = os.environ.copy()
    src_path = str(repository_root / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (src_path, env.get("PYTHONPATH")))
    )
    subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                (
                    "import sys",
                    "import asyncio",
                    "from causaltwin.mcp.server import create_server",
                    "server = create_server()",
                    "server.session_registry",
                    "forbidden = {'causaltwin.engine.simulator', 'causaltwin.engine.ground_truth', 'causaltwin.evaluation'}",
                    "assert forbidden.isdisjoint(sys.modules), forbidden & sys.modules.keys()",
                    "asyncio.run(server.call_tool('load_telemetry', {'source': 'simulator', 'sample_count': 2, 'seed': 7}))",
                    "assert 'causaltwin.engine.simulator' in sys.modules",
                    "assert 'causaltwin.engine.ground_truth' in sys.modules",
                )
            ),
        ],
        cwd=repository_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
