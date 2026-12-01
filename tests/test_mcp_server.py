"""Tests for the minimal CausalTwin MCP server foundation."""

from __future__ import annotations

import ast
import importlib
import os
from pathlib import Path
import subprocess
import sys

from causaltwin.mcp import server as server_module


def test_server_construction_name_and_registry_isolation() -> None:
    from causaltwin.mcp.session import SessionRegistry

    first = server_module.create_server()
    second = server_module.create_server()

    assert first.name == "causaltwin"
    assert second.name == "causaltwin"
    assert isinstance(first.session_registry, SessionRegistry)
    assert isinstance(second.session_registry, SessionRegistry)
    assert first.session_registry is not second.session_registry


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
    forbidden = ("causaltwin.engine", "causaltwin.evaluation")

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
                    "from causaltwin.mcp.server import create_server",
                    "create_server().session_registry",
                    "forbidden = {",
                    "    'causaltwin.engine.simulator',",
                    "    'causaltwin.engine.ground_truth',",
                    "    'causaltwin.evaluation',",
                    "}",
                    "assert forbidden.isdisjoint(sys.modules), forbidden & sys.modules.keys()",
                )
            ),
        ],
        cwd=repository_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
