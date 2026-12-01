"""Minimal stdio MCP server foundation for CausalTwin."""

from __future__ import annotations

import logging
import sys
from typing import TYPE_CHECKING

from mcp.server.fastmcp import FastMCP

if TYPE_CHECKING:
    from causaltwin.mcp.session import SessionRegistry


class CausalTwinServer(FastMCP):
    """FastMCP server with a registry isolated to this server instance."""

    def __init__(self) -> None:
        super().__init__(name="causaltwin", log_level="INFO")
        self._session_registry: SessionRegistry | None = None

    @property
    def session_registry(self) -> SessionRegistry:
        """Return this server's lazily initialized session registry."""
        if self._session_registry is None:
            from causaltwin.mcp.session import SessionRegistry

            self._session_registry = SessionRegistry()
        return self._session_registry


def create_server() -> CausalTwinServer:
    """Construct a CausalTwin MCP server without starting its transport."""
    return CausalTwinServer()


def main() -> None:
    """Run the CausalTwin MCP server over stdio."""
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    create_server().run(transport="stdio")
