"""Standalone causal discovery package for CausalTwin."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from causaltwin.discovery.config import DiscoveryConfig
from causaltwin.discovery.models import (
    DiscoveredEdge,
    DiscoveryReport,
    EndpointMark,
    format_edge_notation,
)

if TYPE_CHECKING:
    from causaltwin.discovery.engine import (
        CONTINUOUS_DISCOVERY_COLUMNS,
        DISCOVERY_COLUMNS,
        CausalDiscoveryEngine,
        map_causal_learn_edge,
    )


def __getattr__(name: str) -> Any:
    if name in {
        "CONTINUOUS_DISCOVERY_COLUMNS",
        "DISCOVERY_COLUMNS",
        "CausalDiscoveryEngine",
        "map_causal_learn_edge",
    }:
        from causaltwin.discovery import engine

        value = getattr(engine, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "CONTINUOUS_DISCOVERY_COLUMNS",
    "DISCOVERY_COLUMNS",
    "CausalDiscoveryEngine",
    "DiscoveredEdge",
    "DiscoveryConfig",
    "DiscoveryReport",
    "EndpointMark",
    "format_edge_notation",
    "map_causal_learn_edge",
]
