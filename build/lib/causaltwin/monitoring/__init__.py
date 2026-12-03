"""Telemetry data-quality and regime-monitoring subpackage for CausalTwin."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from causaltwin.monitoring.data_quality import (
        SENSOR_COLUMNS,
        DataQualityConfig,
        DataQualityIssue,
        DataQualityReport,
        TelemetryQualityMonitor,
        default_operating_limits,
    )
    from causaltwin.monitoring.regime_monitor import (
        DEFAULT_MONITORED_COLUMNS,
        DistributionShiftFinding,
        RegimeMonitor,
        RegimeMonitorConfig,
        RegimeReport,
        RelationshipShiftFinding,
    )

_DATA_QUALITY_EXPORTS = {
    "SENSOR_COLUMNS",
    "DataQualityConfig",
    "DataQualityIssue",
    "DataQualityReport",
    "TelemetryQualityMonitor",
    "default_operating_limits",
}
_REGIME_MONITOR_EXPORTS = {
    "DEFAULT_MONITORED_COLUMNS",
    "DistributionShiftFinding",
    "RegimeMonitor",
    "RegimeMonitorConfig",
    "RegimeReport",
    "RelationshipShiftFinding",
}


def __getattr__(name: str) -> Any:
    if name in _DATA_QUALITY_EXPORTS:
        from causaltwin.monitoring import data_quality

        value = getattr(data_quality, name)
    elif name in _REGIME_MONITOR_EXPORTS:
        from causaltwin.monitoring import regime_monitor

        value = getattr(regime_monitor, name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

    globals()[name] = value
    return value

__all__ = [
    "DEFAULT_MONITORED_COLUMNS",
    "SENSOR_COLUMNS",
    "DataQualityConfig",
    "DataQualityIssue",
    "DataQualityReport",
    "DistributionShiftFinding",
    "RegimeMonitor",
    "RegimeMonitorConfig",
    "RegimeReport",
    "RelationshipShiftFinding",
    "TelemetryQualityMonitor",
    "default_operating_limits",
]
