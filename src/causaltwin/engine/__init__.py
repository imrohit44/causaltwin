"""Simulation engine subpackage for CausalTwin."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from causaltwin.engine.ground_truth import (
        GroundTruthSpec,
        SimulatorGroundTruth,
        VariableMetadata,
    )

from causaltwin.engine.simulator import (
    EVENT_LOG_COLUMNS,
    OBSERVABLE_COLUMNS,
    CoolantCoefficientsConfig,
    EventsConfig,
    FactorySimulator,
    FailureModelConfig,
    OperatingLimitsConfig,
    SensorNoiseConfig,
    SimulatorConfig,
    StructuralEquationsConfig,
    load_simulator_config,
)


def __getattr__(name: str) -> Any:
    if name in {"GroundTruthSpec", "SimulatorGroundTruth", "VariableMetadata"}:
        from causaltwin.engine import ground_truth

        value = getattr(ground_truth, name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "EVENT_LOG_COLUMNS",
    "OBSERVABLE_COLUMNS",
    "CoolantCoefficientsConfig",
    "EventsConfig",
    "FactorySimulator",
    "FailureModelConfig",
    "GroundTruthSpec",
    "OperatingLimitsConfig",
    "SensorNoiseConfig",
    "SimulatorConfig",
    "SimulatorGroundTruth",
    "StructuralEquationsConfig",
    "VariableMetadata",
    "load_simulator_config",
]
