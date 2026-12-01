"""Shared observable telemetry schema and operating limits."""

from __future__ import annotations

from dataclasses import dataclass

OBSERVABLE_COLUMNS: tuple[str, ...] = (
    "machine_load_setpoint",
    "machine_load",
    "coolant_setpoint",
    "coolant_flow",
    "temperature",
    "vibration",
    "pressure",
    "failure",
)


@dataclass(frozen=True)
class OperatingLimitsConfig:
    """Physical and operational bounds for simulated factory equipment."""

    load_min: float
    load_max: float
    coolant_flow_min: float
    coolant_flow_max: float
    temperature_max: float
    vibration_max: float
    pressure_max: float
    temperature_min: float = 20.0
    vibration_min: float = 0.1
    pressure_min: float = 10.0
