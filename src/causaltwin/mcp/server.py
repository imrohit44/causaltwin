"""Minimal stdio MCP server foundation for CausalTwin."""

from __future__ import annotations

import logging
from pathlib import Path
import sys
from typing import TYPE_CHECKING, Any, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from pydantic import StrictFloat, StrictInt, StrictStr

if TYPE_CHECKING:
    import pandas as pd

    from causaltwin.mcp.session import SessionRegistry

_PERMITTED_OBSERVABLE_COLUMNS = frozenset(
    {
        "machine_load_setpoint",
        "machine_load",
        "coolant_setpoint",
        "coolant_flow",
        "temperature",
        "vibration",
        "pressure",
        "failure",
    }
)


class CausalTwinServer(FastMCP):
    """FastMCP server with a registry isolated to this server instance."""

    def __init__(self) -> None:
        super().__init__(name="causaltwin", log_level="INFO")
        self._session_registry: SessionRegistry | None = None
        self.tool(
            name="load_telemetry",
            description="Load observable telemetry from a local CSV file or the built-in simulator.",
            structured_output=True,
        )(self._load_telemetry)
        self.tool(
            name="assess_data_quality",
            description="Assess the quality of a registered telemetry dataset without modifying it.",
            structured_output=True,
        )(self._assess_data_quality)
        self.tool(
            name="assess_regime_shift",
            description="Compare two explicit telemetry windows for statistical regime shifts.",
            structured_output=True,
        )(self._assess_regime_shift)

    @property
    def session_registry(self) -> SessionRegistry:
        """Return this server's lazily initialized session registry."""
        if self._session_registry is None:
            from causaltwin.mcp.session import SessionRegistry

            self._session_registry = SessionRegistry()
        return self._session_registry

    def _load_telemetry(
        self,
        source: Literal["csv", "simulator"],
        path: StrictStr | None = None,
        sample_count: StrictInt | None = None,
        seed: StrictInt | None = None,
    ) -> dict[str, Any]:
        if source == "csv":
            if path is None or not path:
                raise ToolError("path is required when source is 'csv'.")
            if sample_count is not None or seed is not None:
                raise ToolError(
                    "sample_count and seed are only valid when source is 'simulator'."
                )
            data = self._read_csv(path)
        elif source == "simulator":
            if path is not None:
                raise ToolError("path is only valid when source is 'csv'.")
            if sample_count is not None and sample_count <= 0:
                raise ToolError("sample_count must be a positive integer.")
            if seed is not None and seed < 0:
                raise ToolError("seed must be a non-negative integer.")
            data = self._simulate_telemetry(sample_count, seed)
        else:
            raise ToolError("source must be either 'csv' or 'simulator'.")

        dataset_id = self.session_registry.register_dataset(data)
        from causaltwin.scm.builder import compute_dataset_fingerprint

        return {
            "dataset_id": dataset_id,
            "row_count": int(len(data)),
            "columns": [str(column) for column in data.columns],
            "dtypes": {str(column): str(dtype) for column, dtype in data.dtypes.items()},
            "dataset_fingerprint": compute_dataset_fingerprint(data),
        }

    @staticmethod
    def _read_csv(path: str) -> pd.DataFrame:
        from urllib.parse import urlsplit

        parsed_path = urlsplit(path)
        is_windows_drive_path = (
            len(parsed_path.scheme) == 1
            and len(path) > 1
            and path[1] == ":"
        )
        if (parsed_path.scheme and not is_windows_drive_path) or parsed_path.netloc:
            raise ToolError("path must be a local filesystem path, not a URL.")
        if path.startswith(("\\\\", "//")):
            raise ToolError("network paths are not supported; provide a local CSV path.")

        csv_path = Path(path)
        if csv_path.suffix.lower() != ".csv":
            raise ToolError("path must refer to a .csv file.")
        if not csv_path.exists():
            raise ToolError(f"CSV file does not exist: {path!r}.")
        if not csv_path.is_file():
            raise ToolError(f"CSV path is not a file: {path!r}.")

        import pandas as pd

        try:
            data = pd.read_csv(csv_path)
        except (
            OSError,
            UnicodeDecodeError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
        ) as exc:
            raise ToolError(f"Unable to read CSV file {path!r}: {exc}") from exc

        if data.columns.has_duplicates:
            raise ToolError("CSV file contains duplicate column names.")
        unexpected_columns = sorted(
            str(column)
            for column in data.columns
            if str(column) not in _PERMITTED_OBSERVABLE_COLUMNS
        )
        if unexpected_columns:
            raise ToolError(
                f"CSV contains non-observable or unsupported columns: {unexpected_columns}."
            )
        return data

    @staticmethod
    def _simulate_telemetry(
        sample_count: int | None,
        seed: int | None,
    ) -> pd.DataFrame:
        from causaltwin.engine.simulator import (
            OBSERVABLE_COLUMNS,
            FactorySimulator,
            load_simulator_config,
        )

        config_path = Path(__file__).resolve().parents[3] / "configs" / "simulator.yaml"
        config = load_simulator_config(config_path)
        simulator = FactorySimulator(config, seed=seed)
        data = simulator.run(n_samples=sample_count)
        if tuple(data.columns) != OBSERVABLE_COLUMNS:
            raise RuntimeError(
                "FactorySimulator.run() returned columns that do not match "
                "OBSERVABLE_COLUMNS."
            )
        return data

    def _assess_data_quality(
        self,
        dataset_id: StrictStr,
        min_observations: StrictInt | None = None,
        constant_window: StrictInt | None = None,
        stale_repeat_threshold: StrictInt | None = None,
        max_example_indices: StrictInt | None = None,
    ) -> dict[str, Any]:
        from causaltwin.monitoring.data_quality import (
            DataQualityConfig,
            TelemetryQualityMonitor,
        )

        overrides = {
            "min_observations": min_observations,
            "constant_window": constant_window,
            "stale_repeat_threshold": stale_repeat_threshold,
            "max_example_indices": max_example_indices,
        }
        try:
            config = DataQualityConfig(
                **{name: value for name, value in overrides.items() if value is not None}
            )
        except ValueError as exc:
            raise ToolError(f"Invalid data-quality configuration: {exc}") from exc

        try:
            data = self.session_registry.get_dataset(dataset_id)
        except KeyError as exc:
            raise ToolError(f"Unknown dataset_id {dataset_id!r}.") from exc
        except ValueError as exc:
            raise ToolError(f"Invalid dataset_id {dataset_id!r}: {exc}") from exc

        report = TelemetryQualityMonitor(config).assess(data).to_dict()
        return {"dataset_id": dataset_id, **report}

    def _assess_regime_shift(
        self,
        dataset_id: StrictStr,
        reference_start: StrictInt,
        reference_end: StrictInt,
        current_start: StrictInt,
        current_end: StrictInt,
        columns: list[StrictStr] | None = None,
        min_observations: StrictInt | None = None,
        mean_shift_threshold: StrictFloat | None = None,
        std_change_threshold: StrictFloat | None = None,
        ks_stat_threshold: StrictFloat | None = None,
        correlation_change_threshold: StrictFloat | None = None,
    ) -> dict[str, Any]:
        try:
            data = self.session_registry.get_dataset(dataset_id)
        except KeyError as exc:
            raise ToolError(f"Unknown dataset_id {dataset_id!r}.") from exc
        except ValueError as exc:
            raise ToolError(f"Invalid dataset_id {dataset_id!r}: {exc}") from exc

        boundaries = (reference_start, reference_end, current_start, current_end)
        if any(boundary < 0 for boundary in boundaries):
            raise ToolError("Window boundaries must be non-negative row positions.")

        if reference_start >= reference_end:
            raise ToolError("Reference window must be non-empty with start < end.")
        if current_start >= current_end:
            raise ToolError("Current window must be non-empty with start < end.")

        row_count = len(data)
        if reference_end > row_count or current_end > row_count:
            raise ToolError(
                f"Window boundaries must be within dataset row positions [0, {row_count}]."
            )

        if not (
            reference_end <= current_start or current_end <= reference_start
        ):
            raise ToolError("Reference and current windows must not overlap.")

        from causaltwin.monitoring.regime_monitor import (
            RegimeMonitor,
            RegimeMonitorConfig,
        )

        overrides: dict[str, Any] = {}
        if columns is not None:
            overrides["columns"] = tuple(columns)
        if min_observations is not None:
            overrides["min_observations"] = min_observations
        if mean_shift_threshold is not None:
            overrides["mean_shift_threshold"] = mean_shift_threshold
        if std_change_threshold is not None:
            overrides["std_change_threshold"] = std_change_threshold
        if ks_stat_threshold is not None:
            overrides["ks_stat_threshold"] = ks_stat_threshold
        if correlation_change_threshold is not None:
            overrides["correlation_change_threshold"] = correlation_change_threshold

        try:
            config = RegimeMonitorConfig(**overrides)
        except ValueError as exc:
            raise ToolError(f"Invalid regime-monitor configuration: {exc}") from exc

        reference = data.iloc[reference_start:reference_end]
        current = data.iloc[current_start:current_end]
        report = RegimeMonitor(config).assess(reference, current).to_dict()
        return {
            "dataset_id": dataset_id,
            "reference_window": {
                "start": reference_start,
                "end": reference_end,
                "row_count": len(reference),
            },
            "current_window": {
                "start": current_start,
                "end": current_end,
                "row_count": len(current),
            },
            "report": report,
        }


def create_server() -> CausalTwinServer:
    """Construct a CausalTwin MCP server without starting its transport."""
    return CausalTwinServer()


def main() -> None:
    """Run the CausalTwin MCP server over stdio."""
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    create_server().run(transport="stdio")
