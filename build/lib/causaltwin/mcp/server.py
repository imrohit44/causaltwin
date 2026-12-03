"""Minimal stdio MCP server foundation for CausalTwin."""

from __future__ import annotations

from contextlib import contextmanager
from importlib import resources
import io
import json
import logging
import math
from pathlib import Path
import sys
import threading
from typing import TYPE_CHECKING, Annotated, Any, Generator, Literal

from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ResourceError, ToolError
from pydantic import Field, StrictBool, StrictFloat, StrictInt, StrictStr

if TYPE_CHECKING:
    import pandas as pd

    from causaltwin.engine.simulator import SimulatorConfig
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

_stdout_route_lock = threading.RLock()
_active_discovery_threads: dict[int, int] = {}


class _ThreadRoutedStdout(io.TextIOBase):
    """Route discovery-thread writes to stderr without diverting protocol writes."""

    def __init__(self, original: Any) -> None:
        self._original = original
        self._route_lock = _stdout_route_lock
        self._active_threads = _active_discovery_threads

    @property
    def closed(self) -> bool:
        return self._original.closed

    @property
    def encoding(self) -> str | None:
        return self._original.encoding

    @property
    def errors(self) -> str | None:
        return self._original.errors

    @property
    def buffer(self) -> Any:
        return self._original.buffer

    def write(self, text: str) -> int:
        with self._route_lock:
            is_discovery_thread = threading.get_ident() in self._active_threads
        destination = sys.stderr if is_discovery_thread else self._original
        return destination.write(text)

    def flush(self) -> None:
        if self.closed:
            return
        with self._route_lock:
            is_discovery_thread = threading.get_ident() in self._active_threads
        destination = sys.stderr if is_discovery_thread else self._original
        destination.flush()

    def fileno(self) -> int:
        return self._original.fileno()

    def isatty(self) -> bool:
        if self.closed:
            return False
        return self._original.isatty()


_discovery_stdout_router: _ThreadRoutedStdout | None = None


@contextmanager
def _route_discovery_stdout_to_stderr() -> Generator[None, None, None]:
    global _discovery_stdout_router

    thread_id = threading.get_ident()
    with _stdout_route_lock:
        if _discovery_stdout_router is None:
            _discovery_stdout_router = _ThreadRoutedStdout(sys.stdout)
            sys.stdout = _discovery_stdout_router
        elif sys.stdout is not _discovery_stdout_router:
            raise RuntimeError("sys.stdout changed while discovery output routing was active.")
        _active_discovery_threads[thread_id] = (
            _active_discovery_threads.get(thread_id, 0) + 1
        )

    try:
        yield
    finally:
        with _stdout_route_lock:
            active_count = _active_discovery_threads[thread_id] - 1
            if active_count:
                _active_discovery_threads[thread_id] = active_count
            else:
                del _active_discovery_threads[thread_id]
            if not _active_discovery_threads:
                if sys.stdout is _discovery_stdout_router:
                    sys.stdout = _discovery_stdout_router._original
                _discovery_stdout_router = None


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
            name="simulate_intervention",
            description=(
                "Compare paired baseline and intervention outcomes in the synthetic "
                "simulator. This tool never operates real equipment."
            ),
            structured_output=True,
        )(self._simulate_intervention)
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
        self.tool(
            name="discover_causal_graph",
            description="Discover a causal graph from a registered observable telemetry dataset.",
            structured_output=True,
        )(self._discover_causal_graph)
        self.tool(
            name="build_partial_scm",
            description="Build a conservative PartialSCM from a registered dataset and discovery report.",
            structured_output=True,
        )(self._build_partial_scm)
        self.tool(
            name="identify_intervention",
            description="Evaluate PAG-GAC identification for a treatment and outcome using registered artifacts.",
            structured_output=True,
        )(self._identify_intervention)
        self.tool(
            name="estimate_causal_effect",
            description="Estimate a supported total causal contrast from registered artifacts.",
            structured_output=True,
        )(self._estimate_causal_effect)
        self.tool(
            name="investigate_failure",
            description=(
                "Run a session-scoped failure investigation through existing "
                "quality, regime, discovery, identification, and estimation components, "
                "optionally including explicitly requested exploratory simulator experiments."
            ),
            structured_output=True,
        )(self._investigate_failure)
        self.resource(
            "causaltwin://datasets/{dataset_id}/reports/{report_id}/models/{model_id}/graph",
            name="causaltwin_graph",
            description=(
                "Read-only JSON containing the registered discovery report "
                "(graph nodes and PAG edges) and its corresponding PartialSCM. "
                "URI: causaltwin://datasets/{dataset_id}/reports/{report_id}/"
                "models/{model_id}/graph"
            ),
            mime_type="application/json",
        )(self._read_graph_resource)
        self.prompt(
            name="investigate_industrial_failure",
            title="Investigate an Industrial Failure",
            description=(
                "Guide an evidence-based failure investigation using registered "
                "CausalTwin telemetry, graph, SCM, identification, and estimation capabilities."
            ),
        )(self._investigate_industrial_failure)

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
        simulator_config = None
        simulator_seed = None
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
            simulator_config = self._load_simulator_config()
            simulator_seed = simulator_config.random_seed if seed is None else seed
            data = self._simulate_telemetry(
                sample_count, simulator_seed, config=simulator_config
            )
        else:
            raise ToolError("source must be either 'csv' or 'simulator'.")

        dataset_id = self.session_registry.register_dataset(data)
        if simulator_config is not None and simulator_seed is not None:
            self.session_registry.register_simulator_scenario(
                dataset_id,
                configuration=simulator_config.to_dict(),
                seed=simulator_seed,
                n_observations=int(len(data)),
            )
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
    def _load_simulator_config() -> SimulatorConfig:
        from causaltwin.engine.simulator import load_simulator_config

        config_resource = resources.files("causaltwin").joinpath(
            "configs", "simulator.yaml"
        )
        with resources.as_file(config_resource) as config_path:
            return load_simulator_config(config_path)

    @staticmethod
    def _simulate_telemetry(
        sample_count: int | None,
        seed: int | None,
        *,
        config: SimulatorConfig | None = None,
    ) -> pd.DataFrame:
        from causaltwin.engine.simulator import (
            OBSERVABLE_COLUMNS,
            FactorySimulator,
        )

        if config is None:
            config = CausalTwinServer._load_simulator_config()
        simulator = FactorySimulator(config, seed=seed)
        data = simulator.run(n_samples=sample_count)
        if tuple(data.columns) != OBSERVABLE_COLUMNS:
            raise RuntimeError(
                "FactorySimulator.run() returned columns that do not match "
                "OBSERVABLE_COLUMNS."
            )
        return data

    def _simulate_intervention(
        self,
        control_variable: StrictStr,
        intervention_value: StrictFloat,
        dataset_id: StrictStr | None = None,
        sample_count: StrictInt | None = None,
        seed: StrictInt | None = None,
    ) -> dict[str, Any]:
        if not control_variable:
            raise ToolError("control_variable must be a non-empty string.")
        if not math.isfinite(intervention_value):
            raise ToolError("intervention_value must be finite.")
        if sample_count is not None and sample_count <= 0:
            raise ToolError("sample_count must be a positive integer.")
        if seed is not None and seed < 0:
            raise ToolError("seed must be a non-negative integer.")

        try:
            scenario = self.session_registry.get_simulator_scenario(dataset_id)
        except KeyError as exc:
            raise ToolError(str(exc)) from exc
        except ValueError as exc:
            raise ToolError(str(exc)) from exc

        from causaltwin.engine.intervention_simulation import (
            simulate_intervention_comparison,
        )
        from causaltwin.engine.simulator import SimulatorConfig

        try:
            configuration = scenario["configuration"]
            if not isinstance(configuration, dict):
                raise TypeError("registered simulator configuration is invalid.")
            scenario_seed = scenario["seed"]
            scenario_n_observations = scenario["n_observations"]
            if (
                isinstance(scenario_seed, bool)
                or not isinstance(scenario_seed, int)
                or isinstance(scenario_n_observations, bool)
                or not isinstance(scenario_n_observations, int)
            ):
                raise TypeError("registered simulator seed or row count is invalid.")
            config = SimulatorConfig.from_dict(configuration)
            result = simulate_intervention_comparison(
                config,
                scenario_id=str(scenario["scenario_id"]),
                control_variable=control_variable,
                intervention_value=intervention_value,
                seed=scenario_seed if seed is None else seed,
                n_observations=(
                    scenario_n_observations
                    if sample_count is None
                    else sample_count
                ),
            )
        except (TypeError, ValueError) as exc:
            raise ToolError(f"Unable to simulate intervention: {exc}") from exc
        return result.to_dict()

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

    def _discover_causal_graph(
        self,
        dataset_id: StrictStr,
        algorithm: Literal["fci", "pc"] | None = None,
        ci_test: Literal["kci", "fisherz"] | None = None,
        alpha: StrictFloat | None = None,
        max_samples: StrictInt | None = None,
        seed: StrictInt | None = None,
        enforce_setpoint_tiers: StrictBool | None = None,
        min_failure_events: StrictInt | None = None,
        subsampling_strategy: Literal["uniform_random"] | None = None,
        start_row: Annotated[
            StrictInt,
            Field(
                ge=0,
                description="Inclusive non-negative positional row offset; defaults to 0.",
            ),
        ]
        | None = None,
        end_row: Annotated[
            StrictInt,
            Field(
                ge=0,
                description=(
                    "Exclusive non-negative positional row offset; defaults to the "
                    "dataset row count."
                ),
            ),
        ]
        | None = None,
        known_boundary_positions: Annotated[
            list[StrictInt],
            Field(
                description=(
                    "Optional known transition positions supplied by the caller, "
                    "each within [0, dataset row count]. A boundary strictly "
                    "inside the selected window counts as crossing; omitted means "
                    "boundary assessment is unavailable."
                )
            ),
        ]
        | None = None,
    ) -> dict[str, Any]:
        from causaltwin.discovery.config import DiscoveryConfig

        overrides = {
            "algorithm": algorithm,
            "ci_test": ci_test,
            "alpha": alpha,
            "max_samples": max_samples,
            "seed": seed,
            "enforce_setpoint_tiers": enforce_setpoint_tiers,
            "min_failure_events": min_failure_events,
            "subsampling_strategy": subsampling_strategy,
        }
        try:
            config = DiscoveryConfig(
                **{name: value for name, value in overrides.items() if value is not None}
            )
        except ValueError as exc:
            raise ToolError(f"Invalid discovery configuration: {exc}") from exc

        try:
            data = self.session_registry.get_dataset(dataset_id)
        except KeyError as exc:
            raise ToolError(f"Unknown dataset_id {dataset_id!r}.") from exc
        except ValueError as exc:
            raise ToolError(f"Invalid dataset_id {dataset_id!r}: {exc}") from exc

        with _route_discovery_stdout_to_stderr():
            from causaltwin.discovery.engine import CausalDiscoveryEngine

            try:
                report = CausalDiscoveryEngine(config).discover(
                    data,
                    start_row=start_row,
                    end_row=end_row,
                    known_boundary_positions=known_boundary_positions,
                )
            except ValueError as exc:
                raise ToolError(f"Discovery validation failed: {exc}") from exc

        report_id = self.session_registry.register_report(
            report, dataset_id=dataset_id
        )
        return {
            "dataset_id": dataset_id,
            "report_id": report_id,
            "report": report.to_dict(),
        }

    def _build_partial_scm(
        self,
        dataset_id: StrictStr,
        report_id: StrictStr,
        dataset_version: StrictStr | None = None,
        assumed_exogenous_roots: list[StrictStr] | None = None,
    ) -> dict[str, Any]:
        try:
            data = self.session_registry.get_dataset(dataset_id)
        except KeyError as exc:
            raise ToolError(f"Unknown dataset_id {dataset_id!r}.") from exc
        except ValueError as exc:
            raise ToolError(f"Invalid dataset_id {dataset_id!r}: {exc}") from exc

        try:
            report = self.session_registry.get_report(
                report_id, dataset_id=dataset_id
            )
        except KeyError as exc:
            raise ToolError(f"Unknown report_id {report_id!r}.") from exc
        except ValueError as exc:
            raise ToolError(
                f"Invalid report_id {report_id!r} for dataset_id {dataset_id!r}: {exc}"
            ) from exc

        from causaltwin.scm.builder import SCMBuilder

        try:
            scm = SCMBuilder().fit(
                data,
                report,
                dataset_version=dataset_version,
                assumed_exogenous_roots=tuple(assumed_exogenous_roots or ()),
            )
        except ValueError as exc:
            raise ToolError(f"Unable to build PartialSCM: {exc}") from exc

        try:
            model_id = self.session_registry.register_scm(
                scm,
                dataset_id=dataset_id,
                report_id=report_id,
            )
        except KeyError as exc:
            raise ToolError(f"Unable to register PartialSCM: {exc}") from exc
        except ValueError as exc:
            raise ToolError(f"Unable to register PartialSCM: {exc}") from exc

        return {
            "dataset_id": dataset_id,
            "report_id": report_id,
            "model_id": model_id,
            "scm": scm.to_dict(),
        }

    def _identify_intervention(
        self,
        dataset_id: StrictStr,
        report_id: StrictStr,
        model_id: StrictStr,
        treatment: StrictStr,
        outcome: StrictStr,
    ) -> dict[str, Any]:
        try:
            self.session_registry.get_dataset(dataset_id)
        except KeyError as exc:
            raise ToolError(f"Unknown dataset_id {dataset_id!r}.") from exc
        except ValueError as exc:
            raise ToolError(f"Invalid dataset_id {dataset_id!r}: {exc}") from exc

        try:
            report = self.session_registry.get_report(
                report_id, dataset_id=dataset_id
            )
        except KeyError as exc:
            raise ToolError(f"Unknown report_id {report_id!r}.") from exc
        except ValueError as exc:
            raise ToolError(
                f"Invalid report_id {report_id!r} for dataset_id {dataset_id!r}: {exc}"
            ) from exc

        try:
            scm = self.session_registry.get_scm(
                model_id,
                dataset_id=dataset_id,
                report_id=report_id,
            )
        except KeyError as exc:
            raise ToolError(f"Unknown model_id {model_id!r}.") from exc
        except ValueError as exc:
            raise ToolError(
                f"Invalid model_id {model_id!r} for the supplied dataset/report: {exc}"
            ) from exc

        if treatment == outcome:
            raise ToolError("treatment and outcome must be distinct variables.")
        unknown_variables = [
            variable
            for variable in (treatment, outcome)
            if variable not in report.variables
        ]
        if unknown_variables:
            raise ToolError(
                f"Unknown treatment/outcome variable(s) in report: {unknown_variables}."
            )

        from causaltwin.scm.identifier import InterventionIdentifier

        try:
            result = InterventionIdentifier().identify(
                scm, report, treatment, outcome
            )
        except ValueError as exc:
            raise ToolError(f"Intervention identification failed: {exc}") from exc

        try:
            identification_id = self.session_registry.register_identification(
                result,
                model_id=model_id,
                report_id=report_id,
            )
        except KeyError as exc:
            raise ToolError(
                f"Unable to register intervention identification: {exc}"
            ) from exc
        except ValueError as exc:
            raise ToolError(
                f"Unable to register intervention identification: {exc}"
            ) from exc

        return {
            "dataset_id": dataset_id,
            "report_id": report_id,
            "model_id": model_id,
            "identification_id": identification_id,
            "identification": result.to_dict(),
        }

    def _estimate_causal_effect(
        self,
        dataset_id: StrictStr,
        report_id: StrictStr,
        model_id: StrictStr,
        identification_id: StrictStr,
        target_value: StrictFloat,
        baseline_value: StrictFloat | None = None,
        single_regime_confirmed: StrictBool = False,
        temporal_continuity_confirmed: StrictBool = False,
    ) -> dict[str, Any]:
        try:
            data = self.session_registry.get_dataset(dataset_id)
        except KeyError as exc:
            raise ToolError(f"Unknown dataset_id {dataset_id!r}.") from exc
        except ValueError as exc:
            raise ToolError(f"Invalid dataset_id {dataset_id!r}: {exc}") from exc

        try:
            report = self.session_registry.get_report(
                report_id, dataset_id=dataset_id
            )
        except KeyError as exc:
            raise ToolError(f"Unknown report_id {report_id!r}.") from exc
        except ValueError as exc:
            raise ToolError(
                f"Invalid report_id {report_id!r} for dataset_id {dataset_id!r}: {exc}"
            ) from exc

        try:
            scm = self.session_registry.get_scm(
                model_id,
                dataset_id=dataset_id,
                report_id=report_id,
            )
        except KeyError as exc:
            raise ToolError(f"Unknown model_id {model_id!r}.") from exc
        except ValueError as exc:
            raise ToolError(
                f"Invalid model_id {model_id!r} for the supplied dataset/report: {exc}"
            ) from exc

        try:
            identification = self.session_registry.get_identification(
                identification_id,
                model_id=model_id,
                report_id=report_id,
                dataset_id=dataset_id,
            )
        except KeyError as exc:
            raise ToolError(
                f"Unknown identification_id {identification_id!r}."
            ) from exc
        except ValueError as exc:
            raise ToolError(
                f"Invalid identification_id {identification_id!r} for the supplied lineage: {exc}"
            ) from exc

        from causaltwin.scm.estimator import CausalEffectEstimator

        try:
            estimate = CausalEffectEstimator().estimate(
                data,
                identification,
                scm,
                target_value=target_value,
                baseline_value=baseline_value,
                single_regime_confirmed=single_regime_confirmed,
                temporal_continuity_confirmed=temporal_continuity_confirmed,
                discovery_report=report,
            )
        except ValueError as exc:
            raise ToolError(f"Unable to estimate causal effect: {exc}") from exc

        return {
            "dataset_id": dataset_id,
            "report_id": report_id,
            "model_id": model_id,
            "identification_id": identification_id,
            "estimate": estimate.to_dict(),
        }

    def _investigate_failure(
        self,
        treatment: StrictStr,
        outcome: StrictStr,
        dataset_id: Annotated[
            StrictStr,
            Field(
                description=(
                    "Optional registered dataset ID. When omitted, the most "
                    "recent dataset registered in this server session is used."
                )
            ),
        ]
        | None = None,
        start_row: Annotated[
            StrictInt,
            Field(ge=0, description="Inclusive discovery-window row offset."),
        ]
        | None = None,
        end_row: Annotated[
            StrictInt,
            Field(ge=0, description="Exclusive discovery-window row offset."),
        ]
        | None = None,
        known_boundary_positions: Annotated[
            list[StrictInt],
            Field(
                description=(
                    "Optional caller-supplied known boundary positions. Omission "
                    "means boundary assessment is unavailable; an empty list means "
                    "assessment was available and no positions were supplied."
                )
            ),
        ]
        | None = None,
        regime_reference_start: Annotated[
            StrictInt, Field(ge=0, description="Inclusive reference-window start.")
        ]
        | None = None,
        regime_reference_end: Annotated[
            StrictInt, Field(ge=0, description="Exclusive reference-window end.")
        ]
        | None = None,
        regime_current_start: Annotated[
            StrictInt, Field(ge=0, description="Inclusive current-window start.")
        ]
        | None = None,
        regime_current_end: Annotated[
            StrictInt, Field(ge=0, description="Exclusive current-window end.")
        ]
        | None = None,
        algorithm: Literal["fci", "pc"] | None = None,
        ci_test: Literal["kci", "fisherz"] | None = None,
        alpha: StrictFloat | None = None,
        max_samples: StrictInt | None = None,
        seed: StrictInt | None = None,
        target_value: StrictFloat | None = None,
        baseline_value: StrictFloat | None = None,
        single_regime_confirmed: Annotated[
            StrictBool,
            Field(
                description=(
                    "Explicit caller confirmation of a single regime in the "
                    "selected window. A STABLE monitor result does not imply this."
                )
            ),
        ] = False,
        temporal_continuity_confirmed: Annotated[
            StrictBool,
            Field(
                description=(
                    "Explicit caller confirmation that row order represents "
                    "temporal continuity for block-bootstrap use."
                )
            ),
        ] = False,
        simulator_interventions: Annotated[
            dict[StrictStr, StrictFloat],
            Field(
                description=(
                    "Optional explicit mapping of simulator-actionable control "
                    "names to proposed values. Omit to skip simulator experiments; "
                    "no values are selected automatically."
                )
            ),
        ]
        | None = None,
    ) -> dict[str, Any]:
        from causaltwin.mcp.investigation import investigate_failure

        for name, value in (
            ("target_value", target_value),
            ("baseline_value", baseline_value),
        ):
            if value is not None and not math.isfinite(value):
                raise ToolError(f"{name} must be finite.")

        with _route_discovery_stdout_to_stderr():
            return investigate_failure(
                self.session_registry,
                dataset_id=dataset_id,
                treatment=treatment,
                outcome=outcome,
                start_row=start_row,
                end_row=end_row,
                known_boundary_positions=known_boundary_positions,
                regime_reference_start=regime_reference_start,
                regime_reference_end=regime_reference_end,
                regime_current_start=regime_current_start,
                regime_current_end=regime_current_end,
                algorithm=algorithm,
                ci_test=ci_test,
                alpha=alpha,
                max_samples=max_samples,
                seed=seed,
                target_value=target_value,
                baseline_value=baseline_value,
                single_regime_confirmed=single_regime_confirmed,
                temporal_continuity_confirmed=temporal_continuity_confirmed,
                simulator_interventions=simulator_interventions,
            )

    def _read_graph_resource(
        self,
        dataset_id: StrictStr,
        report_id: StrictStr,
        model_id: StrictStr,
    ) -> str:
        try:
            self.session_registry.get_dataset(dataset_id)
        except KeyError as exc:
            raise ResourceError(f"Unknown dataset_id {dataset_id!r}.") from exc
        except ValueError as exc:
            raise ResourceError(f"Invalid dataset_id {dataset_id!r}: {exc}") from exc

        try:
            report = self.session_registry.get_report(
                report_id, dataset_id=dataset_id
            )
        except KeyError as exc:
            raise ResourceError(f"Unknown report_id {report_id!r}.") from exc
        except ValueError as exc:
            raise ResourceError(
                f"Invalid report_id {report_id!r} for dataset_id {dataset_id!r}: {exc}"
            ) from exc

        try:
            scm = self.session_registry.get_scm(
                model_id,
                dataset_id=dataset_id,
                report_id=report_id,
            )
        except KeyError as exc:
            raise ResourceError(f"Unknown model_id {model_id!r}.") from exc
        except ValueError as exc:
            raise ResourceError(
                f"Invalid model_id {model_id!r} for the supplied dataset/report: {exc}"
            ) from exc

        return json.dumps(
            {
                "dataset_id": dataset_id,
                "report_id": report_id,
                "model_id": model_id,
                "report": report.to_dict(),
                "scm": scm.to_dict(),
            },
            allow_nan=False,
            separators=(",", ":"),
        )

    def _investigate_industrial_failure(
        self,
        dataset_id: StrictStr,
        report_id: StrictStr,
        model_id: StrictStr,
    ) -> dict[str, str]:
        """Render a disciplined investigation workflow without invoking tools."""
        return {
            "role": "user",
            "content": f"""Investigate the reported industrial failure using these registered artifacts:
- dataset_id: {dataset_id}
- report_id: {report_id}
- model_id: {model_id}

Preserve this dataset/report/model lineage. Do not silently substitute artifact IDs. The registered tools are `load_telemetry`, `assess_data_quality`, `assess_regime_shift`, `discover_causal_graph`, `build_partial_scm`, `identify_intervention`, and `estimate_causal_effect`. Use the supplied artifacts by default; load new telemetry or rerun discovery only if explicitly requested, and clearly track any resulting new IDs.

Investigation workflow:
1. First call `assess_data_quality` with dataset_id `{dataset_id}`. Report its actual status and issues; qualify later conclusions if data quality is poor.
2. Assess regime stability with `assess_regime_shift` using explicit, zero-based half-open row windows `[start, end)`. Never invent window boundaries. If reference and current boundaries are not already supplied, ask the user for them before calling the tool.
3. Read the graph resource at `causaltwin://datasets/{dataset_id}/reports/{report_id}/models/{model_id}/graph`. Use its existing report and partial SCM serializations, including provenance. Treat `CIRCLE` endpoints and other PAG uncertainty as unresolved; never convert an ambiguous edge into a definite direction or add edges.
4. If the matching SCM is unavailable and the user wants it built, use `build_partial_scm` with the supplied dataset_id and report_id, then continue only with the returned model_id and its matching lineage.
5. Choose treatment and outcome only when the available report/SCM variables and investigation context support them. If the choice is unclear, ask the user. Call `identify_intervention` with dataset_id `{dataset_id}`, report_id `{report_id}`, model_id `{model_id}`, and the selected treatment and outcome.
6. Preserve the identifier's exact status and explanation. Request `estimate_causal_effect` only after an `IDENTIFIED` result, using its returned identification_id and the same dataset/report/model IDs. Do not interpret `UNSUPPORTED` as proof of non-identifiability.
7. Do not invent target or baseline values. Ask for a supported target_value when it is not provided or justified. Keep `single_regime_confirmed` and `temporal_continuity_confirmed` false unless the regime analysis and other evidence justify explicitly confirming them. Respect all estimator support checks and abstentions; never convert an abstention into a numeric estimate.

Interpretation and safety:
- Correlation is not causal evidence. Clearly separate associations and observational summaries from identified intervention effects.
- Never claim that a real-world intervention was executed. CausalTwin interventions are simulator-only; an estimated contrast is not an equipment command or action.
- Label built-in simulator data as synthetic, not real industrial validation. Do not infer the data source when provenance is unknown.
- Never invent sensor readings, regime windows, graph edges, or effect estimates, and do not expose raw telemetry values.
- Do not recommend changing real industrial equipment based solely on this analysis.
- Present findings, data and model assumptions, uncertainty, limitations, unsupported conclusions, and practical next investigative steps. Distinguish observed evidence from hypotheses and state what additional evidence would resolve uncertainty.""",
        }


def create_server() -> CausalTwinServer:
    """Construct a CausalTwin MCP server without starting its transport."""
    return CausalTwinServer()


def main() -> None:
    """Run the CausalTwin MCP server over stdio."""
    logging.basicConfig(stream=sys.stderr, level=logging.INFO)
    server = create_server()
    server.session_registry
    # Load native scientific dependencies before the stdio event loop starts.
    from causaltwin.discovery.engine import CausalDiscoveryEngine as _DiscoveryEngine

    server.run(transport="stdio")
