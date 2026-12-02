"""Tests for the minimal CausalTwin MCP server foundation."""

from __future__ import annotations

import asyncio
import ast
import importlib
import json
import os
from pathlib import Path
import subprocess
import sys
import threading

import pytest

from causaltwin.mcp import server as server_module


def _call_tool(server, arguments: dict[str, object]):
    return asyncio.run(server.call_tool("load_telemetry", arguments))


def _call_simulation_tool(server, arguments: dict[str, object]):
    return asyncio.run(server.call_tool("simulate_intervention", arguments))


def _structured_result(result) -> dict[str, object]:
    assert isinstance(result, tuple)
    assert len(result) == 2
    structured = result[1]
    assert isinstance(structured, dict)
    return structured


def _quality_dataframe(n_rows: int = 40, *, invalid_temperature: bool = False):
    import numpy as np
    import pandas as pd

    positions = np.arange(n_rows)
    temperature = 40.0 + (positions % 25) * 1.5
    if invalid_temperature:
        temperature[5] = 987.654
    return pd.DataFrame(
        {
            "machine_load_setpoint": 0.2 + (positions % 20) * 0.02,
            "machine_load": 0.25 + (positions % 25) * 0.025,
            "coolant_setpoint": 10.0 + (positions % 15),
            "coolant_flow": 12.0 + (positions % 17),
            "temperature": temperature,
            "vibration": 1.0 + (positions % 10) * 0.2,
            "pressure": 30.0 + (positions % 30) * 3.0,
            "failure": positions % 2,
        },
        index=pd.RangeIndex(n_rows),
    )


def _call_quality_tool(server, arguments: dict[str, object]):
    return asyncio.run(server.call_tool("assess_data_quality", arguments))


def _call_regime_tool(server, arguments: dict[str, object]):
    return asyncio.run(server.call_tool("assess_regime_shift", arguments))


def _call_discovery_tool(server, arguments: dict[str, object]):
    return asyncio.run(server.call_tool("discover_causal_graph", arguments))


def _call_scm_tool(server, arguments: dict[str, object]):
    return asyncio.run(server.call_tool("build_partial_scm", arguments))


def _call_identification_tool(server, arguments: dict[str, object]):
    return asyncio.run(server.call_tool("identify_intervention", arguments))


def _call_estimate_tool(server, arguments: dict[str, object]):
    return asyncio.run(server.call_tool("estimate_causal_effect", arguments))


_GRAPH_RESOURCE_URI_TEMPLATE = (
    "causaltwin://datasets/{dataset_id}/reports/{report_id}/"
    "models/{model_id}/graph"
)


def _read_graph_resource(server, dataset_id: str, report_id: str, model_id: str):
    uri = _GRAPH_RESOURCE_URI_TEMPLATE.format(
        dataset_id=dataset_id,
        report_id=report_id,
        model_id=model_id,
    )
    return asyncio.run(server.read_resource(uri))


def _make_discovery_report(
    data, *, edges=(), status="SUCCESS", regime_label=None
):
    from causaltwin.discovery.models import DiscoveryReport

    return DiscoveryReport(
        status=status,
        algorithm="fci",
        ci_test="kci",
        alpha=0.05,
        n_rows_input=len(data),
        n_rows_used=len(data),
        variables=tuple(data.columns),
        edges=edges,
        sampling_strategy="uniform_random",
        subsampled=False,
        regime_label=regime_label,
        enforce_setpoint_tiers=False,
        assumptions=("Test report.",),
        limitations=("Test report only.",),
    )


def _register_graph_artifacts(server, data, *, report=None):
    from causaltwin.discovery.models import DiscoveredEdge
    from causaltwin.scm.builder import SCMBuilder

    if report is None:
        report = _make_discovery_report(
            data,
            edges=(
                DiscoveredEdge("V", "X", "CIRCLE", "ARROW", "V o-> X"),
                DiscoveredEdge("X", "Y", "CIRCLE", "CIRCLE", "X o-o Y"),
            ),
        )
    dataset_id = server.session_registry.register_dataset(data)
    report_id = server.session_registry.register_report(
        report, dataset_id=dataset_id
    )
    scm = SCMBuilder().fit(data, report)
    model_id = server.session_registry.register_scm(
        scm, dataset_id=dataset_id, report_id=report_id
    )
    return dataset_id, report_id, model_id, report, scm


def _identification_dataframe():
    import numpy as np
    import pandas as pd

    positions = np.arange(30, dtype=np.float64)
    return pd.DataFrame(
        {
            "V": np.sin(positions),
            "X": positions * 0.5 + np.cos(positions),
            "Y": positions * 1.5 + np.sin(positions * 0.25),
        }
    )


def _register_identification_artifacts(server, data, report):
    from causaltwin.scm.builder import SCMBuilder

    dataset_id = server.session_registry.register_dataset(data)
    report_id = server.session_registry.register_report(
        report, dataset_id=dataset_id
    )
    scm = SCMBuilder().fit(data, report)
    model_id = server.session_registry.register_scm(
        scm, dataset_id=dataset_id, report_id=report_id
    )
    return dataset_id, report_id, model_id


def _estimation_dataframe(n_rows: int = 150):
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(10)
    v = rng.normal(0.0, 1.0, size=n_rows)
    x = 2.0 + 0.5 * v + rng.normal(0.0, 1.0, size=n_rows)
    y = 0.5 + 1.5 * x + rng.normal(0.0, 0.2, size=n_rows)
    return pd.DataFrame(
        {"V": v, "X": x, "Y": y},
        index=pd.Index(
            np.arange(1000, 1000 + n_rows, dtype=np.int64),
            name="timestamp",
        ),
    )


def _register_estimation_artifacts(
    server,
    data,
    *,
    edges=None,
    report_status="SUCCESS",
    candidate_adjustment_set=(),
):
    from causaltwin.scm.builder import SCMBuilder
    from causaltwin.scm.identifier import InterventionIdentifier

    if edges is None:
        from causaltwin.discovery.models import DiscoveredEdge

        edges = (
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
        )
    report = _make_discovery_report(
        data,
        edges=edges,
        status=report_status,
    )
    dataset_id = server.session_registry.register_dataset(data)
    report_id = server.session_registry.register_report(
        report, dataset_id=dataset_id
    )
    scm = SCMBuilder().fit(data, report)
    model_id = server.session_registry.register_scm(
        scm, dataset_id=dataset_id, report_id=report_id
    )
    identification = InterventionIdentifier().identify(
        scm,
        report,
        "X",
        "Y",
        candidate_adjustment_set=candidate_adjustment_set,
    )
    identification_id = server.session_registry.register_identification(
        identification,
        model_id=model_id,
        report_id=report_id,
    )
    return dataset_id, report_id, model_id, identification_id


def _regime_dataframe(window_size: int = 40, *, shift: float = 0.0):
    import numpy as np
    import pandas as pd

    reference = np.random.default_rng(42).normal(50.0, 1.0, size=window_size)
    if window_size >= 30:
        reference[0] = 987.654
    current = reference.copy() + shift
    return pd.DataFrame(
        {"temperature": np.concatenate((reference, current))},
        index=pd.Index(
            np.arange(1000, 1000 + 2 * window_size, dtype=np.int64),
            name="sample",
        ),
    )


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
    assert [tool.name for tool in tools] == [
        "load_telemetry",
        "simulate_intervention",
        "assess_data_quality",
        "assess_regime_shift",
        "discover_causal_graph",
        "build_partial_scm",
        "identify_intervention",
        "estimate_causal_effect",
        "investigate_failure",
    ]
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
    scenario = server.session_registry.get_simulator_scenario(first["dataset_id"])
    assert scenario["scenario_id"] == first["dataset_id"]
    assert scenario["seed"] == 23
    assert scenario["n_observations"] == 12


def test_simulator_config_is_available_as_package_resource() -> None:
    from importlib import resources

    from causaltwin.engine.simulator import load_simulator_config

    config_resource = resources.files("causaltwin").joinpath(
        "configs", "simulator.yaml"
    )
    repository_config = (
        Path(__file__).resolve().parents[1] / "configs" / "simulator.yaml"
    )

    assert config_resource.is_file()
    assert config_resource.read_text(encoding="utf-8") == repository_config.read_text(
        encoding="utf-8"
    )
    with resources.as_file(config_resource) as config_path:
        config = load_simulator_config(config_path)

    assert config.n_observations == 10000
    assert config.regime_shift_timestep == 5000


def test_load_telemetry_rejects_invalid_simulator_parameters() -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    with pytest.raises(ToolError, match="positive integer"):
        _call_tool(server, {"source": "simulator", "sample_count": 0})
    with pytest.raises(ToolError, match="non-negative integer"):
        _call_tool(server, {"source": "simulator", "seed": -1})
    with pytest.raises(ToolError):
        _call_tool(server, {"source": "simulator", "sample_count": True})


def test_simulate_intervention_uses_registered_session_scenario() -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    with pytest.raises(ToolError, match="No dataset is selected"):
        _call_simulation_tool(
            server,
            {
                "control_variable": "coolant_setpoint",
                "intervention_value": 38.0,
            },
        )

    metadata = _structured_result(
        _call_tool(server, {"source": "simulator", "sample_count": 1000, "seed": 17})
    )
    result = _structured_result(
        _call_simulation_tool(
            server,
            {
                "control_variable": "coolant_setpoint",
                "intervention_value": 38.0,
            },
        )
    )
    assert result["scenario_id"] == metadata["dataset_id"]
    assert result["n_observations"] == 1000
    assert result["seed"] == 17
    assert result["simulation_only"] is True
    assert result["baseline_metrics"]["n_observations"] == 1000
    assert "ground_truth" not in result

    server.session_registry.register_dataset(_quality_dataframe())
    with pytest.raises(ToolError, match="no simulator scenario context"):
        _call_simulation_tool(
            server,
            {
                "control_variable": "coolant_setpoint",
                "intervention_value": 38.0,
            },
        )
    explicit = _structured_result(
        _call_simulation_tool(
            server,
            {
                "dataset_id": metadata["dataset_id"],
                "control_variable": "machine_load_setpoint",
                "intervention_value": 0.25,
                "sample_count": 1000,
                "seed": 17,
            },
        )
    )
    assert explicit["scenario_id"] == metadata["dataset_id"]


def test_simulate_intervention_rejects_invalid_and_cross_session_contexts() -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    first = server_module.create_server()
    second = server_module.create_server()
    metadata = _structured_result(
        _call_tool(first, {"source": "simulator", "sample_count": 100, "seed": 3})
    )
    arguments = {
        "dataset_id": metadata["dataset_id"],
        "control_variable": "coolant_setpoint",
        "intervention_value": 38.0,
    }
    with pytest.raises(ToolError, match="Unknown dataset_id"):
        _call_simulation_tool(second, arguments)

    for control_variable, value, message in (
        ("temperature", 50.0, "not permitted"),
        ("machine_load_setpoint", 2.0, "outside permitted range"),
    ):
        with pytest.raises(ToolError, match=message):
            _call_simulation_tool(
                first,
                {
                    "control_variable": control_variable,
                    "intervention_value": value,
                },
            )

    with pytest.raises(ToolError, match="non-negative integer"):
        _call_simulation_tool(
            first,
            {
                "control_variable": "coolant_setpoint",
                "intervention_value": 38.0,
                "seed": -1,
            },
        )
    with pytest.raises(ToolError, match="valid number"):
        _call_simulation_tool(
            first,
            {
                "control_variable": "coolant_setpoint",
                "intervention_value": True,
            },
        )

    tools = asyncio.run(first.list_tools())
    tool = next(tool for tool in tools if tool.name == "simulate_intervention")
    assert set(tool.inputSchema["properties"]) == {
        "control_variable",
        "intervention_value",
        "dataset_id",
        "sample_count",
        "seed",
    }
    assert set(tool.inputSchema["required"]) == {
        "control_variable",
        "intervention_value",
    }


def test_assess_data_quality_returns_report_for_pass_warning_and_fail() -> None:
    import pandas as pd

    from causaltwin.monitoring.data_quality import (
        DataQualityConfig,
        TelemetryQualityMonitor,
    )

    server = server_module.create_server()
    fixtures = (
        (_quality_dataframe(), "PASS"),
        (_quality_dataframe(10), "WARNING"),
        (_quality_dataframe(invalid_temperature=True), "FAIL"),
    )

    for data, expected_status in fixtures:
        original = data.copy(deep=True)
        dataset_id = server.session_registry.register_dataset(data)
        result = _structured_result(
            _call_quality_tool(server, {"dataset_id": dataset_id})
        )
        expected_report = TelemetryQualityMonitor(DataQualityConfig()).assess(
            original
        ).to_dict()

        json_safe_report = json.loads(json.dumps(expected_report))
        assert result == {"dataset_id": dataset_id, **json_safe_report}
        assert result["status"] == expected_status
        assert set(result) == {
            "dataset_id",
            "status",
            "n_rows",
            "n_issues",
            "issues",
        }
        pd.testing.assert_frame_equal(
            server.session_registry.get_dataset(dataset_id), original
        )
        assert "987.654" not in repr(result)


def test_assess_data_quality_validates_dataset_and_configuration() -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    with pytest.raises(ToolError, match="Unknown dataset_id"):
        _call_quality_tool(server, {"dataset_id": "ds_missing"})

    dataset_id = server.session_registry.register_dataset(_quality_dataframe())
    with pytest.raises(ToolError, match="min_observations must be positive"):
        _call_quality_tool(
            server, {"dataset_id": dataset_id, "min_observations": 0}
        )
    with pytest.raises(ToolError, match="constant_window must be greater than 1"):
        _call_quality_tool(
            server, {"dataset_id": dataset_id, "constant_window": 1}
        )

    tools = asyncio.run(server.list_tools())
    quality_tool = next(tool for tool in tools if tool.name == "assess_data_quality")
    assert set(quality_tool.inputSchema["properties"]) == {
        "dataset_id",
        "min_observations",
        "constant_window",
        "stale_repeat_threshold",
        "max_example_indices",
    }


@pytest.mark.parametrize(
    ("window_size", "shift", "expected_status"),
    (
        (40, 0.0, "STABLE"),
        (40, 15.0, "CHANGE_DETECTED"),
        (10, 0.0, "INSUFFICIENT_DATA"),
    ),
)
def test_assess_regime_shift_reports_windows_without_mutation(
    window_size: int,
    shift: float,
    expected_status: str,
) -> None:
    import pandas as pd

    from causaltwin.monitoring.regime_monitor import (
        RegimeMonitor,
        RegimeMonitorConfig,
    )

    server = server_module.create_server()
    data = _regime_dataframe(window_size, shift=shift)
    original = data.copy(deep=True)
    dataset_id = server.session_registry.register_dataset(data)
    arguments = {
        "dataset_id": dataset_id,
        "reference_start": 0,
        "reference_end": window_size,
        "current_start": window_size,
        "current_end": 2 * window_size,
    }

    result = _structured_result(_call_regime_tool(server, arguments))
    expected_report = RegimeMonitor(RegimeMonitorConfig()).assess(
        original.iloc[:window_size],
        original.iloc[window_size:],
    ).to_dict()

    assert result == {
        "dataset_id": dataset_id,
        "reference_window": {
            "start": 0,
            "end": window_size,
            "row_count": window_size,
        },
        "current_window": {
            "start": window_size,
            "end": 2 * window_size,
            "row_count": window_size,
        },
        "report": json.loads(json.dumps(expected_report)),
    }
    assert result["report"]["status"] == expected_status
    pd.testing.assert_frame_equal(
        server.session_registry.get_dataset(dataset_id), original
    )
    assert "987.654" not in repr(result)


def test_assess_regime_shift_rejects_unknown_dataset_and_invalid_ranges() -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    base_arguments = {
        "dataset_id": "ds_missing",
        "reference_start": 0,
        "reference_end": 10,
        "current_start": 20,
        "current_end": 30,
    }
    with pytest.raises(ToolError, match="Unknown dataset_id"):
        _call_regime_tool(server, base_arguments)

    dataset_id = server.session_registry.register_dataset(_regime_dataframe(25))
    base_arguments["dataset_id"] = dataset_id
    invalid_ranges = (
        ({"reference_start": -1}, "non-negative"),
        ({"reference_start": 10, "reference_end": 5}, "non-empty"),
        ({"reference_start": 10, "reference_end": 10}, "non-empty"),
        ({"current_start": 30, "current_end": 20}, "non-empty"),
        ({"current_start": 20, "current_end": 20}, "non-empty"),
        ({"current_start": 9}, "must not overlap"),
        ({"current_end": 51}, "within dataset row positions"),
    )
    for overrides, message in invalid_ranges:
        with pytest.raises(ToolError, match=message):
            _call_regime_tool(server, {**base_arguments, **overrides})


def test_assess_regime_shift_validates_config_and_exposes_only_config_fields() -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    dataset_id = server.session_registry.register_dataset(_regime_dataframe())
    with pytest.raises(ToolError, match="min_observations must be an integer of at least 3"):
        _call_regime_tool(
            server,
            {
                "dataset_id": dataset_id,
                "reference_start": 0,
                "reference_end": 40,
                "current_start": 40,
                "current_end": 80,
                "min_observations": 2,
            },
        )

    tools = asyncio.run(server.list_tools())
    regime_tool = next(tool for tool in tools if tool.name == "assess_regime_shift")
    assert set(regime_tool.inputSchema["properties"]) == {
        "dataset_id",
        "reference_start",
        "reference_end",
        "current_start",
        "current_end",
        "columns",
        "min_observations",
        "mean_shift_threshold",
        "std_change_threshold",
        "ks_stat_threshold",
        "correlation_change_threshold",
    }
    assert set(regime_tool.inputSchema["required"]) == {
        "dataset_id",
        "reference_start",
        "reference_end",
        "current_start",
        "current_end",
    }


def test_discover_causal_graph_registers_default_report_without_mutating_data() -> None:
    import pandas as pd

    server = server_module.create_server()
    data = _quality_dataframe(40)
    data.iloc[0, data.columns.get_loc("temperature")] = 54321.987
    original = data.copy(deep=True)
    dataset_id = server.session_registry.register_dataset(data)

    result = _structured_result(
        _call_discovery_tool(server, {"dataset_id": dataset_id})
    )
    report = server.session_registry.get_report(
        result["report_id"], dataset_id=dataset_id
    )
    serialized_report = json.loads(json.dumps(report.to_dict(), allow_nan=False))

    assert result == {
        "dataset_id": dataset_id,
        "report_id": result["report_id"],
        "report": serialized_report,
    }
    assert result["report"]["status"] == "SUCCESS"
    assert result["report"]["algorithm"] == "fci"
    assert result["report"]["ci_test"] == "kci"
    assert result["report"]["alpha"] == 0.05
    assert result["report"]["enforce_setpoint_tiers"] is False
    assert result["report"]["n_rows_input"] == len(data)
    assert result["report"]["n_rows_window"] == len(data)
    assert result["report"]["window_start_row"] == 0
    assert result["report"]["window_end_row"] == len(data)
    assert result["report"]["boundary_evidence"]["assessment_available"] is False
    assert result["report"]["boundary_evidence"]["crosses_known_boundary"] is None
    assert "54321.987" not in repr(result)
    pd.testing.assert_frame_equal(
        server.session_registry.get_dataset(dataset_id), original
    )

    tools = asyncio.run(server.list_tools())
    discovery_tool = next(
        tool for tool in tools if tool.name == "discover_causal_graph"
    )
    assert set(discovery_tool.inputSchema["properties"]) == {
        "dataset_id",
        "algorithm",
        "ci_test",
        "alpha",
        "max_samples",
        "seed",
        "enforce_setpoint_tiers",
        "min_failure_events",
        "subsampling_strategy",
        "start_row",
        "end_row",
        "known_boundary_positions",
    }
    assert discovery_tool.inputSchema["required"] == ["dataset_id"]
    start_schema = discovery_tool.inputSchema["properties"]["start_row"]
    end_schema = discovery_tool.inputSchema["properties"]["end_row"]
    assert start_schema["anyOf"][0]["minimum"] == 0
    assert end_schema["anyOf"][0]["minimum"] == 0
    assert "Inclusive" in start_schema["anyOf"][0]["description"]
    assert "Exclusive" in end_schema["anyOf"][0]["description"]
    boundary_schema = discovery_tool.inputSchema["properties"][
        "known_boundary_positions"
    ]
    assert "known transition positions supplied by the caller" in json.dumps(
        boundary_schema
    )


@pytest.mark.parametrize(
    ("bounds", "expected_start", "expected_end"),
    (
        ({"start_row": 5, "end_row": 30}, 5, 30),
        ({"start_row": 10}, 10, 40),
        ({"end_row": 35}, 0, 35),
    ),
)
def test_discover_causal_graph_passes_window_bounds_and_registers_lineage(
    monkeypatch: pytest.MonkeyPatch,
    bounds: dict[str, int],
    expected_start: int,
    expected_end: int,
) -> None:
    import numpy as np

    from causaltwin.discovery import engine as engine_module
    from causaltwin.scm.builder import compute_dataset_fingerprint

    server = server_module.create_server()
    data = _quality_dataframe(40)
    dataset_id = server.session_registry.register_dataset(data)
    observed_bounds: list[tuple[int | None, int | None]] = []
    matrices: list[np.ndarray] = []
    original_discover = engine_module.CausalDiscoveryEngine.discover

    class _Graph:
        @staticmethod
        def get_graph_edges() -> list[object]:
            return []

    class _PCResult:
        G = _Graph()

    def _fake_pc(matrix: np.ndarray, **kwargs: object) -> _PCResult:
        matrices.append(matrix.copy())
        return _PCResult()

    def _recording_discover(
        engine,
        frame,
        regime_label=None,
        *,
        start_row=None,
        end_row=None,
        known_boundary_positions=None,
    ):
        observed_bounds.append((start_row, end_row))
        return original_discover(
            engine,
            frame,
            regime_label,
            start_row=start_row,
            end_row=end_row,
            known_boundary_positions=known_boundary_positions,
        )

    monkeypatch.setattr(engine_module, "pc", _fake_pc)
    monkeypatch.setattr(
        engine_module.CausalDiscoveryEngine, "discover", _recording_discover
    )

    result = _structured_result(
        _call_discovery_tool(
            server,
            {
                "dataset_id": dataset_id,
                "algorithm": "pc",
                "ci_test": "fisherz",
                "max_samples": 40,
                **bounds,
            },
        )
    )
    report = server.session_registry.get_report(
        result["report_id"], dataset_id=dataset_id
    )

    assert observed_bounds == [
        (bounds.get("start_row"), bounds.get("end_row"))
    ]
    assert matrices[0].shape[0] == expected_end - expected_start
    assert result["dataset_id"] == dataset_id
    assert report.n_rows_input == len(data)
    assert report.n_rows_window == expected_end - expected_start
    assert report.window_start_row == expected_start
    assert report.window_end_row == expected_end
    assert result["report"] == report.to_dict()
    assert (
        server.session_registry._datasets[dataset_id].fingerprint
        == compute_dataset_fingerprint(data)
    )


def test_discover_causal_graph_propagates_explicit_boundary_positions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    from causaltwin.discovery import engine as engine_module

    class _Graph:
        @staticmethod
        def get_graph_edges() -> list[object]:
            return []

    class _PCResult:
        G = _Graph()

    def _fake_pc(matrix: np.ndarray, **kwargs: object) -> _PCResult:
        return _PCResult()

    monkeypatch.setattr(engine_module, "pc", _fake_pc)
    server = server_module.create_server()
    dataset_id = server.session_registry.register_dataset(_quality_dataframe(40))

    result = _structured_result(
        _call_discovery_tool(
            server,
            {
                "dataset_id": dataset_id,
                "algorithm": "pc",
                "ci_test": "fisherz",
                "max_samples": 40,
                "start_row": 5,
                "end_row": 35,
                "known_boundary_positions": [20],
            },
        )
    )
    report = server.session_registry.get_report(
        result["report_id"], dataset_id=dataset_id
    )

    assert result["report"]["boundary_evidence"] == {
        "assessment_available": True,
        "crosses_known_boundary": True,
        "boundary_positions": [20],
        "explanation": report.boundary_evidence.explanation,
    }
    assert report.boundary_evidence.boundary_positions == (20,)
    assert report.boundary_evidence.crosses_known_boundary is True


@pytest.mark.parametrize(
    ("bounds", "message"),
    (
        ({"start_row": -1}, "greater than or equal to 0"),
        ({"start_row": 12, "end_row": 12}, "non-empty"),
        ({"end_row": 41}, "end_row must not exceed row_count"),
        ({"known_boundary_positions": [41]}, "Discovery validation failed"),
    ),
)
def test_discover_causal_graph_returns_structured_errors_for_invalid_windows(
    bounds: dict[str, int], message: str
) -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    dataset_id = server.session_registry.register_dataset(_quality_dataframe(40))

    with pytest.raises(ToolError, match=message):
        _call_discovery_tool(
            server,
            {
                "dataset_id": dataset_id,
                "algorithm": "pc",
                "ci_test": "fisherz",
                **bounds,
            },
        )


def test_discover_causal_graph_validates_dataset_and_configuration() -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    with pytest.raises(ToolError, match="Unknown dataset_id"):
        _call_discovery_tool(server, {"dataset_id": "ds_missing"})

    dataset_id = server.session_registry.register_dataset(_quality_dataframe(40))
    with pytest.raises(ToolError, match="alpha must be strictly between 0 and 1"):
        _call_discovery_tool(
            server, {"dataset_id": dataset_id, "alpha": 1.0}
        )
    with pytest.raises(ToolError, match="Unsupported algorithm/ci_test combination"):
        _call_discovery_tool(
            server,
            {"dataset_id": dataset_id, "algorithm": "fci", "ci_test": "fisherz"},
        )


def test_discovery_stdout_is_routed_per_thread_during_background_knowledge(
    capsys: pytest.CaptureFixture[str],
) -> None:
    server = server_module.create_server()
    dataset_id = server.session_registry.register_dataset(_quality_dataframe(40))

    result = _structured_result(
        _call_discovery_tool(
            server,
            {
                "dataset_id": dataset_id,
                "enforce_setpoint_tiers": True,
            },
        )
    )
    captured = capsys.readouterr()

    assert result["report"]["enforce_setpoint_tiers"] is True
    assert captured.out == ""
    assert "Starting BK Orientation." in captured.err

    with server_module._route_discovery_stdout_to_stderr():
        worker = threading.Thread(target=lambda: print("protocol-output"))
        worker.start()
        worker.join()
        print("causal-output")
    captured = capsys.readouterr()
    assert captured.out == "protocol-output\n"
    assert captured.err == "causal-output\n"


def test_build_partial_scm_registers_lineage_and_serializes_model() -> None:
    server = server_module.create_server()
    data = _quality_dataframe(40)
    dataset_id = server.session_registry.register_dataset(data)
    report_id = server.session_registry.register_report(
        _make_discovery_report(data), dataset_id=dataset_id
    )

    result = _structured_result(
        _call_scm_tool(
            server,
            {
                "dataset_id": dataset_id,
                "report_id": report_id,
                "dataset_version": "batch-7",
                "assumed_exogenous_roots": ["machine_load_setpoint"],
            },
        )
    )
    scm = server.session_registry.get_scm(
        result["model_id"], dataset_id=dataset_id, report_id=report_id
    )

    assert scm.data_provenance.n_rows == len(data)
    assert scm.discovery_metadata.n_rows_window == len(data)
    assert scm.discovery_metadata.window_start_row == 0
    assert scm.discovery_metadata.window_end_row == len(data)
    assert result == {
        "dataset_id": dataset_id,
        "report_id": report_id,
        "model_id": scm.model_id,
        "scm": scm.to_dict(),
    }
    assert result["scm"]["model_id"] == result["model_id"]
    assert result["scm"]["data_provenance"]["dataset_version"] == "batch-7"
    assert result["scm"]["variable_models"]["machine_load_setpoint"][
        "mechanism_status"
    ] == "ASSUMED_EXOGENOUS_ROOT"
    assert result["scm"]["variable_models"]["machine_load_setpoint"][
        "mechanism_parents"
    ] == []
    assert "data" not in result["scm"]
    assert set(result["scm"]["variable_models"]) == set(data.columns)
    assert set(result["scm"]["data_provenance"]) == {
        "n_rows",
        "columns",
        "dtypes",
        "dataset_fingerprint",
        "dataset_version",
        "subsampled",
        "sampling_strategy",
    }

    default_version_result = _structured_result(
        _call_scm_tool(
            server, {"dataset_id": dataset_id, "report_id": report_id}
        )
    )
    assert default_version_result["scm"]["data_provenance"]["dataset_version"] is None
    assert default_version_result["model_id"] != result["model_id"]

    tools = asyncio.run(server.list_tools())
    scm_tool = next(tool for tool in tools if tool.name == "build_partial_scm")
    assert set(scm_tool.inputSchema["properties"]) == {
        "dataset_id",
        "report_id",
        "dataset_version",
        "assumed_exogenous_roots",
    }
    assert set(scm_tool.inputSchema["required"]) == {"dataset_id", "report_id"}


def test_mcp_build_and_estimate_use_the_discovery_report_window() -> None:
    from dataclasses import replace

    import pandas as pd

    from causaltwin.discovery.models import DiscoveredEdge
    from causaltwin.scm.builder import compute_dataset_fingerprint

    server = server_module.create_server()
    data = _estimation_dataframe(150)
    original = data.copy(deep=True)
    window_start, window_end = 20, 130
    selected = data.iloc[window_start:window_end]
    report = replace(
        _make_discovery_report(
            data,
            edges=(
                DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
                DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
            ),
        ),
        n_rows_used=len(selected),
        n_rows_window=len(selected),
        window_start_row=window_start,
        window_end_row=window_end,
    )
    dataset_id = server.session_registry.register_dataset(data)
    report_id = server.session_registry.register_report(
        report, dataset_id=dataset_id
    )

    build_result = _structured_result(
        _call_scm_tool(
            server, {"dataset_id": dataset_id, "report_id": report_id}
        )
    )
    model_id = build_result["model_id"]
    scm = server.session_registry.get_scm(
        model_id, dataset_id=dataset_id, report_id=report_id
    )
    summary = scm.variable_models["Y"].observational_summary
    assert summary is not None
    assert scm.data_provenance.n_rows == len(data)
    assert (
        scm.data_provenance.dataset_fingerprint
        == compute_dataset_fingerprint(data)
    )
    assert scm.discovery_metadata.window_start_row == window_start
    assert scm.discovery_metadata.window_end_row == window_end
    assert scm.discovery_metadata.n_rows_window == len(selected)
    assert summary.n_total == len(selected)
    assert summary.mean == pytest.approx(float(selected["Y"].mean()))

    identification_result = _structured_result(
        _call_identification_tool(
            server,
            {
                "dataset_id": dataset_id,
                "report_id": report_id,
                "model_id": model_id,
                "treatment": "X",
                "outcome": "Y",
            },
        )
    )
    estimate_result = _structured_result(
        _call_estimate_tool(
            server,
            {
                "dataset_id": dataset_id,
                "report_id": report_id,
                "model_id": model_id,
                "identification_id": identification_result["identification_id"],
                "target_value": float(selected["X"].mean()),
                "single_regime_confirmed": True,
            },
        )
    )
    assert estimate_result["estimate"]["status"] == "ESTIMATED"
    assert estimate_result["estimate"]["n_rows_used"] == len(selected)
    assert estimate_result["estimate"]["baseline_value"] == pytest.approx(
        float(selected["X"].mean())
    )
    pd.testing.assert_frame_equal(
        server.session_registry.get_dataset(dataset_id), original
    )


def test_registry_rejects_incomplete_window_metadata() -> None:
    from dataclasses import replace

    server = server_module.create_server()
    data = _quality_dataframe(40)
    report = replace(_make_discovery_report(data), n_rows_window=20)
    dataset_id = server.session_registry.register_dataset(data)

    with pytest.raises(ValueError, match="Discovery window metadata must include"):
        server.session_registry.register_report(report, dataset_id=dataset_id)


def test_build_partial_scm_rejects_unknown_and_mismatched_lineage() -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    with pytest.raises(ToolError, match="Unknown dataset_id"):
        _call_scm_tool(
            server, {"dataset_id": "ds_missing", "report_id": "rep_missing"}
        )

    data_a = _quality_dataframe(40)
    dataset_a = server.session_registry.register_dataset(data_a)
    report_a = server.session_registry.register_report(
        _make_discovery_report(data_a), dataset_id=dataset_a
    )
    dataset_b = server.session_registry.register_dataset(data_a.copy(deep=True))

    with pytest.raises(ToolError, match="Unknown report_id"):
        _call_scm_tool(
            server, {"dataset_id": dataset_a, "report_id": "rep_missing"}
        )
    with pytest.raises(ToolError, match="belongs to dataset_id"):
        _call_scm_tool(
            server, {"dataset_id": dataset_b, "report_id": report_a}
        )
    with pytest.raises(ToolError, match="unknown variables"):
        _call_scm_tool(
            server,
            {
                "dataset_id": dataset_a,
                "report_id": report_a,
                "assumed_exogenous_roots": ["not_a_variable"],
            },
        )


def test_identify_intervention_registers_gac_result() -> None:
    from causaltwin.discovery.models import DiscoveredEdge

    server = server_module.create_server()
    data = _identification_dataframe()
    data.iloc[0, data.columns.get_loc("V")] = 98765.4321
    report = _make_discovery_report(
        data,
        edges=(
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
        ),
    )
    dataset_id, report_id, model_id = _register_identification_artifacts(
        server, data, report
    )

    result = _structured_result(
        _call_identification_tool(
            server,
            {
                "dataset_id": dataset_id,
                "report_id": report_id,
                "model_id": model_id,
                "treatment": "X",
                "outcome": "Y",
            },
        )
    )
    stored = server.session_registry.get_identification(
        result["identification_id"],
        model_id=model_id,
        report_id=report_id,
        dataset_id=dataset_id,
    )

    assert result == {
        "dataset_id": dataset_id,
        "report_id": report_id,
        "model_id": model_id,
        "identification_id": result["identification_id"],
        "identification": stored.to_dict(),
    }
    assert result["identification"]["status"] == "IDENTIFIED"
    assert result["identification"]["adjustment_set"] == ["V"]
    assert result["identification"]["possibly_directed_path_exists"] is True
    assert "98765.4321" not in repr(result)

    tools = asyncio.run(server.list_tools())
    identify_tool = next(
        tool for tool in tools if tool.name == "identify_intervention"
    )
    assert set(identify_tool.inputSchema["properties"]) == {
        "dataset_id",
        "report_id",
        "model_id",
        "treatment",
        "outcome",
    }
    assert set(identify_tool.inputSchema["required"]) == {
        "dataset_id",
        "report_id",
        "model_id",
        "treatment",
        "outcome",
    }


def test_identify_intervention_preserves_unsupported_and_abstention_statuses() -> None:
    from causaltwin.discovery.models import DiscoveredEdge

    cases = (
        (
            "UNSUPPORTED",
            "SUCCESS",
            (
                DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
                DiscoveredEdge("X", "Y", "CIRCLE", "ARROW", "X o-> Y"),
            ),
            None,
        ),
        ("INSUFFICIENT_INFORMATION", "INSUFFICIENT_DATA", (), None),
        ("IDENTIFIED", "SUCCESS", (), False),
    )
    for expected_status, report_status, edges, expected_path_exists in cases:
        server = server_module.create_server()
        data = _identification_dataframe()
        report = _make_discovery_report(
            data, edges=edges, status=report_status
        )
        dataset_id, report_id, model_id = _register_identification_artifacts(
            server, data, report
        )
        result = _structured_result(
            _call_identification_tool(
                server,
                {
                    "dataset_id": dataset_id,
                    "report_id": report_id,
                    "model_id": model_id,
                    "treatment": "X",
                    "outcome": "Y",
                },
            )
        )

        assert result["identification"]["status"] == expected_status
        assert (
            result["identification"]["possibly_directed_path_exists"]
            is expected_path_exists
        )
        assert result["identification"] == server.session_registry.get_identification(
            result["identification_id"],
            model_id=model_id,
            report_id=report_id,
            dataset_id=dataset_id,
        ).to_dict()


def test_identify_intervention_rejects_unknown_artifacts_and_lineage_mismatches() -> None:
    from causaltwin.discovery.models import DiscoveredEdge
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    data_a = _identification_dataframe()
    report_a = _make_discovery_report(
        data_a,
        edges=(
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
        ),
    )
    dataset_a, report_a_id, model_a_id = _register_identification_artifacts(
        server, data_a, report_a
    )
    arguments = {
        "dataset_id": dataset_a,
        "report_id": report_a_id,
        "model_id": model_a_id,
        "treatment": "X",
        "outcome": "Y",
    }

    with pytest.raises(ToolError, match="Unknown dataset_id"):
        _call_identification_tool(server, {**arguments, "dataset_id": "ds_missing"})
    with pytest.raises(ToolError, match="Unknown report_id"):
        _call_identification_tool(server, {**arguments, "report_id": "rep_missing"})
    with pytest.raises(ToolError, match="Unknown model_id"):
        _call_identification_tool(server, {**arguments, "model_id": "model_missing"})

    data_b = data_a.copy(deep=True)
    data_b.iloc[0, data_b.columns.get_loc("V")] += 1.0
    report_b = _make_discovery_report(
        data_b,
        edges=(
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("X", "Y", "TAIL", "ARROW", "X --> Y"),
        ),
    )
    dataset_b, report_b_id, _ = _register_identification_artifacts(
        server, data_b, report_b
    )
    with pytest.raises(ToolError, match="belongs to dataset_id"):
        _call_identification_tool(
            server, {**arguments, "dataset_id": dataset_b}
        )
    with pytest.raises(ToolError, match="belongs to dataset_id"):
        _call_identification_tool(
            server,
            {
                **arguments,
                "dataset_id": dataset_b,
                "report_id": report_b_id,
            },
        )

    report_other = _make_discovery_report(
        data_a,
        edges=report_a.edges,
        regime_label="other",
    )
    report_other_id = server.session_registry.register_report(
        report_other, dataset_id=dataset_a
    )
    from causaltwin.scm.builder import SCMBuilder

    scm_other = SCMBuilder().fit(data_a, report_other)
    model_other_id = server.session_registry.register_scm(
        scm_other, dataset_id=dataset_a, report_id=report_other_id
    )
    with pytest.raises(ToolError, match="belongs to report_id"):
        _call_identification_tool(
            server, {**arguments, "model_id": model_other_id}
        )


def test_identify_intervention_rejects_invalid_treatment_and_outcome() -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    data = _identification_dataframe()
    dataset_id, report_id, model_id = _register_identification_artifacts(
        server, data, _make_discovery_report(data)
    )
    arguments = {
        "dataset_id": dataset_id,
        "report_id": report_id,
        "model_id": model_id,
        "treatment": "X",
        "outcome": "Y",
    }

    with pytest.raises(ToolError, match="Unknown treatment/outcome variable"):
        _call_identification_tool(server, {**arguments, "treatment": "missing"})
    with pytest.raises(ToolError, match="Unknown treatment/outcome variable"):
        _call_identification_tool(server, {**arguments, "outcome": "missing"})
    with pytest.raises(ToolError, match="must be distinct"):
        _call_identification_tool(server, {**arguments, "outcome": "X"})


def test_estimate_causal_effect_returns_default_and_explicit_baseline_estimates() -> None:
    data = _estimation_dataframe()
    data.iloc[0, data.columns.get_loc("V")] = 98765.4321
    server = server_module.create_server()
    dataset_id, report_id, model_id, identification_id = (
        _register_estimation_artifacts(server, data)
    )
    arguments = {
        "dataset_id": dataset_id,
        "report_id": report_id,
        "model_id": model_id,
        "identification_id": identification_id,
        "target_value": 3.0,
        "single_regime_confirmed": True,
    }

    default_baseline = _structured_result(
        _call_estimate_tool(server, arguments)
    )
    assert default_baseline["estimate"]["status"] == "ESTIMATED"
    assert default_baseline["estimate"]["baseline_value"] == pytest.approx(
        float(data["X"].mean())
    )
    assert (
        default_baseline["estimate"]["bootstrap_method"]
        == "iid_bootstrap_uncalibrated_under_temporal_dependence"
    )
    assert "98765.4321" not in repr(default_baseline)

    explicit_baseline = _structured_result(
        _call_estimate_tool(
            server,
            {
                **arguments,
                "baseline_value": 1.0,
                "temporal_continuity_confirmed": True,
            },
        )
    )
    assert explicit_baseline["estimate"]["status"] == "ESTIMATED"
    assert explicit_baseline["estimate"]["baseline_value"] == 1.0
    assert (
        explicit_baseline["estimate"]["bootstrap_method"]
        == "moving_block_bootstrap"
    )
    assert set(default_baseline) == {
        "dataset_id",
        "report_id",
        "model_id",
        "identification_id",
        "estimate",
    }
    assert set(default_baseline["estimate"]) == {
        "treatment",
        "outcome",
        "target_value",
        "baseline_value",
        "adjustment_set",
        "outcome_type",
        "estimator_name",
        "status",
        "estimated_target_mean",
        "estimated_baseline_mean",
        "estimated_effect",
        "ci_lower",
        "ci_upper",
        "bootstrap_method",
        "bootstrap_success_count",
        "bootstrap_requested_count",
        "bootstrap_success_rate",
        "n_rows_used",
        "diagnostics",
        "assumptions",
        "limitations",
        "reasoning",
        "model_id",
    }

    tools = asyncio.run(server.list_tools())
    estimate_tool = next(
        tool for tool in tools if tool.name == "estimate_causal_effect"
    )
    assert set(estimate_tool.inputSchema["properties"]) == {
        "dataset_id",
        "report_id",
        "model_id",
        "identification_id",
        "target_value",
        "baseline_value",
        "single_regime_confirmed",
        "temporal_continuity_confirmed",
    }
    assert set(estimate_tool.inputSchema["required"]) == {
        "dataset_id",
        "report_id",
        "model_id",
        "identification_id",
        "target_value",
    }


def test_estimate_causal_effect_preserves_abstentions_and_default_regime_gate() -> None:
    from causaltwin.discovery.models import DiscoveredEdge

    server = server_module.create_server()
    data = _estimation_dataframe()
    dataset_id, report_id, model_id, identification_id = (
        _register_estimation_artifacts(server, data)
    )
    arguments = {
        "dataset_id": dataset_id,
        "report_id": report_id,
        "model_id": model_id,
        "identification_id": identification_id,
        "target_value": 3.0,
    }

    unconfirmed = _structured_result(_call_estimate_tool(server, arguments))
    assert unconfirmed["estimate"]["status"] == "UNSUPPORTED"
    assert unconfirmed["estimate"]["estimated_effect"] is None
    assert any(
        "Single-regime stationarity must be explicitly confirmed" in reason
        for reason in unconfirmed["estimate"]["reasoning"]
    )

    disconnected_server = server_module.create_server()
    disconnected_ids = _register_estimation_artifacts(
        disconnected_server, data, edges=()
    )
    disconnected = _structured_result(
        _call_estimate_tool(
            disconnected_server,
            {
                "dataset_id": disconnected_ids[0],
                "report_id": disconnected_ids[1],
                "model_id": disconnected_ids[2],
                "identification_id": disconnected_ids[3],
                "target_value": 3.0,
                "single_regime_confirmed": True,
            },
        )
    )
    assert disconnected["estimate"]["status"] == "UNSUPPORTED"
    assert disconnected["estimate"]["estimator_name"] == "none"
    assert disconnected["estimate"]["estimated_effect"] is None
    assert disconnected["estimate"]["ci_lower"] is None
    assert disconnected["estimate"]["ci_upper"] is None
    assert any(
        "missing adjacency is not proof of a true zero effect" in reason
        for reason in disconnected["estimate"]["reasoning"]
    )

    unsupported_server = server_module.create_server()
    unsupported_ids = _register_estimation_artifacts(
        unsupported_server,
        data,
        edges=(
            DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),
            DiscoveredEdge("X", "Y", "CIRCLE", "ARROW", "X o-> Y"),
        ),
    )
    unsupported = _structured_result(
        _call_estimate_tool(
            unsupported_server,
            {
                "dataset_id": unsupported_ids[0],
                "report_id": unsupported_ids[1],
                "model_id": unsupported_ids[2],
                "identification_id": unsupported_ids[3],
                "target_value": 3.0,
                "single_regime_confirmed": True,
            },
        )
    )
    assert unsupported["estimate"]["status"] == "UNSUPPORTED"
    assert unsupported["estimate"]["estimated_effect"] is None

    insufficient_server = server_module.create_server()
    insufficient_ids = _register_estimation_artifacts(
        insufficient_server,
        _estimation_dataframe(20),
    )
    insufficient = _structured_result(
        _call_estimate_tool(
            insufficient_server,
            {
                "dataset_id": insufficient_ids[0],
                "report_id": insufficient_ids[1],
                "model_id": insufficient_ids[2],
                "identification_id": insufficient_ids[3],
                "target_value": 3.0,
                "single_regime_confirmed": True,
            },
        )
    )
    assert insufficient["estimate"]["status"] == "INSUFFICIENT_DATA"
    assert insufficient["estimate"]["estimated_effect"] is None

    out_of_support = _structured_result(
        _call_estimate_tool(
            server,
            {
                **arguments,
                "target_value": 1000.0,
                "single_regime_confirmed": True,
            },
        )
    )
    assert out_of_support["estimate"]["status"] == "UNSUPPORTED"
    assert out_of_support["estimate"]["estimated_effect"] is None


def test_estimate_causal_effect_validates_ids_lineage_and_values() -> None:
    from mcp.server.fastmcp.exceptions import ToolError

    server = server_module.create_server()
    data = _estimation_dataframe()
    ids_a = _register_estimation_artifacts(server, data)
    arguments = {
        "dataset_id": ids_a[0],
        "report_id": ids_a[1],
        "model_id": ids_a[2],
        "identification_id": ids_a[3],
        "target_value": 3.0,
        "single_regime_confirmed": True,
    }

    unknown_cases = (
        ("dataset_id", "ds_missing", "Unknown dataset_id"),
        ("report_id", "rep_missing", "Unknown report_id"),
        ("model_id", "model_missing", "Unknown model_id"),
        ("identification_id", "id_missing", "Unknown identification_id"),
    )
    for field, value, message in unknown_cases:
        with pytest.raises(ToolError, match=message):
            _call_estimate_tool(server, {**arguments, field: value})

    data_b = _estimation_dataframe()
    data_b.iloc[0, data_b.columns.get_loc("V")] += 1.0
    ids_b = _register_estimation_artifacts(server, data_b)
    with pytest.raises(ToolError, match="belongs to dataset_id"):
        _call_estimate_tool(server, {**arguments, "dataset_id": ids_b[0]})
    with pytest.raises(ToolError, match="belongs to dataset_id"):
        _call_estimate_tool(
            server,
            {
                **arguments,
                "dataset_id": ids_b[0],
                "report_id": ids_b[1],
            },
        )
    with pytest.raises(ToolError, match="belongs to model_id"):
        _call_estimate_tool(
            server, {**arguments, "identification_id": ids_b[3]}
        )

    with pytest.raises(ToolError, match="target_value must be finite"):
        _call_estimate_tool(server, {**arguments, "target_value": float("nan")})
    with pytest.raises(ToolError, match="baseline_value must be finite"):
        _call_estimate_tool(
            server, {**arguments, "baseline_value": float("inf")}
        )


def test_graph_resource_returns_registered_report_and_scm_as_strict_json() -> None:
    import pandas as pd

    server = server_module.create_server()
    data = _identification_dataframe()
    dataset_id, report_id, model_id, report, scm = _register_graph_artifacts(
        server, data
    )
    registered_data = server.session_registry.get_dataset(dataset_id)
    registered_report = server.session_registry.get_report(
        report_id, dataset_id=dataset_id
    )
    registered_scm = server.session_registry.get_scm(
        model_id, dataset_id=dataset_id, report_id=report_id
    )

    contents = _read_graph_resource(server, dataset_id, report_id, model_id)

    assert len(contents) == 1
    assert contents[0].mime_type == "application/json"
    payload = json.loads(contents[0].content)
    assert set(payload) == {
        "dataset_id",
        "report_id",
        "model_id",
        "report",
        "scm",
    }
    assert payload["dataset_id"] == dataset_id
    assert payload["report_id"] == report_id
    assert payload["model_id"] == model_id
    assert payload["report"] == report.to_dict()
    assert payload["report"]["variables"] == ["V", "X", "Y"]
    assert [
        (edge["source_endpoint"], edge["target_endpoint"])
        for edge in payload["report"]["edges"]
    ] == [("CIRCLE", "ARROW"), ("CIRCLE", "CIRCLE")]
    assert payload["scm"] == scm.to_dict()
    assert (
        payload["scm"]["data_provenance"]["dataset_fingerprint"]
        == scm.data_provenance.dataset_fingerprint
    )
    assert "data" not in payload
    assert all(
        json.dumps(row, separators=(",", ":"), allow_nan=False)
        not in contents[0].content
        for row in data.to_dict(orient="records")
    )
    json.dumps(payload, allow_nan=False)

    templates = asyncio.run(server.list_resource_templates())
    graph_template = next(
        template for template in templates if template.name == "causaltwin_graph"
    )
    assert graph_template.uriTemplate == _GRAPH_RESOURCE_URI_TEMPLATE
    assert graph_template.mimeType == "application/json"

    pd.testing.assert_frame_equal(
        server.session_registry.get_dataset(dataset_id), registered_data
    )
    assert (
        server.session_registry.get_report(report_id, dataset_id=dataset_id).to_dict()
        == registered_report.to_dict()
    )
    assert (
        server.session_registry.get_scm(
            model_id, dataset_id=dataset_id, report_id=report_id
        ).to_dict()
        == registered_scm.to_dict()
    )


def test_graph_resource_rejects_unknown_and_mismatched_lineage() -> None:
    from causaltwin.discovery.models import DiscoveredEdge
    from causaltwin.scm.builder import SCMBuilder

    server = server_module.create_server()
    data = _identification_dataframe()
    dataset_id, report_id, model_id, _, _ = _register_graph_artifacts(server, data)

    with pytest.raises(ValueError, match="Unknown dataset_id"):
        _read_graph_resource(server, "ds_missing", report_id, model_id)
    with pytest.raises(ValueError, match="Unknown report_id"):
        _read_graph_resource(server, dataset_id, "rep_missing", model_id)
    with pytest.raises(ValueError, match="Unknown model_id"):
        _read_graph_resource(server, dataset_id, report_id, "model_missing")

    other_data = _identification_dataframe()
    other_data.iloc[0, 0] += 1.0
    other_dataset_id, other_report_id, other_model_id, _, _ = (
        _register_graph_artifacts(server, other_data)
    )
    with pytest.raises(ValueError, match="belongs to dataset_id"):
        _read_graph_resource(server, dataset_id, other_report_id, other_model_id)
    with pytest.raises(ValueError, match="belongs to dataset_id"):
        _read_graph_resource(server, dataset_id, report_id, other_model_id)

    alternate_report = _make_discovery_report(
        data,
        edges=(DiscoveredEdge("V", "X", "TAIL", "ARROW", "V --> X"),),
        regime_label="alternate",
    )
    alternate_report_id = server.session_registry.register_report(
        alternate_report, dataset_id=dataset_id
    )
    alternate_scm = SCMBuilder().fit(data, alternate_report)
    alternate_model_id = server.session_registry.register_scm(
        alternate_scm,
        dataset_id=dataset_id,
        report_id=alternate_report_id,
    )
    with pytest.raises(ValueError, match="belongs to report_id"):
        _read_graph_resource(server, dataset_id, report_id, alternate_model_id)


def test_failure_investigation_prompt_registration_and_retrieval(monkeypatch) -> None:
    server = server_module.create_server()
    assert server._session_registry is None

    prompts = asyncio.run(server.list_prompts())
    prompt = next(
        prompt for prompt in prompts
        if prompt.name == "investigate_industrial_failure"
    )
    assert [argument.name for argument in prompt.arguments] == [
        "dataset_id",
        "report_id",
        "model_id",
    ]
    assert all(argument.required for argument in prompt.arguments)

    tool_calls = []

    async def fail_if_tool_called(*args, **kwargs):
        tool_calls.append((args, kwargs))
        raise AssertionError("Prompt retrieval must not execute tools.")

    monkeypatch.setattr(server, "call_tool", fail_if_tool_called)
    prompt_result = asyncio.run(
        server.get_prompt(
            "investigate_industrial_failure",
            {
                "dataset_id": "ds_example",
                "report_id": "rep_example",
                "model_id": "model_example",
            },
        )
    )

    assert len(prompt_result.messages) == 1
    message = prompt_result.messages[0]
    assert message.role == "user"
    content = message.content.text
    assert "ds_example" in content
    assert "rep_example" in content
    assert "model_example" in content
    for tool_name in (
        "load_telemetry",
        "assess_data_quality",
        "assess_regime_shift",
        "discover_causal_graph",
        "build_partial_scm",
        "identify_intervention",
        "estimate_causal_effect",
    ):
        assert f"`{tool_name}`" in content
    assert (
        "causaltwin://datasets/ds_example/reports/rep_example/"
        "models/model_example/graph"
    ) in content
    assert "Never invent window boundaries" in content
    assert "never convert an ambiguous edge into a definite direction" in content
    assert "UNSUPPORTED` as proof of non-identifiability" in content
    assert "never convert an abstention into a numeric estimate" in content
    assert "Correlation is not causal evidence." in content
    assert "Never claim that a real-world intervention was executed" in content
    assert "synthetic, not real industrial validation" in content
    assert "Do not recommend changing real industrial equipment" in content
    assert not tool_calls
    assert server._session_registry is None


def test_failure_investigation_prompt_requires_all_context_ids() -> None:
    server = server_module.create_server()

    with pytest.raises(ValueError, match="Missing required arguments"):
        asyncio.run(
            server.get_prompt(
                "investigate_industrial_failure",
                {"dataset_id": "ds_example"},
            )
        )


def test_failure_investigation_prompt_isolated_in_fresh_process() -> None:
    repository_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    src_path = str(repository_root / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (src_path, env.get("PYTHONPATH")))
    )
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                (
                    "import asyncio",
                    "import sys",
                    "from causaltwin.mcp.server import create_server",
                    "server = create_server()",
                    "forbidden = {'causaltwin.engine.simulator', 'causaltwin.engine.ground_truth', 'causaltwin.evaluation'}",
                    "assert forbidden.isdisjoint(sys.modules), forbidden & sys.modules.keys()",
                    "result = asyncio.run(server.get_prompt('investigate_industrial_failure', {'dataset_id': 'ds_example', 'report_id': 'rep_example', 'model_id': 'model_example'}))",
                    "assert result.messages[0].role == 'user'",
                    "assert result.messages[0].content.text",
                    "assert forbidden.isdisjoint(sys.modules), forbidden & sys.modules.keys()",
                    "assert server._session_registry is None",
                )
            ),
        ],
        cwd=repository_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout == ""


def test_stdio_client_end_to_end_mcp_workflow() -> None:
    from datetime import timedelta
    import tempfile

    from mcp.client.session import ClientSession
    from mcp.client.stdio import StdioServerParameters, stdio_client
    from pydantic import AnyUrl

    repository_root = Path(__file__).resolve().parents[1]
    env = os.environ.copy()
    src_path = str(repository_root / "src")
    env["PYTHONPATH"] = os.pathsep.join(
        filter(None, (src_path, env.get("PYTHONPATH")))
    )
    server_params = StdioServerParameters(
        command=sys.executable,
        args=[
            "-c",
            "from causaltwin.mcp.server import main; main()",
        ],
        cwd=str(repository_root),
        env=env,
    )

    async def run_workflow():
        with tempfile.TemporaryFile(mode="w+t", encoding="utf-8") as server_stderr:
            async with stdio_client(
                server_params, errlog=server_stderr
            ) as (read_stream, write_stream):
                async with ClientSession(
                    read_stream,
                    write_stream,
                    read_timeout_seconds=timedelta(seconds=120),
                ) as client:
                    await client.initialize()

                    tools = await client.list_tools()
                    tool_map = {tool.name: tool for tool in tools.tools}
                    expected_properties = {
                        "load_telemetry": {
                            "source",
                            "path",
                            "sample_count",
                            "seed",
                        },
                        "simulate_intervention": {
                            "control_variable",
                            "intervention_value",
                            "dataset_id",
                            "sample_count",
                            "seed",
                        },
                        "assess_data_quality": {
                            "dataset_id",
                            "min_observations",
                            "constant_window",
                            "stale_repeat_threshold",
                            "max_example_indices",
                        },
                        "assess_regime_shift": {
                            "dataset_id",
                            "reference_start",
                            "reference_end",
                            "current_start",
                            "current_end",
                            "columns",
                            "min_observations",
                            "mean_shift_threshold",
                            "std_change_threshold",
                            "ks_stat_threshold",
                            "correlation_change_threshold",
                        },
                        "discover_causal_graph": {
                            "dataset_id",
                            "algorithm",
                            "ci_test",
                            "alpha",
                            "max_samples",
                            "seed",
                            "enforce_setpoint_tiers",
                            "min_failure_events",
                            "subsampling_strategy",
                            "start_row",
                            "end_row",
                            "known_boundary_positions",
                        },
                        "build_partial_scm": {
                            "dataset_id",
                            "report_id",
                            "dataset_version",
                            "assumed_exogenous_roots",
                        },
                        "identify_intervention": {
                            "dataset_id",
                            "report_id",
                            "model_id",
                            "treatment",
                            "outcome",
                        },
                        "estimate_causal_effect": {
                            "dataset_id",
                            "report_id",
                            "model_id",
                            "identification_id",
                            "target_value",
                            "baseline_value",
                            "single_regime_confirmed",
                            "temporal_continuity_confirmed",
                        },
                        "investigate_failure": {
                            "treatment",
                            "outcome",
                            "dataset_id",
                            "start_row",
                            "end_row",
                            "known_boundary_positions",
                            "regime_reference_start",
                            "regime_reference_end",
                            "regime_current_start",
                            "regime_current_end",
                            "algorithm",
                            "ci_test",
                            "alpha",
                            "max_samples",
                            "seed",
                            "target_value",
                            "baseline_value",
                            "single_regime_confirmed",
                            "temporal_continuity_confirmed",
                            "simulator_interventions",
                        },
                    }
                    assert set(tool_map) == set(expected_properties)
                    for name, properties in expected_properties.items():
                        assert set(tool_map[name].inputSchema["properties"]) == properties

                    expected_required = {
                        "load_telemetry": {"source"},
                        "simulate_intervention": {
                            "control_variable",
                            "intervention_value",
                        },
                        "assess_data_quality": {"dataset_id"},
                        "assess_regime_shift": {
                            "dataset_id",
                            "reference_start",
                            "reference_end",
                            "current_start",
                            "current_end",
                        },
                        "discover_causal_graph": {"dataset_id"},
                        "build_partial_scm": {"dataset_id", "report_id"},
                        "identify_intervention": {
                            "dataset_id",
                            "report_id",
                            "model_id",
                            "treatment",
                            "outcome",
                        },
                        "estimate_causal_effect": {
                            "dataset_id",
                            "report_id",
                            "model_id",
                            "identification_id",
                            "target_value",
                        },
                        "investigate_failure": {"treatment", "outcome"},
                    }
                    for name, required in expected_required.items():
                        assert set(tool_map[name].inputSchema["required"]) == required

                    templates = await client.list_resource_templates()
                    graph_template = next(
                        template
                        for template in templates.resourceTemplates
                        if template.name == "causaltwin_graph"
                    )
                    assert graph_template.uriTemplate == _GRAPH_RESOURCE_URI_TEMPLATE
                    assert graph_template.mimeType == "application/json"

                    prompts = await client.list_prompts()
                    investigation_prompt = next(
                        prompt
                        for prompt in prompts.prompts
                        if prompt.name == "investigate_industrial_failure"
                    )
                    assert [
                        argument.name for argument in investigation_prompt.arguments
                    ] == ["dataset_id", "report_id", "model_id"]
                    assert all(
                        argument.required
                        for argument in investigation_prompt.arguments
                    )

                    invalid_regime = await client.call_tool(
                        "assess_regime_shift", {"dataset_id": "ds_missing"}
                    )
                    assert invalid_regime.isError

                    def structured(result):
                        assert not result.isError, result.content
                        assert isinstance(result.structuredContent, dict)
                        return result.structuredContent

                    loaded = structured(
                        await client.call_tool(
                            "load_telemetry",
                            {
                                "source": "simulator",
                                "sample_count": 240,
                                "seed": 17,
                            },
                        )
                    )
                    dataset_id = loaded["dataset_id"]
                    assert loaded["row_count"] == 240
                    assert set(loaded["columns"]) == {
                        "machine_load_setpoint",
                        "machine_load",
                        "coolant_setpoint",
                        "coolant_flow",
                        "temperature",
                        "vibration",
                        "pressure",
                        "failure",
                    }
                    assert "data" not in loaded

                    quality = structured(
                        await client.call_tool(
                            "assess_data_quality", {"dataset_id": dataset_id}
                        )
                    )
                    assert quality["dataset_id"] == dataset_id
                    assert quality["n_rows"] == loaded["row_count"]
                    assert quality["status"] in {"PASS", "WARNING", "FAIL"}
                    assert "data" not in quality

                    simulation = structured(
                        await client.call_tool(
                            "simulate_intervention",
                            {
                                "dataset_id": dataset_id,
                                "control_variable": "coolant_setpoint",
                                "intervention_value": 38.0,
                            },
                        )
                    )
                    assert simulation["scenario_id"] == dataset_id
                    assert simulation["n_observations"] == loaded["row_count"]
                    assert simulation["simulation_only"] is True
                    assert "ground_truth" not in simulation

                    regime = structured(
                        await client.call_tool(
                            "assess_regime_shift",
                            {
                                "dataset_id": dataset_id,
                                "reference_start": 0,
                                "reference_end": 80,
                                "current_start": 80,
                                "current_end": 160,
                            },
                        )
                    )
                    assert regime["dataset_id"] == dataset_id
                    assert regime["reference_window"] == {
                        "start": 0,
                        "end": 80,
                        "row_count": 80,
                    }
                    assert regime["current_window"] == {
                        "start": 80,
                        "end": 160,
                        "row_count": 80,
                    }
                    assert regime["report"]["status"] in {
                        "STABLE",
                        "CHANGE_DETECTED",
                        "INSUFFICIENT_DATA",
                    }

                    discovery = structured(
                        await client.call_tool(
                            "discover_causal_graph",
                            {
                                "dataset_id": dataset_id,
                                "algorithm": "pc",
                                "ci_test": "fisherz",
                                "max_samples": 30,
                                "seed": 17,
                                "enforce_setpoint_tiers": True,
                            },
                        )
                    )
                    report_id = discovery["report_id"]
                    assert discovery["dataset_id"] == dataset_id
                    assert discovery["report"]["algorithm"] == "pc"
                    assert discovery["report"]["ci_test"] == "fisherz"

                    scm_result = structured(
                        await client.call_tool(
                            "build_partial_scm",
                            {"dataset_id": dataset_id, "report_id": report_id},
                        )
                    )
                    model_id = scm_result["model_id"]
                    assert scm_result["dataset_id"] == dataset_id
                    assert scm_result["report_id"] == report_id
                    assert (
                        scm_result["scm"]["data_provenance"]["dataset_fingerprint"]
                        == loaded["dataset_fingerprint"]
                    )

                    resource_uri = (
                        f"causaltwin://datasets/{dataset_id}/reports/{report_id}/"
                        f"models/{model_id}/graph"
                    )
                    resource = await client.read_resource(AnyUrl(resource_uri))
                    assert len(resource.contents) == 1
                    assert resource.contents[0].mimeType == "application/json"
                    graph_payload = json.loads(resource.contents[0].text)
                    assert graph_payload == {
                        "dataset_id": dataset_id,
                        "report_id": report_id,
                        "model_id": model_id,
                        "report": discovery["report"],
                        "scm": scm_result["scm"],
                    }
                    assert "data" not in graph_payload
                    json.dumps(graph_payload, allow_nan=False)

                    identification = structured(
                        await client.call_tool(
                            "identify_intervention",
                            {
                                "dataset_id": dataset_id,
                                "report_id": report_id,
                                "model_id": model_id,
                                "treatment": "machine_load_setpoint",
                                "outcome": "temperature",
                            },
                        )
                    )
                    identification_id = identification["identification_id"]
                    assert identification["dataset_id"] == dataset_id
                    assert identification["report_id"] == report_id
                    assert identification["model_id"] == model_id
                    assert identification["identification"]["model_id"] == model_id
                    assert identification["identification"]["status"] in {
                        "IDENTIFIED",
                        "INSUFFICIENT_INFORMATION",
                        "UNSUPPORTED",
                    }
                    assert "data" not in identification

                    estimate = None
                    if identification["identification"]["status"] == "IDENTIFIED":
                        estimate = structured(
                            await client.call_tool(
                                "estimate_causal_effect",
                                {
                                    "dataset_id": dataset_id,
                                    "report_id": report_id,
                                    "model_id": model_id,
                                    "identification_id": identification_id,
                                    "target_value": 0.5,
                                },
                            )
                        )
                        assert estimate["dataset_id"] == dataset_id
                        assert estimate["report_id"] == report_id
                        assert estimate["model_id"] == model_id
                        assert estimate["identification_id"] == identification_id
                        assert estimate["estimate"]["status"] in {
                            "ESTIMATED",
                            "INSUFFICIENT_DATA",
                            "UNSUPPORTED",
                        }
                        if estimate["estimate"]["status"] != "ESTIMATED":
                            assert estimate["estimate"]["estimated_effect"] is None

                    prompt_result = await client.get_prompt(
                        "investigate_industrial_failure",
                        {
                            "dataset_id": dataset_id,
                            "report_id": report_id,
                            "model_id": model_id,
                        },
                    )
                    assert len(prompt_result.messages) == 1
                    assert prompt_result.messages[0].role == "user"
                    prompt_text = prompt_result.messages[0].content.text
                    assert dataset_id in prompt_text
                    assert report_id in prompt_text
                    assert model_id in prompt_text
                    assert resource_uri in prompt_text
                    assert "Never invent window boundaries" in prompt_text

            server_stderr.seek(0)
            return identification, estimate, server_stderr.read()

    identification_result, estimate_result, server_stderr = asyncio.run(
        run_workflow()
    )
    assert "Processing request" in server_stderr
    if identification_result["identification"]["status"] == "IDENTIFIED":
        assert estimate_result is not None
    else:
        assert estimate_result is None


def test_main_runs_stdio_transport(monkeypatch) -> None:
    transports: list[str] = []
    registry_accesses: list[bool] = []

    class FakeServer:
        @property
        def session_registry(self):
            registry_accesses.append(True)
            return object()

        def run(self, *, transport: str) -> None:
            transports.append(transport)

    monkeypatch.setattr(server_module, "create_server", lambda: FakeServer())

    server_module.main()

    assert transports == ["stdio"]
    assert registry_accesses == [True]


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
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "\n".join(
                (
                    "import sys",
                    "import asyncio",
                    "import json",
                    "import numpy as np",
                    "import pandas as pd",
                    "from causaltwin.mcp.server import create_server",
                    "server = create_server()",
                    "server.session_registry",
                    "forbidden = {'causaltwin.engine.simulator', 'causaltwin.engine.ground_truth', 'causaltwin.evaluation'}",
                    "assert forbidden.isdisjoint(sys.modules), forbidden & sys.modules.keys()",
                    "positions = np.arange(40)",
                    "discovery_data = pd.DataFrame({'machine_load_setpoint': 0.2 + (positions % 20) * 0.02, 'machine_load': 0.25 + (positions % 25) * 0.025, 'coolant_setpoint': 10.0 + (positions % 15), 'coolant_flow': 12.0 + (positions % 17), 'temperature': 40.0 + (positions % 25) * 1.5, 'vibration': 1.0 + (positions % 10) * 0.2, 'pressure': 30.0 + (positions % 30) * 3.0, 'failure': positions % 2})",
                    "discovery_dataset_id = server.session_registry.register_dataset(discovery_data)",
                    "discovery_result = asyncio.run(server.call_tool('discover_causal_graph', {'dataset_id': discovery_dataset_id, 'enforce_setpoint_tiers': True}))",
                    "discovery_report_id = discovery_result[1]['report_id']",
                    "assert forbidden.isdisjoint(sys.modules), forbidden & sys.modules.keys()",
                    "scm_result = asyncio.run(server.call_tool('build_partial_scm', {'dataset_id': discovery_dataset_id, 'report_id': discovery_report_id}))",
                    "scm_model_id = scm_result[1]['model_id']",
                    "assert forbidden.isdisjoint(sys.modules), forbidden & sys.modules.keys()",
                    "graph_uri = f'causaltwin://datasets/{discovery_dataset_id}/reports/{discovery_report_id}/models/{scm_model_id}/graph'",
                    "graph_contents = asyncio.run(server.read_resource(graph_uri))",
                    "graph_payload = json.loads(graph_contents[0].content)",
                    "assert graph_payload['report']['edges'] == discovery_result[1]['report']['edges']",
                    "assert forbidden.isdisjoint(sys.modules), forbidden & sys.modules.keys()",
                    "identification_result = asyncio.run(server.call_tool('identify_intervention', {'dataset_id': discovery_dataset_id, 'report_id': discovery_report_id, 'model_id': scm_model_id, 'treatment': 'machine_load_setpoint', 'outcome': 'temperature'}))",
                    "assert identification_result[1]['identification_id']",
                    "assert forbidden.isdisjoint(sys.modules), forbidden & sys.modules.keys()",
                    "asyncio.run(server.call_tool('estimate_causal_effect', {'dataset_id': discovery_dataset_id, 'report_id': discovery_report_id, 'model_id': scm_model_id, 'identification_id': identification_result[1]['identification_id'], 'target_value': 0.4, 'single_regime_confirmed': True}))",
                    "assert forbidden.isdisjoint(sys.modules), forbidden & sys.modules.keys()",
                    "data = pd.DataFrame({'machine_load': [0.2, 0.3]})",
                    "dataset_id = server.session_registry.register_dataset(data)",
                    "asyncio.run(server.call_tool('assess_data_quality', {'dataset_id': dataset_id}))",
                    "assert forbidden.isdisjoint(sys.modules), forbidden & sys.modules.keys()",
                    "asyncio.run(server.call_tool('assess_regime_shift', {'dataset_id': dataset_id, 'reference_start': 0, 'reference_end': 1, 'current_start': 1, 'current_end': 2}))",
                    "assert forbidden.isdisjoint(sys.modules), forbidden & sys.modules.keys()",
                    "asyncio.run(server.call_tool('load_telemetry', {'source': 'simulator', 'sample_count': 2, 'seed': 7}))",
                    "assert 'causaltwin.engine.simulator' in sys.modules",
                    "assert 'causaltwin.engine.ground_truth' not in sys.modules",
                )
            ),
        ],
        cwd=repository_root,
        env=env,
        check=True,
        capture_output=True,
        text=True,
    )
    assert completed.stdout == ""
    assert "Starting BK Orientation." in completed.stderr


def _investigation_report(
    data,
    *,
    start_row: int,
    end_row: int,
    known_boundary_positions=None,
    status: str = "SUCCESS",
    edges=None,
):
    from causaltwin._fingerprints import compute_dataset_fingerprint
    from causaltwin._windows import assess_row_window_boundaries
    from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport

    if edges is None:
        edges = (
            DiscoveredEdge(
                "machine_load_setpoint",
                "machine_load",
                "TAIL",
                "ARROW",
                "machine_load_setpoint --> machine_load",
            ),
            DiscoveredEdge(
                "machine_load",
                "temperature",
                "TAIL",
                "ARROW",
                "machine_load --> temperature",
            ),
        )
    selected_rows = end_row - start_row
    return DiscoveryReport(
        status=status,
        algorithm="fci",
        ci_test="kci",
        alpha=0.05,
        n_rows_input=len(data),
        n_rows_used=selected_rows,
        variables=(
            "machine_load_setpoint",
            "machine_load",
            "temperature",
        ),
        edges=tuple(edges),
        sampling_strategy="uniform_random",
        subsampled=False,
        regime_label=None,
        enforce_setpoint_tiers=False,
        assumptions=("Deterministic MCP integration fixture.",),
        limitations=("Fixture graph is not a physical mechanism claim.",),
        n_rows_window=selected_rows,
        window_start_row=start_row,
        window_end_row=end_row,
        boundary_evidence=assess_row_window_boundaries(
            len(data),
            start_row=start_row,
            end_row=end_row,
            boundary_positions=known_boundary_positions,
        ),
        source_dataset_fingerprint=compute_dataset_fingerprint(data),
    )


def _patch_investigation_discovery(monkeypatch, report_factory, *, calls=None):
    from causaltwin.mcp import investigation as investigation_module

    if calls is None:
        calls = []

    def fake_discover(
        self,
        data,
        regime_label=None,
        *,
        start_row=None,
        end_row=None,
        known_boundary_positions=None,
    ):
        _ = self, regime_label
        calls.append(
            {
                "start_row": start_row,
                "end_row": end_row,
                "known_boundary_positions": known_boundary_positions,
                "row_count": len(data),
            }
        )
        return report_factory(
            data,
            start_row=0 if start_row is None else start_row,
            end_row=len(data) if end_row is None else end_row,
            known_boundary_positions=known_boundary_positions,
        )

    monkeypatch.setattr(
        investigation_module.CausalDiscoveryEngine, "discover", fake_discover
    )
    return calls


def _fail_if_investigation_stage_runs(message):
    def fail(*args, **kwargs):
        _ = args, kwargs
        pytest.fail(message)

    return fail


def _call_investigation_tool(server, arguments: dict[str, object]):
    return asyncio.run(server.call_tool("investigate_failure", arguments))


def _load_simulator_dataset(server, *, sample_count: int = 120, seed: int = 17):
    loaded = _structured_result(
        _call_tool(
            server,
            {
                "source": "simulator",
                "sample_count": sample_count,
                "seed": seed,
            },
        )
    )
    return loaded["dataset_id"]


def test_investigate_failure_runs_and_serializes_the_complete_workflow(
    monkeypatch,
) -> None:
    import json

    from causaltwin.mcp import investigation as investigation_module

    server = server_module.create_server()
    data = _quality_dataframe(80)
    dataset_id = server.session_registry.register_dataset(data)

    def report_with_known_boundary(source, **kwargs):
        kwargs["known_boundary_positions"] = [40]
        return _investigation_report(source, **kwargs)

    calls = _patch_investigation_discovery(
        monkeypatch,
        report_with_known_boundary,
    )
    forwarded_reports = []
    real_estimate = investigation_module.CausalEffectEstimator.estimate

    def capture_estimator_report(self, *args, **kwargs):
        forwarded_reports.append(kwargs.get("discovery_report"))
        return real_estimate(self, *args, **kwargs)

    monkeypatch.setattr(
        investigation_module.CausalEffectEstimator,
        "estimate",
        capture_estimator_report,
    )

    tools = asyncio.run(server.list_tools())
    tool = next(tool for tool in tools if tool.name == "investigate_failure")
    assert set(tool.inputSchema["required"]) == {"treatment", "outcome"}
    assert "report_id" not in tool.inputSchema["properties"]
    assert "model_id" not in tool.inputSchema["properties"]
    assert "simulator_interventions" in tool.inputSchema["properties"]

    result = _structured_result(
        _call_investigation_tool(
            server,
            {
                "treatment": "machine_load",
                "outcome": "temperature",
                "start_row": 5,
                "end_row": 75,
                "known_boundary_positions": [40],
                "regime_reference_start": 0,
                "regime_reference_end": 30,
                "regime_current_start": 30,
                "regime_current_end": 60,
                "target_value": 0.6,
                "baseline_value": 0.5,
                "single_regime_confirmed": True,
            },
        )
    )

    assert calls == [
        {
            "start_row": 5,
            "end_row": 75,
            "known_boundary_positions": [40],
            "row_count": 80,
        }
    ]
    assert result["dataset"]["dataset_id"] == dataset_id
    assert result["dataset"]["row_count"] == 80
    assert result["data_quality"]["status"] in {"PASS", "WARNING"}
    assert result["regime_assessment"]["observational"]["status"] in {
        "STABLE",
        "CHANGE_DETECTED",
        "INSUFFICIENT_DATA",
    }
    assert result["regime_assessment"]["known_boundary_evidence"][
        "boundary_positions"
    ] == [40]
    assert result["discovery"]["report"]["window_start_row"] == 5
    assert result["discovery"]["report"]["window_end_row"] == 75
    assert result["discovery"]["model_id"]
    assert result["interventions"]["candidates"][0]["identification"]["status"] == (
        "IDENTIFIED"
    )
    assert result["effect_estimates"][0]["status"] == "ESTIMATED"
    assert result["intervention_simulation"]["status"] == "NOT_REQUESTED"
    assert result["stage_status"]["intervention_simulation"]["status"] == (
        "NOT_REQUESTED"
    )
    assert len(forwarded_reports) == 1
    assert forwarded_reports[0].to_dict() == result["discovery"]["report"]
    assert all(
        item["status"] in {"COMPLETED", "INSUFFICIENT_DATA", "UNAVAILABLE"}
        or item["status"] == "NOT_REQUESTED"
        for item in result["stage_status"].values()
    )
    json.dumps(result, allow_nan=False)


def test_investigate_failure_reports_missing_telemetry_and_session_isolation(
    monkeypatch,
) -> None:
    server_a = server_module.create_server()
    server_b = server_module.create_server()
    dataset_a = server_a.session_registry.register_dataset(_quality_dataframe(40))
    dataset_a_current = server_a.session_registry.register_dataset(
        _quality_dataframe(45)
    )
    data_b = _quality_dataframe(50)
    dataset_b = server_b.session_registry.register_dataset(data_b)
    assert dataset_a != dataset_a_current != dataset_b

    missing = _structured_result(
        _call_investigation_tool(
            server_module.create_server(),
            {"treatment": "machine_load", "outcome": "temperature"},
        )
    )
    assert missing["stage_status"]["telemetry"]["status"] == "FAILED"
    assert missing["stage_status"]["data_quality"]["status"] == "SKIPPED"

    calls = _patch_investigation_discovery(
        monkeypatch,
        lambda source, **kwargs: _investigation_report(source, **kwargs),
    )
    unknown = _structured_result(
        _call_investigation_tool(
            server_a,
            {
                "dataset_id": "ds_not_registered",
                "treatment": "machine_load",
                "outcome": "temperature",
            },
        )
    )
    assert unknown["stage_status"]["telemetry"]["status"] == "FAILED"
    assert unknown["dataset"]["dataset_id"] == "ds_not_registered"
    assert unknown["dataset"]["row_count"] is None
    assert calls == []

    result_a = _structured_result(
        _call_investigation_tool(
            server_a,
            {
                "treatment": "machine_load",
                "outcome": "temperature",
            },
        )
    )
    result_b = _structured_result(
        _call_investigation_tool(
            server_b,
            {
                "treatment": "machine_load",
                "outcome": "temperature",
            },
        )
    )
    assert result_a["dataset"]["dataset_id"] == dataset_a_current
    assert result_b["dataset"]["dataset_id"] == dataset_b
    assert result_a["dataset"]["row_count"] == 45
    assert result_b["dataset"]["row_count"] == 50
    explicit_a = _structured_result(
        _call_investigation_tool(
            server_a,
            {
                "dataset_id": dataset_a,
                "treatment": "machine_load",
                "outcome": "temperature",
            },
        )
    )
    assert explicit_a["dataset"]["dataset_id"] == dataset_a
    assert explicit_a["dataset"]["row_count"] == 40
    assert len(calls) == 3


def test_investigate_failure_stops_after_quality_failure_and_invalid_window(
    monkeypatch,
) -> None:
    server = server_module.create_server()
    invalid_data = _quality_dataframe(40, invalid_temperature=True)
    server.session_registry.register_dataset(invalid_data)
    discovery_calls = _patch_investigation_discovery(
        monkeypatch,
        _fail_if_investigation_stage_runs(
            "Discovery must not run after data-quality failure."
        ),
    )

    quality_failure = _structured_result(
        _call_investigation_tool(
            server,
            {"treatment": "machine_load", "outcome": "temperature"},
        )
    )
    assert quality_failure["data_quality"]["status"] == "FAIL"
    assert quality_failure["stage_status"]["discovery"]["status"] == "SKIPPED"
    assert discovery_calls == []

    valid_server = server_module.create_server()
    valid_server.session_registry.register_dataset(_quality_dataframe(40))
    invalid_window = _structured_result(
        _call_investigation_tool(
            valid_server,
            {
                "treatment": "machine_load",
                "outcome": "temperature",
                "start_row": 20,
                "end_row": 20,
            },
        )
    )
    assert invalid_window["stage_status"]["discovery_window"]["status"] == "FAILED"
    assert invalid_window["stage_status"]["discovery"]["status"] == "SKIPPED"
    assert discovery_calls == []


def test_investigation_quality_examples_serialize_timestamp_index_labels() -> None:
    import json

    import pandas as pd

    server = server_module.create_server()
    data = _quality_dataframe(40, invalid_temperature=True)
    data.index = pd.date_range("2025-01-01", periods=len(data), freq="h")
    server.session_registry.register_dataset(data)

    result = _structured_result(
        _call_investigation_tool(
            server,
            {"treatment": "machine_load", "outcome": "temperature"},
        )
    )

    assert result["data_quality"]["status"] == "FAIL"
    out_of_range_issue = next(
        issue
        for issue in result["data_quality"]["issues"]
        if issue["code"] == "out_of_range"
    )
    assert out_of_range_issue["example_indices"] == [
        data.index[5].isoformat()
    ]
    assert result["stage_status"]["discovery"]["status"] == "SKIPPED"
    json.dumps(result, allow_nan=False)


def test_investigate_failure_keeps_boundary_and_regime_unavailability_explicit(
    monkeypatch,
) -> None:
    server = server_module.create_server()
    server.session_registry.register_dataset(_quality_dataframe(40))
    _patch_investigation_discovery(
        monkeypatch,
        lambda source, **kwargs: _investigation_report(source, **kwargs),
    )

    result = _structured_result(
        _call_investigation_tool(
            server,
            {"treatment": "machine_load", "outcome": "temperature"},
        )
    )
    assert result["regime_assessment"]["observational"]["status"] == "UNAVAILABLE"
    assert result["stage_status"]["regime_assessment"]["status"] == "UNAVAILABLE"
    assert result["regime_assessment"]["known_boundary_evidence"] == {
        "assessment_available": False,
        "crosses_known_boundary": None,
        "boundary_positions": [],
        "explanation": result["discovery"]["report"]["boundary_evidence"][
            "explanation"
        ],
    }


def test_stable_regime_monitor_does_not_authorize_effect_estimation(
    monkeypatch,
) -> None:
    from types import SimpleNamespace

    from causaltwin.mcp import investigation as investigation_module

    server = server_module.create_server()
    server.session_registry.register_dataset(_quality_dataframe(40))
    _patch_investigation_discovery(
        monkeypatch,
        lambda source, **kwargs: _investigation_report(source, **kwargs),
    )

    def stable_report(self, reference, current):
        _ = self, reference, current
        return SimpleNamespace(
            status="STABLE",
            to_dict=lambda: {"status": "STABLE"},
        )

    monkeypatch.setattr(
        investigation_module.RegimeMonitor, "assess", stable_report
    )
    monkeypatch.setattr(
        investigation_module.CausalEffectEstimator,
        "estimate",
        _fail_if_investigation_stage_runs(
            "A stable monitor result must not authorize estimation."
        ),
    )
    result = _structured_result(
        _call_investigation_tool(
            server,
            {
                "treatment": "machine_load",
                "outcome": "temperature",
                "regime_reference_start": 0,
                "regime_reference_end": 20,
                "regime_current_start": 20,
                "regime_current_end": 40,
                "target_value": 0.6,
            },
        )
    )
    assert result["regime_assessment"]["observational"]["status"] == "STABLE"
    assert result["interventions"]["candidates"][0]["identification"]["status"] == (
        "IDENTIFIED"
    )
    assert result["stage_status"]["effect_estimation"]["status"] == "SKIPPED"
    assert "single_regime_confirmed" in result["effect_estimates"][0]["reason"]


def test_investigate_failure_stops_when_discovery_raises(monkeypatch) -> None:
    from causaltwin.mcp import investigation as investigation_module

    server = server_module.create_server()
    dataset_id = _load_simulator_dataset(server, sample_count=40)

    def fail_discovery(
        self,
        data,
        regime_label=None,
        *,
        start_row=None,
        end_row=None,
        known_boundary_positions=None,
    ):
        _ = self, data, regime_label, start_row, end_row, known_boundary_positions
        raise ValueError("fixture discovery failure")

    monkeypatch.setattr(
        investigation_module.CausalDiscoveryEngine, "discover", fail_discovery
    )
    result = _structured_result(
        _call_investigation_tool(
            server,
            {
                "dataset_id": dataset_id,
                "treatment": "machine_load",
                "outcome": "temperature",
                "simulator_interventions": {"coolant_setpoint": 38.0},
            },
        )
    )
    assert result["stage_status"]["discovery"]["status"] == "FAILED"
    assert "fixture discovery failure" in result["stage_status"]["discovery"]["reason"]
    assert result["stage_status"]["scm_construction"]["status"] == "SKIPPED"
    assert result["stage_status"]["intervention_simulation"]["status"] == (
        "COMPLETED"
    )
    assert result["interventions"]["candidates"] == []


def test_investigate_failure_abstains_after_insufficient_discovery_or_identification(
    monkeypatch,
) -> None:
    from causaltwin.discovery.models import DiscoveredEdge
    from causaltwin.mcp import investigation as investigation_module

    server = server_module.create_server()
    server.session_registry.register_dataset(_quality_dataframe(40))
    _patch_investigation_discovery(
        monkeypatch,
        lambda source, **kwargs: _investigation_report(
            source, **kwargs, status="INSUFFICIENT_DATA", edges=()
        ),
    )
    scm_calls = []
    real_fit = investigation_module.SCMBuilder.fit

    def fail_if_scm_build_runs(*_args, **_kwargs):
        _ = _args, _kwargs
        scm_calls.append(True)
        raise AssertionError("SCM construction must stop after insufficient discovery.")

    monkeypatch.setattr(
        investigation_module.SCMBuilder,
        "fit",
        fail_if_scm_build_runs,
    )

    insufficient = _structured_result(
        _call_investigation_tool(
            server,
            {"treatment": "machine_load", "outcome": "temperature"},
        )
    )
    assert insufficient["stage_status"]["discovery"]["status"] == (
        "INSUFFICIENT_DATA"
    )
    assert insufficient["stage_status"]["scm_construction"]["status"] == "SKIPPED"
    assert scm_calls == []
    monkeypatch.setattr(investigation_module.SCMBuilder, "fit", real_fit)

    server = server_module.create_server()
    server.session_registry.register_dataset(_quality_dataframe(40))
    no_path = _investigation_report(
        _quality_dataframe(40),
        start_row=0,
        end_row=40,
        edges=(
            DiscoveredEdge(
                "machine_load_setpoint",
                "machine_load",
                "TAIL",
                "TAIL",
                "machine_load_setpoint --- machine_load",
            ),
        ),
    )
    def return_no_path(source, **kwargs):
        _ = source, kwargs
        return no_path

    _patch_investigation_discovery(monkeypatch, return_no_path)
    monkeypatch.setattr(
        investigation_module.CausalEffectEstimator,
        "estimate",
        _fail_if_investigation_stage_runs(
            "Estimation must not run after identification abstains."
        ),
    )
    abstained = _structured_result(
        _call_investigation_tool(
            server,
            {
                "treatment": "machine_load",
                "outcome": "temperature",
                "target_value": 0.6,
                "single_regime_confirmed": True,
            },
        )
    )
    assert abstained["stage_status"]["intervention_identification"]["status"] == (
        "ABSTAINED"
    )
    assert abstained["stage_status"]["effect_estimation"]["status"] == "SKIPPED"
    assert abstained["effect_estimates"][0]["status"] == "SKIPPED"


def test_investigate_failure_consistency_failure_prevents_estimation(
    monkeypatch,
) -> None:
    from dataclasses import replace

    from causaltwin.mcp import investigation as investigation_module

    server = server_module.create_server()
    data = _quality_dataframe(40)
    server.session_registry.register_dataset(data)
    _patch_investigation_discovery(
        monkeypatch,
        lambda source, **kwargs: _investigation_report(source, **kwargs),
    )
    real_fit = investigation_module.SCMBuilder.fit

    def build_from_different_report(self, source, report, **kwargs):
        mismatched = replace(
            report,
            limitations=("Changed lineage for consistency test.",),
        )
        return real_fit(self, source, mismatched, **kwargs)

    monkeypatch.setattr(
        investigation_module.SCMBuilder, "fit", build_from_different_report
    )
    monkeypatch.setattr(
        investigation_module.CausalEffectEstimator,
        "estimate",
        _fail_if_investigation_stage_runs(
            "Estimation must not run after report/SCM validation fails."
        ),
    )

    result = _structured_result(
        _call_investigation_tool(
            server,
            {
                "treatment": "machine_load",
                "outcome": "temperature",
                "target_value": 0.6,
                "single_regime_confirmed": True,
            },
        )
    )
    assert result["stage_status"]["scm_construction"]["status"] == "FAILED"
    assert "lineage validation failed" in result["stage_status"][
        "scm_construction"
    ]["reason"]
    assert result["stage_status"]["intervention_identification"]["status"] == (
        "SKIPPED"
    )


def test_investigate_failure_does_not_import_simulator_ground_truth(
    monkeypatch,
) -> None:
    import builtins

    server = server_module.create_server()
    server.session_registry.register_dataset(_quality_dataframe(40))
    _patch_investigation_discovery(
        monkeypatch,
        lambda source, **kwargs: _investigation_report(
            source, **kwargs, status="INSUFFICIENT_DATA", edges=()
        ),
    )
    original_import = builtins.__import__

    def guard_ground_truth(name, *args, **kwargs):
        if name == "causaltwin.engine.ground_truth":
            raise AssertionError("Runtime investigation accessed simulator ground truth.")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guard_ground_truth)
    result = _structured_result(
        _call_investigation_tool(
            server,
            {"treatment": "machine_load", "outcome": "temperature"},
        )
    )
    assert result["stage_status"]["discovery"]["status"] == "INSUFFICIENT_DATA"


def test_investigation_runs_multiple_explicit_simulations_separately(
    monkeypatch,
) -> None:
    import json

    server = server_module.create_server()
    dataset_id = _load_simulator_dataset(server)
    _patch_investigation_discovery(
        monkeypatch,
        lambda source, **kwargs: _investigation_report(source, **kwargs),
    )

    result = _structured_result(
        _call_investigation_tool(
            server,
            {
                "dataset_id": dataset_id,
                "treatment": "machine_load",
                "outcome": "temperature",
                "target_value": 0.6,
                "baseline_value": 0.5,
                "single_regime_confirmed": True,
                "temporal_continuity_confirmed": True,
                "simulator_interventions": {
                    "coolant_setpoint": 38.0,
                    "machine_load_setpoint": 0.25,
                },
            },
        )
    )

    simulation = result["intervention_simulation"]
    assert result["stage_status"]["intervention_simulation"]["status"] == (
        "COMPLETED"
    )
    assert simulation["status"] == "COMPLETED"
    assert simulation["simulation_only"] is True
    assert simulation["seed"] == 17
    assert simulation["n_observations"] == 120
    assert [
        item["control_variable"]
        for item in simulation["requested_interventions"]
    ] == ["coolant_setpoint", "machine_load_setpoint"]
    assert len(simulation["experiments"]) == 2
    assert all(
        item["evidence_classification"] == "EXPLORATORY_SIMULATOR_EXPERIMENT"
        and item["status"] == "COMPLETED"
        for item in simulation["experiments"]
    )
    assert all(
        "baseline_metrics" in item and "metric_deltas" in item
        for item in simulation["experiments"]
    )
    assert result["interventions"]["candidates"][0]["identification"]["status"] == (
        "IDENTIFIED"
    )
    assert result["effect_estimates"][0]["status"] == "UNSUPPORTED"
    assert result["stage_status"]["effect_estimation"]["status"] == "ABSTAINED"
    assert all(
        "metric_deltas" not in estimate for estimate in result["effect_estimates"]
    )
    json.dumps(result, allow_nan=False)


def test_investigation_reports_invalid_simulations_without_losing_causal_results(
    monkeypatch,
) -> None:
    server = server_module.create_server()
    dataset_id = _load_simulator_dataset(server)
    _patch_investigation_discovery(
        monkeypatch,
        lambda source, **kwargs: _investigation_report(source, **kwargs),
    )

    result = _structured_result(
        _call_investigation_tool(
            server,
            {
                "dataset_id": dataset_id,
                "treatment": "machine_load",
                "outcome": "temperature",
                "simulator_interventions": {
                    "temperature": 50.0,
                    "coolant_setpoint": 100.0,
                },
            },
        )
    )

    assert result["stage_status"]["discovery"]["status"] == "COMPLETED"
    assert result["discovery"]["report_id"]
    assert result["interventions"]["candidates"][0]["identification"]["status"] == (
        "IDENTIFIED"
    )
    assert result["stage_status"]["intervention_simulation"]["status"] == "FAILED"
    experiments = result["intervention_simulation"]["experiments"]
    assert all(item["status"] == "FAILED" for item in experiments)
    assert "not permitted" in experiments[0]["reason"]
    assert "outside permitted range" in experiments[1]["reason"]


def test_investigation_simulation_unavailable_without_scenario_and_session_isolated(
    monkeypatch,
) -> None:
    server_a = server_module.create_server()
    server_b = server_module.create_server()
    dataset_a = _load_simulator_dataset(server_a)
    dataset_b = server_b.session_registry.register_dataset(_quality_dataframe(120))
    _patch_investigation_discovery(
        monkeypatch,
        lambda source, **kwargs: _investigation_report(source, **kwargs),
    )

    missing_context = _structured_result(
        _call_investigation_tool(
            server_b,
            {
                "dataset_id": dataset_b,
                "treatment": "machine_load",
                "outcome": "temperature",
                "simulator_interventions": {"coolant_setpoint": 38.0},
            },
        )
    )
    assert missing_context["stage_status"]["intervention_simulation"]["status"] == (
        "UNAVAILABLE"
    )
    assert missing_context["intervention_simulation"]["experiments"][0][
        "status"
    ] == "UNAVAILABLE"

    current_non_simulator_id = server_a.session_registry.register_dataset(
        _quality_dataframe(120)
    )
    no_fallback = _structured_result(
        _call_investigation_tool(
            server_a,
            {
                "treatment": "machine_load",
                "outcome": "temperature",
                "simulator_interventions": {"coolant_setpoint": 38.0},
            },
        )
    )
    assert no_fallback["dataset"]["dataset_id"] == current_non_simulator_id
    assert no_fallback["stage_status"]["intervention_simulation"]["status"] == (
        "UNAVAILABLE"
    )

    cross_session = _structured_result(
        _call_investigation_tool(
            server_b,
            {
                "dataset_id": dataset_a,
                "treatment": "machine_load",
                "outcome": "temperature",
                "simulator_interventions": {"coolant_setpoint": 38.0},
            },
        )
    )
    assert cross_session["stage_status"]["telemetry"]["status"] == "FAILED"
    assert cross_session["stage_status"]["intervention_simulation"]["status"] == (
        "UNAVAILABLE"
    )


def test_investigation_simulator_failure_does_not_discard_causal_report(
    monkeypatch,
) -> None:
    from causaltwin.engine.simulator import FactorySimulator

    server = server_module.create_server()
    dataset_id = _load_simulator_dataset(server)
    _patch_investigation_discovery(
        monkeypatch,
        lambda source, **kwargs: _investigation_report(source, **kwargs),
    )

    def fail_simulation(*args, **kwargs):
        _ = args, kwargs
        raise RuntimeError("paired simulator failure fixture")

    monkeypatch.setattr(FactorySimulator, "run_paired", fail_simulation)
    result = _structured_result(
        _call_investigation_tool(
            server,
            {
                "dataset_id": dataset_id,
                "treatment": "machine_load",
                "outcome": "temperature",
                "simulator_interventions": {"coolant_setpoint": 38.0},
            },
        )
    )

    assert result["stage_status"]["intervention_simulation"]["status"] == "FAILED"
    assert "paired simulator failure fixture" in result["intervention_simulation"][
        "experiments"
    ][0]["reason"]
    assert result["discovery"]["report_id"]
    assert result["interventions"]["candidates"][0]["identification"]["status"] == (
        "IDENTIFIED"
    )


def test_exploratory_simulation_does_not_upgrade_identification_abstention(
    monkeypatch,
) -> None:
    from causaltwin.discovery.models import DiscoveredEdge
    from causaltwin.mcp import investigation as investigation_module

    server = server_module.create_server()
    dataset_id = _load_simulator_dataset(server)
    no_path = _investigation_report(
        server.session_registry.get_dataset(dataset_id),
        start_row=0,
        end_row=120,
        edges=(
            DiscoveredEdge(
                "machine_load_setpoint",
                "machine_load",
                "TAIL",
                "TAIL",
                "machine_load_setpoint --- machine_load",
            ),
        ),
    )

    def return_no_path(source, **kwargs):
        _ = source, kwargs
        return no_path

    _patch_investigation_discovery(monkeypatch, return_no_path)
    monkeypatch.setattr(
        investigation_module.CausalEffectEstimator,
        "estimate",
        _fail_if_investigation_stage_runs(
            "Estimation must remain gated after identification abstains."
        ),
    )

    result = _structured_result(
        _call_investigation_tool(
            server,
            {
                "dataset_id": dataset_id,
                "treatment": "machine_load",
                "outcome": "temperature",
                "target_value": 0.6,
                "single_regime_confirmed": True,
                "simulator_interventions": {"coolant_setpoint": 38.0},
            },
        )
    )

    candidates = result["interventions"]["candidates"]
    assert candidates[0]["identification"]["status"] == "UNSUPPORTED"
    assert result["stage_status"]["effect_estimation"]["status"] == "SKIPPED"
    assert result["stage_status"]["intervention_simulation"]["status"] == (
        "COMPLETED"
    )
    experiment = result["intervention_simulation"]["experiments"][0]
    assert experiment["evidence_classification"] == (
        "EXPLORATORY_SIMULATOR_EXPERIMENT"
    )
    assert experiment["control_variable"] == "coolant_setpoint"
    assert all(
        candidate["treatment"] != experiment["control_variable"]
        for candidate in candidates
    )
