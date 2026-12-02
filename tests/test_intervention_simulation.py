"""Tests for matched, simulator-only intervention comparisons."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest

from causaltwin.engine.intervention_simulation import (
    simulate_intervention_comparison,
)
from causaltwin.engine.simulator import (
    FactorySimulator,
    load_simulator_config,
)

CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "simulator.yaml"


def _config():
    return load_simulator_config(CONFIG_PATH)


def test_paired_runs_reuse_random_innovations_across_interventions() -> None:
    config = _config()
    seed = 17
    baseline = FactorySimulator(config).run_paired(n_samples=10000, seed=seed)
    coolant = FactorySimulator(config).run_paired(
        n_samples=10000,
        interventions={"coolant_setpoint": 38.0},
        seed=seed,
    )
    load = FactorySimulator(config).run_paired(
        n_samples=10000,
        interventions={"machine_load_setpoint": 0.25},
        seed=seed,
    )
    baseline_again = FactorySimulator(config).run_paired(
        n_samples=10000, seed=seed
    )

    pd.testing.assert_frame_equal(baseline, baseline_again)
    pd.testing.assert_series_equal(baseline["machine_load"], coolant["machine_load"])
    pd.testing.assert_series_equal(baseline["vibration"], coolant["vibration"])
    pd.testing.assert_series_equal(baseline["pressure"], coolant["pressure"])
    pd.testing.assert_series_equal(baseline["failure"], coolant["failure"])
    pd.testing.assert_series_equal(
        baseline["coolant_setpoint"], load["coolant_setpoint"]
    )
    pd.testing.assert_series_equal(baseline["coolant_flow"], load["coolant_flow"])
    assert coolant["temperature"].mean() < baseline["temperature"].mean()
    assert load["failure"].mean() < baseline["failure"].mean()


@pytest.mark.parametrize(
    ("control_variable", "value", "error"),
    [
        ("unknown_control", 0.5, ValueError),
        ("temperature", 50.0, ValueError),
        ("machine_load_setpoint", 1.5, ValueError),
        ("coolant_setpoint", 4.9, ValueError),
        ("machine_load_setpoint", True, TypeError),
        ("machine_load_setpoint", float("nan"), ValueError),
    ],
)
def test_intervention_requests_are_validated(
    control_variable: str, value: object, error: type[Exception]
) -> None:
    with pytest.raises(error):
        simulate_intervention_comparison(
            _config(),
            scenario_id="ds_test",
            control_variable=control_variable,
            intervention_value=value,
            seed=17,
            n_observations=100,
        )


def test_intervention_result_metrics_deltas_and_json_serialization(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        FactorySimulator,
        "get_ground_truth",
        Mock(
            side_effect=AssertionError(
                "intervention reporting must not read simulator ground truth"
            )
        ),
    )
    result = simulate_intervention_comparison(
        _config(),
        scenario_id="ds_scenario",
        control_variable="coolant_setpoint",
        intervention_value=38.0,
        seed=17,
        n_observations=10000,
    )
    payload = result.to_dict()

    assert payload["scenario_id"] == "ds_scenario"
    assert payload["control_variable"] == "coolant_setpoint"
    assert payload["intervention_value"] == 38.0
    assert payload["baseline_metrics"]["n_observations"] == 10000
    assert payload["intervention_metrics"]["n_observations"] == 10000
    assert payload["baseline_metrics"]["failure_count"] == int(
        payload["baseline_metrics"]["failure_rate"] * 10000
    )
    assert payload["metric_deltas"]["mean_temperature"]["absolute_change"] == pytest.approx(
        payload["intervention_metrics"]["mean_temperature"]
        - payload["baseline_metrics"]["mean_temperature"]
    )
    assert payload["metric_deltas"]["mean_temperature"]["relative_change"] is not None
    assert payload["simulation_only"] is True
    assert "ground_truth" not in payload
    json.dumps(payload, allow_nan=False)


def test_cooling_and_load_outcomes_remain_distinct() -> None:
    config = _config()
    cooling = simulate_intervention_comparison(
        config,
        scenario_id="ds_cooling",
        control_variable="coolant_setpoint",
        intervention_value=38.0,
        seed=17,
        n_observations=10000,
    )
    load = simulate_intervention_comparison(
        config,
        scenario_id="ds_load",
        control_variable="machine_load_setpoint",
        intervention_value=0.25,
        seed=17,
        n_observations=10000,
    )

    assert cooling.baseline_metrics["mean_temperature"] - cooling.intervention_metrics[
        "mean_temperature"
    ] > 5.0
    assert abs(
        cooling.metric_deltas["failure_rate"]["absolute_change"] or 0.0
    ) < 0.015
    assert (
        load.metric_deltas["failure_rate"]["absolute_change"] or 0.0
    ) < -0.05

