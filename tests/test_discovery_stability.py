"""Tests for fixed-dataset observational discovery stability reporting."""

from __future__ import annotations

import pandas as pd
import pytest

from causaltwin.discovery import DISCOVERY_COLUMNS
from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.evaluation.discovery_stability import (
    _mean_pairwise_jaccard,
    run_fixed_dataset_stability,
)


def test_jaccard_empty_union_is_one_and_single_run_is_unavailable() -> None:
    assert _mean_pairwise_jaccard([set(), set()]) == 1.0
    assert _mean_pairwise_jaccard([set()]) is None


def test_fixed_dataset_frequency_uses_actual_endpoint_marks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from causaltwin.evaluation import discovery_stability

    data = pd.DataFrame({column: range(40) for column in DISCOVERY_COLUMNS})
    configs = []

    class FakeEngine:
        def __init__(self, config: object) -> None:
            configs.append(config)
            self.config = config

        def discover(self, frame: pd.DataFrame, **kwargs: object) -> DiscoveryReport:
            start = int(kwargs["start_row"])
            end = int(kwargs["end_row"])
            seed = self.config.seed  # type: ignore[attr-defined]
            edges = ()
            if start == 0 and seed == 10:
                edges = (
                    DiscoveredEdge(
                        DISCOVERY_COLUMNS[0], DISCOVERY_COLUMNS[1],
                        "TAIL", "ARROW", f"{DISCOVERY_COLUMNS[0]} --> {DISCOVERY_COLUMNS[1]}",
                    ),
                )
            elif start == 0 and seed == 11:
                edges = (
                    DiscoveredEdge(
                        DISCOVERY_COLUMNS[0], DISCOVERY_COLUMNS[1],
                        "CIRCLE", "CIRCLE", f"{DISCOVERY_COLUMNS[0]} o-o {DISCOVERY_COLUMNS[1]}",
                    ),
                )
            else:
                edges = (
                    DiscoveredEdge(
                        DISCOVERY_COLUMNS[0], DISCOVERY_COLUMNS[1],
                        "TAIL", "TAIL", f"{DISCOVERY_COLUMNS[0]} --- {DISCOVERY_COLUMNS[1]}",
                    ),
                )
            return DiscoveryReport(
                status="SUCCESS",
                algorithm="fci",
                ci_test="kci",
                alpha=self.config.alpha,  # type: ignore[attr-defined]
                n_rows_input=len(frame),
                n_rows_window=end - start,
                window_start_row=start,
                window_end_row=end,
                n_rows_used=min(end - start, self.config.max_samples),  # type: ignore[attr-defined]
                variables=DISCOVERY_COLUMNS,
                edges=edges,
                sampling_strategy="uniform_random",
                subsampled=end - start > self.config.max_samples,  # type: ignore[attr-defined]
                regime_label=str(kwargs["regime_label"]),
                enforce_setpoint_tiers=self.config.enforce_setpoint_tiers,  # type: ignore[attr-defined]
                assumptions=(),
                limitations=(),
            )

    monkeypatch.setattr(discovery_stability, "CausalDiscoveryEngine", FakeEngine)
    result = run_fixed_dataset_stability(
        data,
        dataset_seed=42,
        regime_shift_timestep=20,
        resampling_seeds=(10, 11, 12),
        max_samples=10,
    )
    repeated = run_fixed_dataset_stability(
        data,
        dataset_seed=42,
        regime_shift_timestep=20,
        resampling_seeds=(10, 11, 12),
        max_samples=10,
    )

    def without_runtime(value: object) -> object:
        if isinstance(value, dict):
            return {k: without_runtime(v) for k, v in value.items() if k != "runtime_seconds"}
        if isinstance(value, list):
            return [without_runtime(item) for item in value]
        return value

    assert without_runtime(result) == without_runtime(repeated)
    assert len(configs) == 12
    assert {config.algorithm for config in configs} == {"fci"}
    assert {config.ci_test for config in configs} == {"kci"}
    assert {config.alpha for config in configs} == {0.05}
    assert {config.max_samples for config in configs} == {10}
    assert {config.enforce_setpoint_tiers for config in configs} == {False}
    assert {config.seed for config in configs} == {10, 11, 12}

    pre = result["regimes"]["pre_shift"]
    first_pair = pre["adjacencies"][0]
    assert first_pair["pair"] == [DISCOVERY_COLUMNS[0], DISCOVERY_COLUMNS[1]]
    assert first_pair["adjacency_count"] == 3
    assert first_pair["adjacency_frequency"] == 1.0
    assert first_pair["edge_state_frequency"] == {
        "CIRCLE-CIRCLE": {"count": 1, "frequency_per_repetition": pytest.approx(1 / 3)},
        "TAIL-ARROW": {"count": 1, "frequency_per_repetition": pytest.approx(1 / 3)},
        "TAIL-TAIL": {"count": 1, "frequency_per_repetition": pytest.approx(1 / 3)},
    }
    assert first_pair["orientation_stability"]["definitely_directed_repetitions"] == 1
    assert first_pair["orientation_stability"]["agreement"] == 1.0
    assert pre["per_run"][0]["edges"][0]["target_endpoint"] == "ARROW"
    assert result["metadata"]["enforce_setpoint_tiers"] is False
    assert result["metadata"]["resampling_seeds"] == [10, 11, 12]


def test_fixed_dataset_stability_rejects_too_few_seeds() -> None:
    data = pd.DataFrame({column: range(40) for column in DISCOVERY_COLUMNS})
    with pytest.raises(ValueError, match="At least two"):
        run_fixed_dataset_stability(
            data,
            dataset_seed=42,
            regime_shift_timestep=20,
            resampling_seeds=(5,),
        )
