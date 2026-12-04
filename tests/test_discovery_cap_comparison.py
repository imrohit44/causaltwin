"""Tests for matched nested discovery cap evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from causaltwin.discovery import DISCOVERY_COLUMNS
from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.evaluation import discovery_cap_comparison as comparison
from causaltwin.evaluation.discovery_cap_comparison import (
    _matched_order,
    run_matched_cap_comparison,
)


def test_matched_orders_are_nested_and_match_legacy_400_row_membership() -> None:
    for seed in (100, 101, 102, 103, 104):
        order = _matched_order(5000, seed, 400)
        rng = np.random.default_rng(seed)
        legacy_400 = np.sort(rng.choice(5000, size=400, replace=False))
        assert set(order[:400]) == set(legacy_400)
        assert len(set(order[:800])) == 800
        assert set(order[:200]) < set(order[:400]) < set(order[:800])


def test_matched_cap_report_tracks_samples_and_endpoint_semantics(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict[tuple[str, int, int], set[int]] = {}
    captured_calls: list[tuple[str, int, int]] = []

    class FakeEngine:
        def __init__(self, config: object) -> None:
            self.config = config

        def discover(self, frame: pd.DataFrame, **kwargs: object) -> DiscoveryReport:
            cap = len(frame)
            seed = self.config.seed  # type: ignore[attr-defined]
            regime = str(kwargs["regime_label"])
            captured[(regime, seed, cap)] = set(frame.index)
            captured_calls.append((regime, seed, cap))
            first, second = DISCOVERY_COLUMNS[:2]
            if cap == 200:
                edge = DiscoveredEdge(first, second, "CIRCLE", "CIRCLE", f"{first} o-o {second}")
            elif cap == 400:
                edge = DiscoveredEdge(first, second, "CIRCLE", "ARROW", f"{first} o-> {second}")
            else:
                edge = DiscoveredEdge(first, second, "TAIL", "ARROW", f"{first} --> {second}")
            return DiscoveryReport(
                status="SUCCESS",
                algorithm="fci",
                ci_test="kci",
                alpha=self.config.alpha,  # type: ignore[attr-defined]
                n_rows_input=cap,
                n_rows_window=cap,
                window_start_row=0,
                window_end_row=cap,
                n_rows_used=cap,
                variables=DISCOVERY_COLUMNS,
                edges=(edge,),
                sampling_strategy="uniform_random",
                subsampled=False,
                regime_label=str(kwargs["regime_label"]),
                enforce_setpoint_tiers=self.config.enforce_setpoint_tiers,  # type: ignore[attr-defined]
                assumptions=(),
                limitations=(),
            )

    monkeypatch.setattr(comparison, "CausalDiscoveryEngine", FakeEngine)
    data = pd.DataFrame({column: np.arange(1600) for column in DISCOVERY_COLUMNS})
    result = run_matched_cap_comparison(
        data,
        dataset_seed=42,
        regime_shift_timestep=800,
        caps=(200, 400, 800),
        resampling_seeds=(100, 101),
    )
    partial = run_matched_cap_comparison(
        data,
        dataset_seed=42,
        regime_shift_timestep=800,
        caps=(200, 400),
        requested_caps=(200, 400, 800),
        incomplete_cap_reasons={800: "Interrupted for test."},
        resampling_seeds=(100, 101),
    )
    assert len(captured_calls) == 20
    for regime, offset in (("pre_shift", 0), ("post_shift", 800)):
        for seed in (100, 101):
            rows_200 = captured[(regime, seed, 200)]
            rows_400 = captured[(regime, seed, 400)]
            rows_800 = captured[(regime, seed, 800)]
            assert rows_200 < rows_400 < rows_800
            assert all(offset <= row < offset + 800 for row in rows_800)

    pre = result["regimes"]["pre_shift"]
    assert pre["caps"]["200"]["adjacencies"][0]["edge_state_frequency"] == {
        "CIRCLE-CIRCLE": {"count": 2, "frequency_per_repetition": 1.0}
    }
    assert pre["caps"]["400"]["adjacencies"][0]["edge_state_frequency"] == {
        "CIRCLE-ARROW": {"count": 2, "frequency_per_repetition": 1.0}
    }
    assert pre["caps"]["800"]["adjacencies"][0]["edge_state_frequency"] == {
        "TAIL-ARROW": {"count": 2, "frequency_per_repetition": 1.0}
    }
    assert pre["caps"]["200"]["summary"]["mean_unresolved_edge_count"] == 1.0
    assert pre["caps"]["800"]["summary"]["mean_definitely_directed_edge_count"] == 1.0
    assert all(cap["peak_memory"]["status"] == "NOT_MEASURED" for cap in pre["caps"].values())
    assert result["metadata"]["background_setpoint_constraints"] is False
    assert partial["regimes"]["pre_shift"]["caps"]["800"]["status"] == "NOT_COMPLETED"
    assert partial["regimes"]["pre_shift"]["caps"]["800"]["failure"]["reason"] == "Interrupted for test."


def test_cap_comparison_requires_matched_400_and_valid_windows() -> None:
    data = pd.DataFrame({column: np.arange(400) for column in DISCOVERY_COLUMNS})
    with pytest.raises(ValueError, match="include 400"):
        run_matched_cap_comparison(data, dataset_seed=42, regime_shift_timestep=200, caps=(200, 800))
    with pytest.raises(ValueError, match="at least the largest"):
        run_matched_cap_comparison(data, dataset_seed=42, regime_shift_timestep=200, caps=(200, 400, 800))
