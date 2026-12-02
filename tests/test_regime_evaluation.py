"""Tests for reproducible offline regime-specific discovery evaluation."""

from __future__ import annotations

import ast
from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import pytest

from causaltwin._windows import assess_row_window_boundaries
from causaltwin.discovery import (
    CONTINUOUS_DISCOVERY_COLUMNS,
    DISCOVERY_COLUMNS,
)
from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.engine import load_simulator_config
from causaltwin.evaluation import (
    LatentProjectedGraph,
    run_regime_evaluation,
    score_discovery_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SIMULATOR_CONFIG = PROJECT_ROOT / "configs" / "simulator.yaml"


def _report(
    variables: tuple[str, ...],
    edges: tuple[DiscoveredEdge, ...],
) -> DiscoveryReport:
    return DiscoveryReport(
        status="SUCCESS",
        algorithm="fci",
        ci_test="kci",
        alpha=0.05,
        n_rows_input=100,
        n_rows_used=100,
        variables=variables,
        edges=edges,
        sampling_strategy="uniform_random",
        subsampled=False,
        regime_label=None,
        enforce_setpoint_tiers=False,
        assumptions=(),
        limitations=(),
    )


def test_recovery_metrics_distinguish_adjacency_orientation_and_unresolved() -> None:
    truth = LatentProjectedGraph(
        variables=("a", "b", "c", "d"),
        directed_edges=(("a", "b"), ("b", "c"), ("c", "d")),
        bidirected_edges=(),
        reachable_from={"a": ("b", "c", "d"), "b": ("c", "d"), "c": ("d",), "d": ()},
    )
    report = _report(
        truth.variables,
        (
            DiscoveredEdge("a", "b", "CIRCLE", "ARROW", "a o-> b"),
            DiscoveredEdge("c", "b", "TAIL", "ARROW", "c --> b"),
            DiscoveredEdge("c", "d", "TAIL", "ARROW", "c --> d"),
            DiscoveredEdge("a", "d", "TAIL", "ARROW", "a --> d"),
        ),
    )

    metrics = score_discovery_report(report, truth)

    assert metrics["adjacency_tp"] == 3
    assert metrics["adjacency_fp"] == 1
    assert metrics["adjacency_precision"] == pytest.approx(0.75)
    assert metrics["adjacency_recall"] == pytest.approx(1.0)
    assert metrics["adjacency_f1"] == pytest.approx(6 / 7)
    assert metrics["directed_edge_tp"] == 1
    assert metrics["directed_edge_fp"] == 2
    assert metrics["directed_edge_fn"] == 2
    assert metrics["directed_edge_precision"] == pytest.approx(1 / 3)
    assert metrics["directed_edge_recall"] == pytest.approx(1 / 3)
    assert metrics["directed_edge_f1"] == pytest.approx(1 / 3)
    assert metrics["correctly_unresolved_true_edges"] == 1
    assert metrics["incorrectly_oriented_true_edges"] == 1
    assert metrics["structural_hamming_distance"] is None


def test_shd_and_false_temperature_failure_direct_claim() -> None:
    variables = ("temperature", "failure", "load")
    truth = LatentProjectedGraph(
        variables=variables,
        directed_edges=(("load", "failure"),),
        bidirected_edges=(),
        reachable_from={
            "temperature": (),
            "failure": (),
            "load": ("failure",),
        },
    )
    report = _report(
        variables,
        (
            DiscoveredEdge(
                "temperature", "failure", "TAIL", "ARROW", "temperature --> failure"
            ),
        ),
    )

    metrics = score_discovery_report(report, truth)

    assert metrics["false_direct_temperature_failure_claim_count"] == 1
    assert metrics["false_direct_temperature_failure_claim_edges"] == [
        "temperature --> failure"
    ]
    assert metrics["structural_hamming_distance"] == 2
    assert "One edit per adjacency" in metrics["structural_hamming_distance_note"]


def test_graph_scoring_rejects_missing_duplicate_and_undeclared_variables() -> None:
    truth = LatentProjectedGraph(
        variables=("a", "b"),
        directed_edges=(("a", "b"),),
        bidirected_edges=(),
        reachable_from={"a": ("b",), "b": ()},
    )
    with pytest.raises(ValueError, match="variable sets differ"):
        score_discovery_report(_report(("a", "c"), ()), truth)
    with pytest.raises(ValueError, match="must be unique"):
        score_discovery_report(_report(("a", "a"), ()), truth)

    undeclared = _report(
        truth.variables,
        (DiscoveredEdge("a", "c", "TAIL", "ARROW", "a --> c"),),
    )
    with pytest.raises(ValueError, match="not declared"):
        score_discovery_report(undeclared, truth)


def test_regime_evaluation_is_seeded_windowed_and_variable_fair(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from causaltwin.evaluation import benchmark

    config = replace(
        load_simulator_config(SIMULATOR_CONFIG),
        n_observations=60,
        regime_shift_timestep=30,
    )
    observed_calls: list[tuple[str, int, int, str | None]] = []

    def fake_discover(
        self: Any,
        data: Any,
        regime_label: str | None = None,
        *,
        start_row: int | None = None,
        end_row: int | None = None,
        known_boundary_positions: tuple[int, ...] | None = None,
    ) -> DiscoveryReport:
        assert start_row is not None and end_row is not None
        observed_calls.append(
            (self.config.algorithm, start_row, end_row, regime_label)
        )
        variables = (
            DISCOVERY_COLUMNS
            if self.config.ci_test == "kci"
            else CONTINUOUS_DISCOVERY_COLUMNS
        )
        boundary_evidence = assess_row_window_boundaries(
            len(data),
            start_row=start_row,
            end_row=end_row,
            boundary_positions=known_boundary_positions,
        )
        return DiscoveryReport(
            status="SUCCESS",
            algorithm=self.config.algorithm,
            ci_test=self.config.ci_test,
            alpha=self.config.alpha,
            n_rows_input=len(data),
            n_rows_used=min(self.config.max_samples, end_row - start_row),
            n_rows_window=end_row - start_row,
            window_start_row=start_row,
            window_end_row=end_row,
            boundary_evidence=boundary_evidence,
            variables=variables,
            edges=(),
            sampling_strategy="uniform_random",
            subsampled=False,
            regime_label=regime_label,
            enforce_setpoint_tiers=False,
            assumptions=(),
            limitations=(),
        )

    monkeypatch.setattr(benchmark.CausalDiscoveryEngine, "discover", fake_discover)

    def run_with_fixed_clock() -> dict[str, Any]:
        tick = iter(index / 10 for index in range(100))
        monkeypatch.setattr(benchmark.time, "perf_counter", lambda: next(tick))
        return run_regime_evaluation(
            config,
            simulation_seeds=(17,),
            sample_cap=40,
            base_discovery_seed=23,
        )

    first = run_with_fixed_clock()
    observed_calls.clear()
    second = run_with_fixed_clock()

    assert first == second
    assert len(first["per_run_results"]) == 6
    assert set(first["evaluation_metadata"]["scenario_windows"][i]["scenario"] for i in range(3)) == {
        "pre_shift",
        "post_shift",
        "full_transition",
    }
    assert {
        (start, end)
        for _, start, end, _ in observed_calls
    } == {(0, 30), (30, 60), (0, 60)}
    assert all(row["variable_set_compatible"] for row in first["per_run_results"])
    comparison = first["evaluation_metadata"]["comparison"]
    assert comparison["variable_sets_match"] is False
    assert comparison["metrics_directly_comparable"] is False
    assert len(comparison["fci_kci"]["variables"]) == 8
    assert len(comparison["pc_fisherz"]["variables"]) == 7
    full_rows = [
        row for row in first["per_run_results"] if row["scenario"] == "full_transition"
    ]
    assert all(
        row["boundary_evidence"]["crosses_known_boundary"] is True
        for row in full_rows
    )
    assert first["evaluation_metadata"][
        "ground_truth_structural_graph_invariant_across_regimes"
    ]
    assert first["evaluation_metadata"]["simulator_config"] == config.to_dict()
    parameters = first["evaluation_metadata"]["regime_parameters"]
    assert (
        parameters["initial"]["coolant_to_temperature_coeff"]
        != parameters["degraded"]["coolant_to_temperature_coeff"]
    )
    json.dumps(first, allow_nan=False, sort_keys=True)


def test_runtime_causal_modules_do_not_import_evaluation_or_oracle() -> None:
    runtime_roots = (
        PROJECT_ROOT / "src" / "causaltwin" / "discovery",
        PROJECT_ROOT / "src" / "causaltwin" / "scm",
        PROJECT_ROOT / "src" / "causaltwin" / "monitoring",
        PROJECT_ROOT / "src" / "causaltwin" / "mcp",
    )
    forbidden = ("causaltwin.evaluation", "causaltwin.engine.ground_truth")

    for root in runtime_roots:
        for source_path in root.glob("*.py"):
            tree = ast.parse(source_path.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    imported = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.module:
                    imported = [node.module]
                else:
                    continue
                assert not any(
                    module == blocked or module.startswith(blocked + ".")
                    for module in imported
                    for blocked in forbidden
                ), f"{source_path} imports evaluation-only module {imported}"

    subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys; import causaltwin.mcp.server; "
                "assert 'causaltwin.engine.ground_truth' not in sys.modules; "
                "assert 'causaltwin.evaluation' not in sys.modules"
            ),
        ],
        cwd=PROJECT_ROOT,
        check=True,
    )


def test_evaluation_rejects_incompatible_ground_truth_variables() -> None:
    config = load_simulator_config(SIMULATOR_CONFIG)
    from causaltwin.engine.ground_truth import GroundTruthSpec
    from causaltwin.evaluation import derive_latent_projected_edges

    spec = GroundTruthSpec.from_config(config)
    with pytest.raises(ValueError, match="Unknown ground-truth variables"):
        derive_latent_projected_edges(spec, ("not_a_simulator_variable",))
