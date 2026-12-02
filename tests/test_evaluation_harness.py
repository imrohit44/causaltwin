"""Fast deterministic unit tests for the offline causal evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from causaltwin.discovery import CONTINUOUS_DISCOVERY_COLUMNS, DISCOVERY_COLUMNS
from causaltwin.discovery.models import DiscoveredEdge, DiscoveryReport
from causaltwin.engine import FactorySimulator, load_simulator_config
from causaltwin.evaluation import (
    compute_pairwise_jaccard_stability,
    derive_latent_projected_edges,
    run_benchmark,
    score_discovery_report,
    verify_scm_ambiguity_preservation,
)
from causaltwin.scm import SCMBuilder

PROJECT_ROOT = Path(__file__).resolve().parents[1]
CONFIG_PATH = PROJECT_ROOT / "configs" / "simulator.yaml"


def _make_report(
    variables: tuple[str, ...],
    edges: tuple[DiscoveredEdge, ...],
    algorithm: str = "fci",
    ci_test: str = "kci",
    n_rows_input: int = 400,
    n_rows_used: int | None = None,
) -> DiscoveryReport:
    return DiscoveryReport(
        status="SUCCESS",
        algorithm=algorithm,
        ci_test=ci_test,
        alpha=0.05,
        n_rows_input=n_rows_input,
        n_rows_used=n_rows_input if n_rows_used is None else n_rows_used,
        variables=variables,
        edges=edges,
        sampling_strategy="uniform_random",
        subsampled=False,
        regime_label="pre_shift",
        enforce_setpoint_tiers=False,
        assumptions=("test",),
        limitations=("test",),
    )


def test_latent_projection_and_continuous_subgraph() -> None:
    """Verify exact 9-edge latent projection, zero bidirected edges, and 6-edge PC subgraph."""
    config = load_simulator_config(CONFIG_PATH)
    sim = FactorySimulator(config)
    sim.run(n_samples=20)
    spec = sim.get_ground_truth().spec

    full_graph = derive_latent_projected_edges(spec, DISCOVERY_COLUMNS)
    expected_9 = (
        ("coolant_flow", "temperature"),
        ("coolant_setpoint", "coolant_flow"),
        ("machine_load", "failure"),
        ("machine_load", "pressure"),
        ("machine_load", "temperature"),
        ("machine_load", "vibration"),
        ("machine_load_setpoint", "machine_load"),
        ("pressure", "failure"),
        ("vibration", "failure"),
    )
    assert full_graph.directed_edges == expected_9
    assert full_graph.bidirected_edges == ()
    assert "internal_stress" not in full_graph.variables

    cont_graph = derive_latent_projected_edges(spec, CONTINUOUS_DISCOVERY_COLUMNS)
    assert len(cont_graph.directed_edges) == 6
    assert all("failure" not in edge for edge in cont_graph.directed_edges)


def test_skeleton_endpoint_compatibility_and_transitive_ancestry() -> None:
    """Verify skeleton F1, PAG endpoint compatibility, and transitive reachability scoring."""
    config = load_simulator_config(CONFIG_PATH)
    sim = FactorySimulator(config)
    sim.run(n_samples=20)
    true_graph = derive_latent_projected_edges(sim.get_ground_truth().spec, DISCOVERY_COLUMNS)

    # Hand-crafted PAG exercising: -->, o->, o-o, reverse o->, <->, ---, transitive -->, false -->, extra edge
    edges = (
        DiscoveredEdge("machine_load_setpoint", "machine_load", "TAIL", "ARROW", "machine_load_setpoint --> machine_load"),
        DiscoveredEdge("coolant_setpoint", "coolant_flow", "CIRCLE", "ARROW", "coolant_setpoint o-> coolant_flow"),
        DiscoveredEdge("machine_load", "temperature", "CIRCLE", "CIRCLE", "machine_load o-o temperature"),
        DiscoveredEdge("temperature", "coolant_flow", "CIRCLE", "ARROW", "temperature o-> coolant_flow"),  # reverse o-> (ARROW at coolant_flow)
        DiscoveredEdge("machine_load", "vibration", "ARROW", "ARROW", "machine_load <-> vibration"),
        DiscoveredEdge("machine_load", "pressure", "TAIL", "TAIL", "machine_load --- pressure"),
        # Valid transitive ancestral claim: machine_load_setpoint --> temperature (not a direct edge!)
        DiscoveredEdge("machine_load_setpoint", "temperature", "TAIL", "ARROW", "machine_load_setpoint --> temperature"),
        # False definite ancestral claim: temperature --> failure
        DiscoveredEdge("temperature", "failure", "TAIL", "ARROW", "temperature --> failure"),
    )
    report = _make_report(DISCOVERY_COLUMNS, edges)
    scores = score_discovery_report(report, true_graph)

    # 6 true adjacencies matched, 2 extra adjacencies (transitive + false), 3 missing (* -> failure)
    assert scores["skeleton_tp"] == 6
    assert scores["skeleton_fp"] == 2
    assert scores["skeleton_fn"] == 3
    assert scores["skeleton_precision"] == pytest.approx(6 / 8)
    assert scores["skeleton_recall"] == pytest.approx(6 / 9)
    assert scores["fully_oriented_true_edges"] == 1
    assert scores["compatible_ambiguous_true_edges"] == 2  # o-> and o-o
    assert scores["endpoint_incompatible_true_adjacencies"] == 3  # reverse o->, <->, ---
    assert scores["missing_true_adjacencies"] == 3
    assert scores["extra_discovered_adjacencies"] == 2

    # Definite ancestral claims: machine_load_setpoint-->machine_load (valid),
    # machine_load_setpoint-->temperature (valid transitive!), temperature-->failure (FALSE)
    assert scores["definite_ancestral_claims"] == 3
    assert scores["false_definite_ancestral_claims"] == 1
    assert scores["false_definite_claim_edges"] == ["temperature --> failure"]
    json.dumps(scores, allow_nan=False)


def test_scm_ambiguity_preservation_and_unexercised_categories() -> None:
    """Verify SCM ambiguity preservation check and NOT_EXERCISED reporting."""
    rng = np.random.default_rng(1)
    df = pd.DataFrame(
        {col: rng.normal(0.0, 1.0, size=30) for col in DISCOVERY_COLUMNS[:-1]}
        | {"failure": rng.integers(0, 2, size=30)}
    )
    edges = (
        DiscoveredEdge("machine_load", "temperature", "CIRCLE", "CIRCLE", "machine_load o-o temperature"),
        DiscoveredEdge("coolant_setpoint", "coolant_flow", "CIRCLE", "ARROW", "coolant_setpoint o-> coolant_flow"),
    )
    report = _make_report(DISCOVERY_COLUMNS, edges, n_rows_input=len(df))
    scm = SCMBuilder().fit(df, report)
    res = verify_scm_ambiguity_preservation(report, scm)

    assert res["passed"] is True
    assert res["category_status"]["o-o"] == "PASSED"
    assert res["category_status"]["o->"] == "PASSED"
    assert res["category_status"]["<->"] == "NOT_EXERCISED"
    assert res["category_status"]["---"] == "NOT_EXERCISED"
    json.dumps(res, allow_nan=False)


def test_duplicate_edges_and_empty_graph_scoring() -> None:
    """Duplicate unordered adjacencies raise ValueError; empty graphs yield JSON-safe nulls."""
    config = load_simulator_config(CONFIG_PATH)
    sim = FactorySimulator(config)
    sim.run(n_samples=20)
    true_graph = derive_latent_projected_edges(sim.get_ground_truth().spec, DISCOVERY_COLUMNS)

    # Same-direction duplicate
    dup_same = _make_report(
        DISCOVERY_COLUMNS,
        (
            DiscoveredEdge("machine_load", "temperature", "TAIL", "ARROW", "machine_load --> temperature"),
            DiscoveredEdge("machine_load", "temperature", "CIRCLE", "CIRCLE", "machine_load o-o temperature"),
        ),
    )
    with pytest.raises(ValueError, match="Duplicate discovered adjacency"):
        score_discovery_report(dup_same, true_graph)

    # Reversed-direction duplicate
    dup_rev = _make_report(
        DISCOVERY_COLUMNS,
        (
            DiscoveredEdge("machine_load", "temperature", "TAIL", "ARROW", "machine_load --> temperature"),
            DiscoveredEdge("temperature", "machine_load", "CIRCLE", "ARROW", "temperature o-> machine_load"),
        ),
    )
    with pytest.raises(ValueError, match="Duplicate discovered adjacency"):
        score_discovery_report(dup_rev, true_graph)

    # Empty graph
    empty_report = _make_report(DISCOVERY_COLUMNS, ())
    empty_scores = score_discovery_report(empty_report, true_graph)
    assert empty_scores["skeleton_tp"] == 0
    assert empty_scores["skeleton_fn"] == 9
    assert empty_scores["skeleton_precision"] is None
    assert empty_scores["skeleton_f1"] is None
    assert empty_scores["false_definite_ancestral_rate"] is None
    assert empty_scores["endpoint_compatibility_on_matched"] is None
    json.dumps(empty_scores, allow_nan=False)


def test_scm_preservation_exercises_bidirected_and_undirected() -> None:
    """Verify <-> and --- preservation when exercised, and NOT_EXERCISED when absent."""
    rng = np.random.default_rng(2)
    df = pd.DataFrame(
        {col: rng.normal(0.0, 1.0, size=30) for col in DISCOVERY_COLUMNS[:-1]}
        | {"failure": rng.integers(0, 2, size=30)}
    )
    edges = (
        DiscoveredEdge("machine_load", "temperature", "ARROW", "ARROW", "machine_load <-> temperature"),
        DiscoveredEdge("coolant_setpoint", "coolant_flow", "TAIL", "TAIL", "coolant_setpoint --- coolant_flow"),
    )
    report = _make_report(DISCOVERY_COLUMNS, edges, n_rows_input=len(df))
    scm = SCMBuilder().fit(df, report)
    res = verify_scm_ambiguity_preservation(report, scm)

    assert res["passed"] is True
    assert res["category_status"]["<->"] == "PASSED"
    assert res["category_status"]["---"] == "PASSED"
    assert res["category_status"]["o-o"] == "NOT_EXERCISED"
    assert res["category_status"]["o->"] == "NOT_EXERCISED"
    json.dumps(res, allow_nan=False)


def test_pairwise_jaccard_and_pc_only_benchmark_reproducibility() -> None:
    """Verify PC-only run_benchmark across 2 seeds & 2 regimes, grouping, and strict JSON."""
    s1 = {frozenset(("a", "b")), frozenset(("b", "c"))}
    s2 = {frozenset(("a", "b")), frozenset(("c", "d"))}
    assert compute_pairwise_jaccard_stability([s1, s2]) == pytest.approx(1.0 / 3.0)
    assert compute_pairwise_jaccard_stability([s1]) is None

    config = load_simulator_config(CONFIG_PATH)
    bench = run_benchmark(
        config,
        repeats=2,
        sample_sizes=(200, 300),
        include_constrained=False,
        include_pc=True,
        include_fci=False,
    )
    json.dumps(bench, allow_nan=False)

    # 2 regimes * 2 sample sizes * 1 algorithm (PC/Fisher-Z) = 4 distinct groups, 2 runs each
    agg = bench["aggregated_results"]
    assert len(agg) == 4
    assert len(bench["per_run_results"]) == 8

    for group in agg:
        assert group["n_runs"] == 2
        assert group["algorithm"] == "pc"
        assert group["ci_test"] == "fisherz"
        assert group["mean_pairwise_skeleton_jaccard"] is not None
        assert "mean_incompatible_rate" in group
        assert "mean_false_definite_ancestral_rate" in group
        assert group["all_scm_checks_passed"] is True

    regimes_seen = {g["regime_label"] for g in agg}
    sizes_seen = {g["max_samples"] for g in agg}
    assert regimes_seen == {"pre_shift", "post_shift"}
    assert sizes_seen == {200, 300}
