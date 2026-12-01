"""Offline causal evaluation harness for CausalTwin."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import pandas as pd

from causaltwin.discovery import (
    CONTINUOUS_DISCOVERY_COLUMNS,
    DISCOVERY_COLUMNS,
    CausalDiscoveryEngine,
    DiscoveryConfig,
    DiscoveryReport,
)
from causaltwin.engine.ground_truth import GroundTruthSpec
from causaltwin.engine.simulator import FactorySimulator, SimulatorConfig
from causaltwin.scm import PartialSCM, SCMBuilder


@dataclass(frozen=True)
class LatentProjectedGraph:
    """Observable-only latent projection derived from GroundTruthSpec."""

    variables: tuple[str, ...]
    directed_edges: tuple[tuple[str, str], ...]
    bidirected_edges: tuple[tuple[str, str], ...]
    reachable_from: dict[str, tuple[str, ...]]

    def to_dict(self) -> dict[str, Any]:
        """Serialize the latent-projected graph to a JSON-safe dictionary."""
        return {
            "variables": list(self.variables),
            "directed_edges": [list(edge) for edge in self.directed_edges],
            "bidirected_edges": [list(edge) for edge in self.bidirected_edges],
            "reachable_from": {k: list(v) for k, v in self.reachable_from.items()},
        }


def derive_latent_projected_edges(
    ground_truth_spec: GroundTruthSpec,
    variables: tuple[str, ...] | None = None,
) -> LatentProjectedGraph:
    """Derive the latent-projected causal graph over observable variables.

    Marginalizes out hidden variables (such as ``internal_stress``) from
    ``ground_truth_spec.causal_graph``. Because ``internal_stress`` is a latent
    mediator/collider with a single child (``failure``), it induces directed
    edges into ``failure`` and zero bidirected edges.
    """
    hidden = set(ground_truth_spec.hidden_variables.keys())
    all_nodes = tuple(ground_truth_spec.causal_graph.keys())
    obs_vars = (
        tuple(v for v in all_nodes if v not in hidden)
        if variables is None
        else tuple(variables)
    )
    obs_set = set(obs_vars)

    children_map: dict[str, list[str]] = {n: [] for n in all_nodes}
    for child, parents in ground_truth_spec.causal_graph.items():
        for parent in parents:
            children_map[parent].append(child)

    directed: set[tuple[str, str]] = set()
    # Track observed descendants reachable strictly through hidden nodes
    hidden_descendants: dict[str, set[str]] = {}
    for h_node in hidden:
        reached: set[str] = set()
        stack = list(children_map.get(h_node, ()))
        visited_hidden: set[str] = {h_node}
        while stack:
            cur = stack.pop()
            if cur in obs_set:
                reached.add(cur)
            elif cur in hidden and cur not in visited_hidden:
                visited_hidden.add(cur)
                stack.extend(children_map.get(cur, ()))
        hidden_descendants[h_node] = reached

    for u in obs_vars:
        stack = list(children_map.get(u, ()))
        visited_hidden_u: set[str] = set()
        while stack:
            cur = stack.pop()
            if cur in obs_set:
                if cur != u:
                    directed.add((u, cur))
            elif cur in hidden and cur not in visited_hidden_u:
                visited_hidden_u.add(cur)
                stack.extend(children_map.get(cur, ()))

    # Bidirected edges arise only when a hidden node reaches >=2 distinct observed nodes
    bidirected: set[tuple[str, str]] = set()
    for reached in hidden_descendants.values():
        sorted_reached = sorted(reached)
        for i in range(len(sorted_reached)):
            for j in range(i + 1, len(sorted_reached)):
                bidirected.add((sorted_reached[i], sorted_reached[j]))

    # Transitive reachability over the latent-projected directed edges
    adj: dict[str, list[str]] = {v: [] for v in obs_vars}
    for u, v in directed:
        adj[u].append(v)

    reachable: dict[str, tuple[str, ...]] = {}
    for u in obs_vars:
        seen: set[str] = set()
        stack = list(adj[u])
        while stack:
            cur = stack.pop()
            if cur not in seen:
                seen.add(cur)
                stack.extend(adj[cur])
        reachable[u] = tuple(sorted(seen))

    return LatentProjectedGraph(
        variables=obs_vars,
        directed_edges=tuple(sorted(directed)),
        bidirected_edges=tuple(sorted(bidirected)),
        reachable_from=reachable,
    )


def score_discovery_report(
    report: DiscoveryReport,
    true_graph: LatentProjectedGraph,
) -> dict[str, Any]:
    """Score a DiscoveryReport against a LatentProjectedGraph without penalizing valid ambiguity."""
    true_skeleton = {frozenset((u, v)) for u, v in true_graph.directed_edges}
    pred_map: dict[frozenset[str], Any] = {}
    for edge in report.edges:
        pair_key = frozenset((edge.source, edge.target))
        if pair_key in pred_map:
            pair_sorted = tuple(sorted(pair_key))
            raise ValueError(
                f"Duplicate discovered adjacency for node pair {pair_sorted}."
            )
        pred_map[pair_key] = edge
    pred_skeleton = set(pred_map.keys())

    tp = len(true_skeleton & pred_skeleton)
    fp = len(pred_skeleton - true_skeleton)
    fn = len(true_skeleton - pred_skeleton)

    precision: float | None = float(tp / (tp + fp)) if (tp + fp) > 0 else None
    recall: float | None = float(tp / (tp + fn)) if (tp + fn) > 0 else None
    if precision is not None and recall is not None and (precision + recall) > 0.0:
        f1: float | None = float(2.0 * precision * recall / (precision + recall))
    elif tp == 0 and (tp + fp) > 0 and (tp + fn) > 0:
        f1 = 0.0
    else:
        f1 = None

    fully_oriented = 0
    compatible_ambiguous = 0
    endpoint_incompatible = 0

    for a, b in true_graph.directed_edges:
        key = frozenset((a, b))
        if key not in pred_map:
            continue
        edge = pred_map[key]
        if edge.source == a and edge.target == b:
            ep_a, ep_b = edge.source_endpoint, edge.target_endpoint
        else:
            ep_a, ep_b = edge.target_endpoint, edge.source_endpoint

        if ep_a == "TAIL" and ep_b == "ARROW":
            fully_oriented += 1
        elif ep_a == "CIRCLE" and ep_b in ("ARROW", "CIRCLE"):
            compatible_ambiguous += 1
        else:
            endpoint_incompatible += 1

    n_true = len(true_graph.directed_edges)
    definite_claims = 0
    false_definite_claims = 0
    false_definite_edges: list[str] = []

    for edge in report.edges:
        if edge.source_endpoint == "TAIL" and edge.target_endpoint == "ARROW":
            definite_claims += 1
            if edge.target not in true_graph.reachable_from.get(edge.source, ()):
                false_definite_claims += 1
                false_definite_edges.append(edge.notation)
        elif edge.source_endpoint == "ARROW" and edge.target_endpoint == "TAIL":
            definite_claims += 1
            if edge.source not in true_graph.reachable_from.get(edge.target, ()):
                false_definite_claims += 1
                false_definite_edges.append(edge.notation)

    return {
        "n_true_edges": n_true,
        "n_discovered_edges": len(report.edges),
        "skeleton_tp": tp,
        "skeleton_fp": fp,
        "skeleton_fn": fn,
        "skeleton_precision": precision,
        "skeleton_recall": recall,
        "skeleton_f1": f1,
        "fully_oriented_true_edges": fully_oriented,
        "compatible_ambiguous_true_edges": compatible_ambiguous,
        "endpoint_incompatible_true_adjacencies": endpoint_incompatible,
        "missing_true_adjacencies": fn,
        "extra_discovered_adjacencies": fp,
        "fully_oriented_rate": float(fully_oriented / n_true) if n_true > 0 else None,
        "ambiguity_rate": float(compatible_ambiguous / n_true) if n_true > 0 else None,
        "incompatible_rate": float(endpoint_incompatible / n_true) if n_true > 0 else None,
        "endpoint_compatibility_on_matched": (
            float((fully_oriented + compatible_ambiguous) / tp) if tp > 0 else None
        ),
        "definite_ancestral_claims": definite_claims,
        "false_definite_ancestral_claims": false_definite_claims,
        "false_definite_ancestral_rate": (
            float(false_definite_claims / definite_claims) if definite_claims > 0 else None
        ),
        "false_definite_claim_edges": false_definite_edges,
    }


def verify_scm_ambiguity_preservation(
    discovery_report: DiscoveryReport,
    scm: PartialSCM,
) -> dict[str, Any]:
    """Verify that PartialSCM preserves PAG ambiguity without inventing mechanisms."""
    failures: list[str] = []

    for var, vm in scm.variable_models.items():
        if vm.mechanism_parents != ():
            failures.append(f"{var}: mechanism_parents is non-empty ({vm.mechanism_parents}).")
        if vm.observational_summary is not None and vm.observational_summary.causal_claim is not False:
            failures.append(f"{var}: observational_summary.causal_claim is not False.")

    category_edges: dict[str, list[Any]] = {
        "o-o": [],
        "o->": [],
        "<->": [],
        "---": [],
    }
    for edge in discovery_report.edges:
        sep, tep = edge.source_endpoint, edge.target_endpoint
        if sep == "CIRCLE" and tep == "CIRCLE":
            category_edges["o-o"].append(edge)
        elif (sep == "CIRCLE" and tep == "ARROW") or (sep == "ARROW" and tep == "CIRCLE"):
            category_edges["o->"].append(edge)
        elif sep == "ARROW" and tep == "ARROW":
            category_edges["<->"].append(edge)
        elif sep == "TAIL" and tep == "TAIL":
            category_edges["---"].append(edge)

    category_status: dict[str, str] = {}

    # o-o
    if not category_edges["o-o"]:
        category_status["o-o"] = "NOT_EXERCISED"
    else:
        ok = True
        for edge in category_edges["o-o"]:
            vm_s = scm.variable_models[edge.source]
            vm_t = scm.variable_models[edge.target]
            if (
                edge.target not in vm_s.ancestral_spec.ambiguous_neighbors
                or edge.source not in vm_t.ancestral_spec.ambiguous_neighbors
                or vm_s.mechanism_status not in ("AMBIGUOUS", "CONFOUNDED")
                or vm_t.mechanism_status not in ("AMBIGUOUS", "CONFOUNDED")
            ):
                ok = False
                failures.append(f"o-o not preserved for {edge.notation}.")
        category_status["o-o"] = "PASSED" if ok else "FAILED"

    # o->
    if not category_edges["o->"]:
        category_status["o->"] = "NOT_EXERCISED"
    else:
        ok = True
        for edge in category_edges["o->"]:
            src, tgt = (
                (edge.source, edge.target)
                if edge.source_endpoint == "CIRCLE"
                else (edge.target, edge.source)
            )
            vm_t = scm.variable_models[tgt]
            if (
                src not in vm_t.ancestral_spec.possible_ancestors_or_confounded
                or vm_t.mechanism_status not in ("AMBIGUOUS", "CONFOUNDED")
            ):
                ok = False
                failures.append(f"o-> not preserved for {edge.notation}.")
        category_status["o->"] = "PASSED" if ok else "FAILED"

    # <->
    if not category_edges["<->"]:
        category_status["<->"] = "NOT_EXERCISED"
    else:
        ok = True
        for edge in category_edges["<->"]:
            vm_s = scm.variable_models[edge.source]
            vm_t = scm.variable_models[edge.target]
            if (
                edge.target not in vm_s.ancestral_spec.confirmed_confounded_with
                or edge.source not in vm_t.ancestral_spec.confirmed_confounded_with
                or vm_s.mechanism_status != "CONFOUNDED"
                or vm_t.mechanism_status != "CONFOUNDED"
            ):
                ok = False
                failures.append(f"<-> not preserved for {edge.notation}.")
        category_status["<->"] = "PASSED" if ok else "FAILED"

    # ---
    if not category_edges["---"]:
        category_status["---"] = "NOT_EXERCISED"
    else:
        ok = True
        for edge in category_edges["---"]:
            vm_s = scm.variable_models[edge.source]
            vm_t = scm.variable_models[edge.target]
            if (
                edge.target not in vm_s.ancestral_spec.undirected_neighbors
                or edge.source not in vm_t.ancestral_spec.undirected_neighbors
                or vm_s.mechanism_status not in ("AMBIGUOUS", "CONFOUNDED")
                or vm_t.mechanism_status not in ("AMBIGUOUS", "CONFOUNDED")
            ):
                ok = False
                failures.append(f"--- not preserved for {edge.notation}.")
        category_status["---"] = "PASSED" if ok else "FAILED"

    return {
        "passed": len(failures) == 0,
        "category_status": category_status,
        "failures": failures,
    }


def compute_pairwise_jaccard_stability(
    edge_sets: list[set[frozenset[str]]],
) -> float | None:
    """Compute mean pairwise Jaccard similarity across skeleton sets in a group."""
    if len(edge_sets) < 2:
        return None
    scores: list[float] = []
    for i in range(len(edge_sets)):
        for j in range(i + 1, len(edge_sets)):
            union = edge_sets[i] | edge_sets[j]
            if not union:
                scores.append(1.0)
            else:
                scores.append(len(edge_sets[i] & edge_sets[j]) / len(union))
    return float(np.mean(scores))


def _mean_or_none(values: list[float | None]) -> float | None:
    valid = [v for v in values if v is not None and np.isfinite(v)]
    if not valid:
        return None
    return float(np.mean(valid))


def run_benchmark(
    sim_config: SimulatorConfig,
    *,
    repeats: int = 3,
    sample_sizes: tuple[int, ...] = (400,),
    include_constrained: bool = False,
    include_pc: bool = True,
    include_fci: bool = True,
    base_discovery_seed: int = 100,
) -> dict[str, Any]:
    """Run the offline causal discovery and SCM benchmark across seeds and regimes."""
    if repeats <= 0:
        raise ValueError("repeats must be positive.")

    shift_t = sim_config.regime_shift_timestep
    if sim_config.n_observations <= shift_t:
        raise ValueError(
            "Simulator n_observations must exceed regime_shift_timestep for post-shift evaluation."
        )

    # Derive ground-truth latent projections offline directly from configuration
    gt_spec = GroundTruthSpec.from_config(sim_config)
    true_graph_full = derive_latent_projected_edges(gt_spec, DISCOVERY_COLUMNS)
    true_graph_cont = derive_latent_projected_edges(gt_spec, CONTINUOUS_DISCOVERY_COLUMNS)

    configs_to_run: list[tuple[str, str, bool, LatentProjectedGraph]] = []
    if include_fci:
        configs_to_run.append(("fci", "kci", False, true_graph_full))
        if include_constrained:
            configs_to_run.append(("fci", "kci", True, true_graph_full))
    if include_pc:
        configs_to_run.append(("pc", "fisherz", False, true_graph_cont))
    if not configs_to_run:
        raise ValueError("At least one discovery configuration must be enabled.")

    per_run_results: list[dict[str, Any]] = []
    group_skeletons: dict[tuple[Any, ...], list[set[frozenset[str]]]] = {}
    scm_builder = SCMBuilder()

    for rep_idx in range(repeats):
        sim_seed = sim_config.random_seed + rep_idx
        disc_seed = base_discovery_seed + rep_idx
        sim = FactorySimulator(sim_config, seed=sim_seed)
        obs = sim.run()

        windows = (
            ("pre_shift", (0, shift_t), obs.iloc[:shift_t]),
            ("post_shift", (shift_t, len(obs)), obs.iloc[shift_t:]),
        )

        for regime_label, bounds, window_df in windows:
            n_fail_pos = int(np.sum(window_df["failure"].to_numpy() == 1))
            n_fail_neg = int(np.sum(window_df["failure"].to_numpy() == 0))

            for max_samples in sample_sizes:
                for alg, ci_test, enforce_tiers, target_graph in configs_to_run:
                    d_cfg = DiscoveryConfig(
                        algorithm=alg,  # type: ignore[arg-type]
                        ci_test=ci_test,  # type: ignore[arg-type]
                        max_samples=max_samples,
                        seed=disc_seed,
                        enforce_setpoint_tiers=enforce_tiers,
                    )
                    engine = CausalDiscoveryEngine(d_cfg)
                    t0 = time.perf_counter()
                    report = engine.discover(window_df, regime_label=regime_label)
                    elapsed = time.perf_counter() - t0

                    scm = scm_builder.fit(window_df, report)
                    scm_check = verify_scm_ambiguity_preservation(report, scm)
                    scores = score_discovery_report(report, target_graph)

                    group_key = (
                        regime_label,
                        alg,
                        ci_test,
                        max_samples,
                        enforce_tiers,
                    )
                    group_skeletons.setdefault(group_key, []).append(
                        {frozenset((e.source, e.target)) for e in report.edges}
                    )

                    per_run_results.append(
                        {
                            "repeat": rep_idx,
                            "sim_seed": sim_seed,
                            "discovery_seed": disc_seed,
                            "regime_label": regime_label,
                            "window_bounds": list(bounds),
                            "algorithm": alg,
                            "ci_test": ci_test,
                            "max_samples": max_samples,
                            "enforce_setpoint_tiers": enforce_tiers,
                            "n_rows_input": report.n_rows_input,
                            "n_rows_used": report.n_rows_used,
                            "failure_positive_count": n_fail_pos,
                            "failure_negative_count": n_fail_neg,
                            "runtime_seconds": float(elapsed),
                            "discovery_status": report.status,
                            "discovered_edges": [e.notation for e in report.edges],
                            "metrics": scores,
                            "scm_ambiguity_check": scm_check,
                        }
                    )

    # Aggregate strictly within identical (regime_label, algorithm, ci_test, max_samples, enforce_setpoint_tiers) groups
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in per_run_results:
        key = (
            row["regime_label"],
            row["algorithm"],
            row["ci_test"],
            row["max_samples"],
            row["enforce_setpoint_tiers"],
        )
        grouped.setdefault(key, []).append(row)

    aggregated: list[dict[str, Any]] = []
    for key, rows in grouped.items():
        regime_label, alg, ci_test, max_samples, enforce_tiers = key
        # Recompute skeleton sets from discovery? Store in per-run? We can re-run? Better: compute stability from edge sets!
        # Let's include skeleton edges in a lightweight way or compute directly below.
        aggregated.append(
            {
                "regime_label": regime_label,
                "algorithm": alg,
                "ci_test": ci_test,
                "max_samples": max_samples,
                "enforce_setpoint_tiers": enforce_tiers,
                "n_runs": len(rows),
                "mean_runtime_seconds": _mean_or_none([r["runtime_seconds"] for r in rows]),
                "mean_skeleton_precision": _mean_or_none(
                    [r["metrics"]["skeleton_precision"] for r in rows]
                ),
                "mean_skeleton_recall": _mean_or_none(
                    [r["metrics"]["skeleton_recall"] for r in rows]
                ),
                "mean_skeleton_f1": _mean_or_none(
                    [r["metrics"]["skeleton_f1"] for r in rows]
                ),
                "mean_fully_oriented_rate": _mean_or_none(
                    [r["metrics"]["fully_oriented_rate"] for r in rows]
                ),
                "mean_ambiguity_rate": _mean_or_none(
                    [r["metrics"]["ambiguity_rate"] for r in rows]
                ),
                "mean_incompatible_rate": _mean_or_none(
                    [r["metrics"]["incompatible_rate"] for r in rows]
                ),
                "mean_false_definite_ancestral_claims": _mean_or_none(
                    [float(r["metrics"]["false_definite_ancestral_claims"]) for r in rows]
                ),
                "mean_false_definite_ancestral_rate": _mean_or_none(
                    [r["metrics"]["false_definite_ancestral_rate"] for r in rows]
                ),
                "mean_pairwise_skeleton_jaccard": compute_pairwise_jaccard_stability(
                    group_skeletons.get(key, [])
                ),
                "all_scm_checks_passed": all(
                    r["scm_ambiguity_check"]["passed"] for r in rows
                ),
            }
        )

    return {
        "benchmark_metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(),
            "repeats": repeats,
            "sample_sizes": list(sample_sizes),
            "include_constrained": include_constrained,
            "include_pc": include_pc,
            "include_fci": include_fci,
            "regime_shift_timestep": shift_t,
            "regime_coefficients": gt_spec.regime_parameters["regimes"],
            "sampling_limitation": (
                "Uniform random subsampling within single-regime windows reduces sequential "
                "clustering across coolant_setpoint plateaus, but does not establish IID observations."
            ),
        },
        "ground_truth_latent_projections": {
            "fci_8_variables": true_graph_full.to_dict(),
            "pc_7_continuous_variables": true_graph_cont.to_dict(),
        },
        "aggregated_results": aggregated,
        "per_run_results": per_run_results,
    }
