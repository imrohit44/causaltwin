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
    if len(set(obs_vars)) != len(obs_vars):
        raise ValueError("Ground-truth variable names must be unique.")
    unknown = sorted(set(obs_vars) - set(all_nodes))
    if unknown:
        raise ValueError(f"Unknown ground-truth variables: {unknown}.")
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
    """Score adjacency, endpoint, and directed-edge recovery separately."""
    report_variables = tuple(report.variables)
    if len(set(report_variables)) != len(report_variables):
        raise ValueError("Discovery report variable names must be unique.")
    if len(set(true_graph.variables)) != len(true_graph.variables):
        raise ValueError("Ground-truth variable names must be unique.")
    if set(report_variables) != set(true_graph.variables):
        raise ValueError(
            "Discovery report and ground-truth variable sets differ: "
            f"report_only={sorted(set(report_variables) - set(true_graph.variables))}, "
            f"ground_truth_only={sorted(set(true_graph.variables) - set(report_variables))}."
        )

    true_directed_edges = set(true_graph.directed_edges)
    true_bidirected_edges = {
        frozenset(edge) for edge in true_graph.bidirected_edges
    }
    true_skeleton = {
        frozenset((u, v)) for u, v in true_directed_edges
    } | true_bidirected_edges
    pred_map: dict[frozenset[str], Any] = {}
    for edge in report.edges:
        if edge.source == edge.target:
            raise ValueError(f"Self-loop discovered for variable {edge.source!r}.")
        if edge.source not in report_variables or edge.target not in report_variables:
            raise ValueError(
                f"Discovered edge {edge.notation!r} contains a variable not declared "
                "in the report."
            )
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
    incorrectly_oriented = 0

    for a, b in true_directed_edges:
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
        elif (
            "CIRCLE" in (ep_a, ep_b)
            and ep_a in ("TAIL", "CIRCLE")
            and ep_b in ("ARROW", "CIRCLE")
        ):
            compatible_ambiguous += 1
        else:
            endpoint_incompatible += 1
            if ep_a == "ARROW" and ep_b == "TAIL":
                incorrectly_oriented += 1

    predicted_directed_edges: set[tuple[str, str]] = set()
    for edge in report.edges:
        if edge.source_endpoint == "TAIL" and edge.target_endpoint == "ARROW":
            predicted_directed_edges.add((edge.source, edge.target))
        elif edge.source_endpoint == "ARROW" and edge.target_endpoint == "TAIL":
            predicted_directed_edges.add((edge.target, edge.source))

    directed_tp = len(true_directed_edges & predicted_directed_edges)
    directed_fp = len(predicted_directed_edges - true_directed_edges)
    directed_fn = len(true_directed_edges - predicted_directed_edges)
    directed_precision = (
        float(directed_tp / len(predicted_directed_edges))
        if predicted_directed_edges
        else None
    )
    directed_recall = (
        float(directed_tp / len(true_directed_edges))
        if true_directed_edges
        else None
    )
    if directed_tp == 0 and (predicted_directed_edges or true_directed_edges):
        directed_f1: float | None = 0.0
    elif (
        directed_precision is not None
        and directed_recall is not None
        and directed_precision + directed_recall > 0.0
    ):
        directed_f1 = float(
            2.0
            * directed_precision
            * directed_recall
            / (directed_precision + directed_recall)
        )
    else:
        directed_f1 = None

    n_true = len(true_directed_edges)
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

    temperature_failure_edges: list[str] = []
    if {"temperature", "failure"}.issubset(report_variables):
        for edge in report.edges:
            if (edge.source, edge.target) == ("temperature", "failure") and (
                edge.source_endpoint,
                edge.target_endpoint,
            ) == ("TAIL", "ARROW"):
                orientation = ("temperature", "failure")
            elif (edge.source, edge.target) == ("failure", "temperature") and (
                edge.source_endpoint,
                edge.target_endpoint,
            ) == ("TAIL", "ARROW"):
                orientation = ("failure", "temperature")
            elif (edge.source_endpoint, edge.target_endpoint) == (
                "ARROW",
                "TAIL",
            ):
                orientation = (edge.target, edge.source)
            else:
                continue
            if frozenset(orientation) == frozenset(("temperature", "failure")) and (
                orientation not in true_directed_edges
            ):
                temperature_failure_edges.append(edge.notation)

    resolved_directed = all(
        (edge.source_endpoint, edge.target_endpoint)
        in (("TAIL", "ARROW"), ("ARROW", "TAIL"))
        for edge in report.edges
    )
    if resolved_directed and not true_bidirected_edges:
        true_oriented_edges = set(true_directed_edges)
        structural_hamming_distance: int | None = 0
        for left_index, left in enumerate(report_variables):
            for right in report_variables[left_index + 1 :]:
                true_forward = (left, right) in true_oriented_edges
                true_reverse = (right, left) in true_oriented_edges
                pred_forward = (left, right) in predicted_directed_edges
                pred_reverse = (right, left) in predicted_directed_edges
                structural_hamming_distance += int(
                    (true_forward, true_reverse) != (pred_forward, pred_reverse)
                )
        shd_reason = (
            "One edit per adjacency addition/removal or edge reversal; unresolved "
            "endpoints and bidirected ground truth are not scored."
        )
    else:
        structural_hamming_distance = None
        shd_reason = (
            "Unavailable: SHD is reported only when all discovered edges are "
            "fully directed and the ground-truth projection has no bidirected edges."
        )

    return {
        "n_true_edges": n_true,
        "n_discovered_edges": len(report.edges),
        "skeleton_tp": tp,
        "skeleton_fp": fp,
        "skeleton_fn": fn,
        "adjacency_tp": tp,
        "adjacency_fp": fp,
        "adjacency_fn": fn,
        "skeleton_precision": precision,
        "skeleton_recall": recall,
        "skeleton_f1": f1,
        "adjacency_precision": precision,
        "adjacency_recall": recall,
        "adjacency_f1": f1,
        "directed_edge_tp": directed_tp,
        "directed_edge_fp": directed_fp,
        "directed_edge_fn": directed_fn,
        "directed_edge_precision": directed_precision,
        "directed_edge_recall": directed_recall,
        "directed_edge_f1": directed_f1,
        "fully_oriented_true_edges": fully_oriented,
        "compatible_ambiguous_true_edges": compatible_ambiguous,
        "correctly_unresolved_true_edges": compatible_ambiguous,
        "endpoint_incompatible_true_adjacencies": endpoint_incompatible,
        "incorrectly_oriented_true_edges": incorrectly_oriented,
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
        "false_direct_temperature_failure_claim_count": len(
            temperature_failure_edges
        ),
        "false_direct_temperature_failure_claim_edges": temperature_failure_edges,
        "structural_hamming_distance": structural_hamming_distance,
        "structural_hamming_distance_note": shd_reason,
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


def run_regime_evaluation(
    sim_config: SimulatorConfig,
    *,
    simulation_seeds: tuple[int, ...] = (42, 43, 44),
    sample_cap: int = 400,
    base_discovery_seed: int = 100,
) -> dict[str, Any]:
    """Evaluate FCI/KCI and PC/Fisher-Z on pre-, post-, and full-transition windows."""
    if not simulation_seeds:
        raise ValueError("simulation_seeds must contain at least one seed.")
    if any(isinstance(seed, bool) or not isinstance(seed, int) for seed in simulation_seeds):
        raise ValueError("Each simulation seed must be an integer.")
    if len(set(simulation_seeds)) != len(simulation_seeds):
        raise ValueError("simulation_seeds must not contain duplicates.")
    shift_t = sim_config.regime_shift_timestep
    if not 0 < shift_t < sim_config.n_observations:
        raise ValueError(
            "regime_shift_timestep must be strictly inside the simulator observation range."
        )

    gt_spec = GroundTruthSpec.from_config(sim_config)
    graph_by_track = {
        "fci_kci": derive_latent_projected_edges(gt_spec, DISCOVERY_COLUMNS),
        "pc_fisherz": derive_latent_projected_edges(
            gt_spec, CONTINUOUS_DISCOVERY_COLUMNS
        ),
    }
    scenarios = (
        ("pre_shift", 0, shift_t),
        ("post_shift", shift_t, sim_config.n_observations),
        ("full_transition", 0, sim_config.n_observations),
    )
    tracks = (
        ("fci_kci", "fci", "kci", False, graph_by_track["fci_kci"]),
        ("pc_fisherz", "pc", "fisherz", False, graph_by_track["pc_fisherz"]),
    )
    per_run_results: list[dict[str, Any]] = []

    for seed_index, simulation_seed in enumerate(simulation_seeds):
        discovery_seed = base_discovery_seed + seed_index
        simulator = FactorySimulator(sim_config, seed=simulation_seed)
        observations = simulator.run()
        if len(observations) != sim_config.n_observations:
            raise RuntimeError(
                "Simulator returned an observation count inconsistent with its configuration."
            )

        for scenario, start_row, end_row in scenarios:
            window_rows = end_row - start_row
            for track, algorithm, ci_test, enforce_tiers, truth_graph in tracks:
                discovery_config = DiscoveryConfig(
                    algorithm=algorithm,  # type: ignore[arg-type]
                    ci_test=ci_test,  # type: ignore[arg-type]
                    max_samples=sample_cap,
                    seed=discovery_seed,
                    enforce_setpoint_tiers=enforce_tiers,
                )
                engine = CausalDiscoveryEngine(discovery_config)
                started = time.perf_counter()
                report = engine.discover(
                    observations,
                    regime_label=scenario,
                    start_row=start_row,
                    end_row=end_row,
                    known_boundary_positions=(shift_t,),
                )
                runtime_seconds = float(time.perf_counter() - started)
                metrics = score_discovery_report(report, truth_graph)
                per_run_results.append(
                    {
                        "scenario": scenario,
                        "window_bounds": [start_row, end_row],
                        "n_rows_window": window_rows,
                        "n_rows_used": report.n_rows_used,
                        "simulation_seed": simulation_seed,
                        "discovery_seed": discovery_seed,
                        "track": track,
                        "algorithm": algorithm,
                        "ci_test": ci_test,
                        "alpha": report.alpha,
                        "assumptions": list(report.assumptions),
                        "variables": list(report.variables),
                        "ground_truth_variables": list(truth_graph.variables),
                        "variable_set_compatible": (
                            set(report.variables) == set(truth_graph.variables)
                        ),
                        "max_samples": sample_cap,
                        "enforce_setpoint_tiers": enforce_tiers,
                        "sampling_strategy": report.sampling_strategy,
                        "discovery_status": report.status,
                        "runtime_seconds": runtime_seconds,
                        "discovered_edges": [edge.to_dict() for edge in report.edges],
                        "boundary_evidence": report.boundary_evidence.to_dict(),
                        "metrics": metrics,
                    }
                )

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for result in per_run_results:
        grouped.setdefault((result["scenario"], result["track"]), []).append(result)

    metric_names = (
        "adjacency_precision",
        "adjacency_recall",
        "adjacency_f1",
        "directed_edge_precision",
        "directed_edge_recall",
        "directed_edge_f1",
        "structural_hamming_distance",
        "correctly_unresolved_true_edges",
        "incorrectly_oriented_true_edges",
        "false_direct_temperature_failure_claim_count",
    )
    aggregated_results: list[dict[str, Any]] = []
    for (scenario, track), rows in grouped.items():
        aggregation: dict[str, Any] = {
            "scenario": scenario,
            "track": track,
            "algorithm": rows[0]["algorithm"],
            "ci_test": rows[0]["ci_test"],
            "variables": rows[0]["variables"],
            "n_runs": len(rows),
            "mean_runtime_seconds": _mean_or_none(
                [row["runtime_seconds"] for row in rows]
            ),
        }
        for metric_name in metric_names:
            aggregation[f"mean_{metric_name}"] = _mean_or_none(
                [
                    row["metrics"][metric_name]
                    for row in rows
                    if row["metrics"][metric_name] is not None
                ]
            )
        aggregated_results.append(aggregation)

    fci_variables = list(DISCOVERY_COLUMNS)
    pc_variables = list(CONTINUOUS_DISCOVERY_COLUMNS)
    return {
        "evaluation_metadata": {
            "evaluation": "offline_synthetic_causal_discovery",
            "simulation_seeds": list(simulation_seeds),
            "discovery_seeds": [
                base_discovery_seed + index
                for index in range(len(simulation_seeds))
            ],
            "sample_cap": sample_cap,
            "n_observations": sim_config.n_observations,
            "regime_shift_timestep": shift_t,
            "simulator_config": sim_config.to_dict(),
            "discovery_settings": {
                "alpha": 0.05,
                "max_samples": sample_cap,
                "sampling_strategy": "uniform_random",
                "enforce_setpoint_tiers": False,
                "seed_policy": "base_discovery_seed plus simulation-seed list index",
            },
            "scenario_windows": [
                {"scenario": label, "start_row": start, "end_row": end}
                for label, start, end in scenarios
            ],
            "known_boundary_positions": [shift_t],
            "ground_truth_structural_graph_invariant_across_regimes": True,
            "regime_parameters": gt_spec.regime_parameters["regimes"],
            "comparison": {
                "fci_kci": {
                    "algorithm": "fci",
                    "ci_test": "kci",
                    "variables": fci_variables,
                    "assumption": "FCI permits latent confounding and reports PAG uncertainty.",
                },
                "pc_fisherz": {
                    "algorithm": "pc",
                    "ci_test": "fisherz",
                    "variables": pc_variables,
                    "assumption": (
                        "PC assumes causal sufficiency; Fisher-Z uses the continuous "
                        "variables and excludes binary failure."
                    ),
                },
                "variable_sets_match": fci_variables == pc_variables,
                "metrics_directly_comparable": fci_variables == pc_variables,
                "comparison_limitation": (
                    "Per-track metrics are scored against each track's own variable-"
                    "matched latent projection. FCI/KCI includes binary failure; "
                    "PC/Fisher-Z excludes it, so their graph-recovery metrics are "
                    "not direct like-for-like comparisons."
                ),
            },
            "limitations": [
                "The full-transition window mixes the configured regimes and is not assumed homogeneous.",
                "Random subsampling does not establish IID observations.",
                "Synthetic recovery metrics do not establish real-world industrial validity.",
                "FCI edges retain PAG endpoint uncertainty; unresolved endpoints are not automatically orientation errors.",
            ],
        },
        "ground_truth_latent_projections": {
            track: graph.to_dict() for track, graph in graph_by_track.items()
        },
        "aggregated_results": aggregated_results,
        "per_run_results": per_run_results,
    }
