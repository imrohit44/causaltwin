"""Matched nested sample-cap comparison for fixed-data FCI/KCI discovery."""

from __future__ import annotations

from hashlib import sha256
from itertools import combinations
import statistics
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd

from causaltwin.discovery import DISCOVERY_COLUMNS, CausalDiscoveryEngine, DiscoveryConfig


def _canonical_pair(a: str, b: str, order: dict[str, int]) -> tuple[str, str]:
    return (a, b) if order[a] < order[b] else (b, a)


def _canonical_marks(edge: Any, pair: tuple[str, str]) -> tuple[str, str]:
    if edge.source == pair[0]:
        return edge.source_endpoint, edge.target_endpoint
    return edge.target_endpoint, edge.source_endpoint


def _jaccard_mean(skeletons: list[set[tuple[str, str]]]) -> float | None:
    if len(skeletons) < 2:
        return None
    values = []
    for first, second in combinations(skeletons, 2):
        union = first | second
        values.append(1.0 if not union else len(first & second) / len(union))
    return statistics.fmean(values)


def _matched_order(window_n: int, seed: int, matched_cap: int) -> np.ndarray:
    """Build a nested order whose first matched_cap rows match the engine's selected set."""
    rng = np.random.default_rng(seed)
    matched = rng.choice(window_n, size=matched_cap, replace=False)
    base_order = rng.permutation(matched)
    selected_mask = np.ones(window_n, dtype=bool)
    selected_mask[matched] = False
    remaining = np.flatnonzero(selected_mask)
    extension = rng.choice(remaining, size=window_n - matched_cap, replace=False)
    return np.concatenate((base_order, extension)).astype(np.int64, copy=False)


def _sample_fingerprint(indices: np.ndarray) -> str:
    normalized = np.asarray(indices, dtype="<i8")
    return sha256(normalized.tobytes()).hexdigest()


def run_matched_cap_comparison(
    data: pd.DataFrame,
    *,
    dataset_seed: int,
    regime_shift_timestep: int,
    caps: tuple[int, ...] = (200, 400, 800),
    resampling_seeds: tuple[int, ...] = (100, 101, 102, 103, 104),
    alpha: float = 0.05,
    requested_caps: tuple[int, ...] | None = None,
    incomplete_cap_reasons: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Run FCI/KCI on nested samples; only sample cap varies within a seed/window."""
    if len(resampling_seeds) < 2:
        raise ValueError("At least two resampling seeds are required.")
    if not caps or tuple(sorted(set(caps))) != caps or any(cap < 20 for cap in caps):
        raise ValueError("caps must be unique, increasing integers >= 20.")
    if 400 not in caps:
        raise ValueError("caps must include 400 to match the existing stability diagnostic.")
    requested_caps = requested_caps or caps
    if not set(caps).issubset(requested_caps):
        raise ValueError("completed caps must be a subset of requested_caps.")
    if len(data) <= regime_shift_timestep:
        raise ValueError("Dataset must extend beyond the configured regime boundary.")
    if tuple(data.columns) != DISCOVERY_COLUMNS:
        raise ValueError("Input must contain exactly the observable discovery columns in schema order.")

    windows = {
        "pre_shift": (0, regime_shift_timestep),
        "post_shift": (regime_shift_timestep, len(data)),
    }
    max_cap = max(caps)
    if any(end - start < max_cap for start, end in windows.values()):
        raise ValueError("Every regime window must contain at least the largest requested cap.")
    variable_order = {name: i for i, name in enumerate(DISCOVERY_COLUMNS)}
    pairs = list(combinations(DISCOVERY_COLUMNS, 2))
    regime_results: dict[str, Any] = {}
    failures: list[dict[str, Any]] = []

    for regime, (start, end) in windows.items():
        window = data.iloc[start:end]
        orders = {
            seed: _matched_order(len(window), seed, 400)
            for seed in resampling_seeds
        }
        cap_results: dict[str, Any] = {}

        for cap in caps:
            pair_states: dict[tuple[str, str], list[tuple[str, str] | None]] = {
                pair: [] for pair in pairs
            }
            skeletons: list[set[tuple[str, str]]] = []
            per_run: list[dict[str, Any]] = []
            cap_failed = False

            for seed in resampling_seeds:
                nested_prefix_indices = orders[seed][:cap]
                # Keep the selected set nested, but submit rows in original
                # temporal order because input quality validation requires a
                # monotonically increasing row index.
                local_indices = np.sort(nested_prefix_indices)
                sampled = window.iloc[local_indices]
                global_indices = local_indices + start
                config = DiscoveryConfig(
                    algorithm="fci",
                    ci_test="kci",
                    alpha=alpha,
                    max_samples=cap,
                    seed=seed,
                    enforce_setpoint_tiers=False,
                    subsampling_strategy="uniform_random",
                )
                engine = CausalDiscoveryEngine(config)
                started = perf_counter()
                try:
                    # Input already has exactly the selected sample size, so the
                    # production engine's internal subsampler is not invoked.
                    report = engine.discover(sampled, regime_label=regime)
                except (MemoryError, KeyboardInterrupt) as exc:
                    elapsed = perf_counter() - started
                    failure = {
                        "regime": regime,
                        "cap": cap,
                        "resampling_seed": seed,
                        "error_type": type(exc).__name__,
                        "reason": str(exc) or "interrupted",
                        "runtime_seconds": float(elapsed),
                    }
                    failures.append(failure)
                    per_run.append(
                        {
                            **failure,
                            "status": "FAILED",
                            "sample_count": cap,
                            "sample_indices_sha256": _sample_fingerprint(global_indices),
                            "sample_indices": global_indices.tolist(),
                            "nested_prefix_indices": (nested_prefix_indices + start).tolist(),
                        }
                    )
                    cap_failed = True
                    break
                elapsed = perf_counter() - started

                edge_states: dict[tuple[str, str], tuple[str, str]] = {}
                notation_counts: dict[str, int] = {}
                for edge in report.edges:
                    pair = _canonical_pair(edge.source, edge.target, variable_order)
                    edge_states[pair] = _canonical_marks(edge, pair)
                    connector = edge.notation.split()[1]
                    notation_counts[connector] = notation_counts.get(connector, 0) + 1
                skeleton = set(edge_states)
                skeletons.append(skeleton)
                for pair in pairs:
                    pair_states[pair].append(edge_states.get(pair))

                per_run.append(
                    {
                        "resampling_seed": seed,
                        "status": report.status,
                        "sample_count": cap,
                        "sample_indices_sha256": _sample_fingerprint(global_indices),
                        "sample_indices": global_indices.tolist(),
                        "nested_prefix_indices": (nested_prefix_indices + start).tolist(),
                        "n_rows_used": report.n_rows_used,
                        "edge_count": len(report.edges),
                        "edge_notation_counts": notation_counts,
                        "unresolved_edge_count": sum(
                            1 for state in edge_states.values() if "CIRCLE" in state
                        ),
                        "directed_edge_count": sum(
                            1 for state in edge_states.values()
                            if state in (("TAIL", "ARROW"), ("ARROW", "TAIL"))
                        ),
                        "runtime_seconds": float(elapsed),
                        "edges": [edge.to_dict() for edge in report.edges],
                    }
                )

            if cap_failed:
                cap_results[str(cap)] = {
                    "status": "FAILED",
                    "failure": failures[-1],
                    "per_run": per_run,
                }
                break

            adjacency_frequencies = []
            for pair in pairs:
                states = pair_states[pair]
                present = [state for state in states if state is not None]
                left_counts = {mark: 0 for mark in ("TAIL", "ARROW", "CIRCLE")}
                right_counts = {mark: 0 for mark in ("TAIL", "ARROW", "CIRCLE")}
                state_counts: dict[str, int] = {}
                for left, right in present:
                    key = f"{left}-{right}"
                    state_counts[key] = state_counts.get(key, 0) + 1
                    left_counts[left] += 1
                    right_counts[right] += 1
                total = len(resampling_seeds)
                directed = state_counts.get("TAIL-ARROW", 0) + state_counts.get("ARROW-TAIL", 0)
                directed_agreement = (
                    max(state_counts.get("TAIL-ARROW", 0), state_counts.get("ARROW-TAIL", 0)) / directed
                    if directed else None
                )
                adjacency_frequencies.append(
                    {
                        "pair": list(pair),
                        "adjacency_count": len(present),
                        "adjacency_frequency": len(present) / total,
                        "endpoint_frequency_by_canonical_side": {
                            pair[0]: {mark: {"count": n, "frequency_per_repetition": n / total} for mark, n in left_counts.items()},
                            pair[1]: {mark: {"count": n, "frequency_per_repetition": n / total} for mark, n in right_counts.items()},
                        },
                        "edge_state_frequency": {
                            key: {"count": n, "frequency_per_repetition": n / total}
                            for key, n in sorted(state_counts.items())
                        },
                        "definite_directed_orientation_agreement": directed_agreement,
                    }
                )

            runtimes = [run["runtime_seconds"] for run in per_run]
            cap_results[str(cap)] = {
                "status": "COMPLETED",
                "per_run": per_run,
                "adjacencies": adjacency_frequencies,
                "graph_level_stability": {
                    "metric": "mean_pairwise_skeleton_jaccard",
                    "value": _jaccard_mean(skeletons),
                    "empty_union_definition": "Jaccard is 1.0 when both compared skeletons are empty.",
                },
                "summary": {
                    "mean_edge_count": statistics.fmean(run["edge_count"] for run in per_run),
                    "mean_unresolved_edge_count": statistics.fmean(run["unresolved_edge_count"] for run in per_run),
                    "mean_definitely_directed_edge_count": statistics.fmean(run["directed_edge_count"] for run in per_run),
                },
                "runtime_seconds": {
                    "per_run": runtimes,
                    "mean": statistics.fmean(runtimes),
                    "median": statistics.median(runtimes),
                    "minimum": min(runtimes),
                    "maximum": max(runtimes),
                },
                "peak_memory": {"status": "NOT_MEASURED", "reason": "A reliable per-run peak including native NumPy/KCI allocations is not available from the dependency-free cross-platform measurement used here."},
            }
        for cap in requested_caps:
            if cap not in caps:
                reason = (incomplete_cap_reasons or {}).get(
                    cap, "Cap was requested but not run."
                )
                cap_results[str(cap)] = {
                    "status": "NOT_COMPLETED",
                    "failure": {"cap": cap, "reason": reason},
                    "per_run": [],
                }
                failures.append({"cap": cap, "regime": regime, "error_type": "NOT_COMPLETED", "reason": reason})
        regime_results[regime] = {
            "window_bounds": [start, end],
            "window_row_count": end - start,
            "matched_sample_design": "For each seed, the first 400 selected rows are the same set as DiscoveryConfig's uniform choice(seed, 400), randomly ordered; additional rows are sampled uniformly without replacement from its complement. Every cap uses a prefix of this ordering.",
            "caps": cap_results,
            "cap_comparisons": _compare_caps(cap_results),
        }

    return {
        "experiment": "matched_nested_discovery_sample_cap_comparison",
        "metadata": {
            "dataset_seed": dataset_seed,
            "dataset_rows": len(data),
            "dataset_columns": list(data.columns),
            "algorithm": "fci",
            "ci_test": "kci",
            "alpha": alpha,
            "caps": list(caps),
            "requested_caps": list(requested_caps),
            "resampling_seeds": list(resampling_seeds),
            "repetitions_per_window_cap": len(resampling_seeds),
            "subsampling": "Nested uniform samples without replacement from one deterministic per-seed row ordering; 200 is a subset of 400, and 400 a subset of 800.",
            "400_row_membership": "Matches the selected row set produced by the existing engine uniform_random sampler for the same window and seed; input order is randomized to permit an unbiased nested 200-row prefix.",
            "background_setpoint_constraints": False,
            "peak_memory": "Not measured; no reliable dependency-free cross-platform per-run measurement includes native NumPy/KCI allocations.",
            "limitations": [
                "Uniform subsampling does not account for temporal dependence.",
                "Recurrence frequencies are empirical under this nested sampling design, not causal probabilities.",
                "Results concern one fixed synthetic dataset and do not establish edge truth or real-world validity.",
                "No ground truth or background constraints are used to orient or filter discovered graphs.",
            ],
        },
        "failures": failures,
        "regimes": regime_results,
    }


def _compare_caps(results: dict[str, Any]) -> list[dict[str, Any]]:
    completed = [int(cap) for cap, data in results.items() if data.get("status") == "COMPLETED"]
    comparisons = []
    for lower, upper in zip(completed, completed[1:]):
        left, right = results[str(lower)], results[str(upper)]
        left_edges = {tuple(row["pair"]): row for row in left["adjacencies"]}
        right_edges = {tuple(row["pair"]): row for row in right["adjacencies"]}
        changes = []
        for pair in sorted(left_edges):
            a, b = left_edges[pair], right_edges[pair]
            if a["adjacency_frequency"] != b["adjacency_frequency"] or a["edge_state_frequency"] != b["edge_state_frequency"]:
                changes.append(
                    {
                        "pair": list(pair),
                        "lower_adjacency_frequency": a["adjacency_frequency"],
                        "upper_adjacency_frequency": b["adjacency_frequency"],
                        "lower_edge_states": a["edge_state_frequency"],
                        "upper_edge_states": b["edge_state_frequency"],
                    }
                )
        comparisons.append(
            {
                "lower_cap": lower,
                "upper_cap": upper,
                "mean_pairwise_skeleton_jaccard_change": right["graph_level_stability"]["value"] - left["graph_level_stability"]["value"],
                "mean_edge_count_change": right["summary"]["mean_edge_count"] - left["summary"]["mean_edge_count"],
                "mean_unresolved_edge_count_change": right["summary"]["mean_unresolved_edge_count"] - left["summary"]["mean_unresolved_edge_count"],
                "mean_runtime_ratio": right["runtime_seconds"]["mean"] / left["runtime_seconds"]["mean"],
                "changed_pairs": changes,
            }
        )
    return comparisons


def summarize_cap_comparison(report: dict[str, Any]) -> str:
    lines = [
        "# Matched nested FCI/KCI sample-cap comparison",
        "",
        f"Fixed dataset seed {report['metadata']['dataset_seed']}, {report['metadata']['dataset_rows']} rows; caps {', '.join(map(str, report['metadata']['caps']))}; resampling seeds {', '.join(map(str, report['metadata']['resampling_seeds']))}.",
        "Samples are nested prefixes of one per-window, per-seed ordering. The 400-row set matches the existing stability sampler's selected membership; no setpoint background constraints are applied.",
        "",
    ]
    for regime, regime_result in report["regimes"].items():
        lines.append(f"## {regime.replace('_', ' ').title()} window {regime_result['window_bounds']}")
        for cap, result in regime_result["caps"].items():
            if result["status"] != "COMPLETED":
                failure = result.get("failure", {})
                failure_type = failure.get("error_type", result["status"])
                reason = failure.get("reason", "No completed per-run result was recorded.")
                lines.append(f"Cap {cap}: {failure_type} ({reason}).")
                continue
            lines.append(
                f"Cap {cap}: mean skeleton Jaccard {result['graph_level_stability']['value']:.3f}; "
                f"mean edges {result['summary']['mean_edge_count']:.2f}; "
                f"mean unresolved edges {result['summary']['mean_unresolved_edge_count']:.2f}; "
                f"runtime median {result['runtime_seconds']['median']:.2f}s "
                f"(min {result['runtime_seconds']['minimum']:.2f}s, max {result['runtime_seconds']['maximum']:.2f}s)."
            )
        for comparison in regime_result["cap_comparisons"]:
            lines.append(
                f"Cap {comparison['lower_cap']} -> {comparison['upper_cap']}: "
                f"Jaccard change {comparison['mean_pairwise_skeleton_jaccard_change']:+.3f}; "
                f"unresolved-edge change {comparison['mean_unresolved_edge_count_change']:+.2f}; "
                f"mean runtime ratio {comparison['mean_runtime_ratio']:.2f}x; "
                f"pairs with changed adjacency/edge-state recurrence {len(comparison['changed_pairs'])}."
            )
        lines.append("")
    lines.extend(
        [
            "## Interpretation limits",
            "A larger cap is not automatically better; changes may affect adjacency and endpoint marks differently. PAG circles and partial arrows are preserved and are not converted to directed edges. Frequencies are recurrence under this resampling design, not causal probabilities. Uniform row sampling does not account for temporal dependence. Peak memory was not measured reliably.",
            "The experiment alone does not justify changing the production 400-row default; retain it pending broader accuracy/runtime assessment.",
        ]
    )
    return "\n".join(lines) + "\n"
