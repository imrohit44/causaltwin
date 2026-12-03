"""Fixed-dataset resampling diagnostics for observational discovery stability."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version
from itertools import combinations
import platform
import statistics
import sys
from time import perf_counter
from typing import Any

import pandas as pd

from causaltwin.discovery import DISCOVERY_COLUMNS, CausalDiscoveryEngine, DiscoveryConfig

try:
    CAUSAL_LEARN_VERSION = version("causal-learn")
except PackageNotFoundError:  # pragma: no cover - required dependency at runtime
    CAUSAL_LEARN_VERSION = "package version unavailable"


def _pair_key(left: str, right: str, order: dict[str, int]) -> tuple[str, str]:
    return (left, right) if order[left] < order[right] else (right, left)


def _endpoint_pair(edge: Any, pair: tuple[str, str]) -> tuple[str, str]:
    if edge.source == pair[0]:
        return edge.source_endpoint, edge.target_endpoint
    return edge.target_endpoint, edge.source_endpoint


def _mean_pairwise_jaccard(edge_sets: list[set[tuple[str, str]]]) -> float | None:
    if len(edge_sets) < 2:
        return None
    scores: list[float] = []
    for first, second in combinations(edge_sets, 2):
        union = first | second
        # Define two empty skeletons as identical (Jaccard = 1).
        scores.append(1.0 if not union else len(first & second) / len(union))
    return statistics.fmean(scores)


def run_fixed_dataset_stability(
    data: pd.DataFrame,
    *,
    dataset_seed: int,
    regime_shift_timestep: int,
    resampling_seeds: tuple[int, ...] = (100, 101, 102, 103, 104),
    max_samples: int = 400,
    alpha: float = 0.05,
) -> dict[str, Any]:
    """Repeat FCI/KCI on fixed regime windows, varying only subsampling seed."""
    if len(resampling_seeds) < 2:
        raise ValueError("At least two resampling seeds are required.")
    if len(data) <= regime_shift_timestep:
        raise ValueError("Dataset must extend beyond the configured regime boundary.")
    if tuple(data.columns) != DISCOVERY_COLUMNS:
        raise ValueError("Input must contain exactly the observable discovery columns in schema order.")

    windows = {
        "pre_shift": (0, regime_shift_timestep),
        "post_shift": (regime_shift_timestep, len(data)),
    }
    variable_order = {name: index for index, name in enumerate(DISCOVERY_COLUMNS)}
    pair_list = list(combinations(DISCOVERY_COLUMNS, 2))
    regime_results: dict[str, Any] = {}

    for regime, (start, end) in windows.items():
        fixed_window = data.iloc[start:end]
        pair_edges: dict[tuple[str, str], list[tuple[str, str] | None]] = {
            pair: [] for pair in pair_list
        }
        per_run: list[dict[str, Any]] = []
        skeletons: list[set[tuple[str, str]]] = []

        for seed in resampling_seeds:
            config = DiscoveryConfig(
                algorithm="fci",
                ci_test="kci",
                alpha=alpha,
                max_samples=max_samples,
                seed=seed,
                enforce_setpoint_tiers=False,
                subsampling_strategy="uniform_random",
            )
            engine = CausalDiscoveryEngine(config)
            started = perf_counter()
            report = engine.discover(
                data,
                regime_label=regime,
                start_row=start,
                end_row=end,
                known_boundary_positions=(regime_shift_timestep,),
            )
            elapsed = perf_counter() - started

            observed_states: dict[tuple[str, str], tuple[str, str]] = {}
            for edge in report.edges:
                pair = _pair_key(edge.source, edge.target, variable_order)
                observed_states[pair] = _endpoint_pair(edge, pair)
            skeletons.append(set(observed_states))
            for pair in pair_list:
                pair_edges[pair].append(observed_states.get(pair))

            per_run.append(
                {
                    "resampling_seed": seed,
                    "status": report.status,
                    "n_rows_window": report.n_rows_window,
                    "n_rows_used": report.n_rows_used,
                    "subsampled": report.subsampled,
                    "runtime_seconds": float(elapsed),
                    "edges": [edge.to_dict() for edge in report.edges],
                }
            )

        adjacency_rows: list[dict[str, Any]] = []
        for pair in pair_list:
            states = pair_edges[pair]
            present = [state for state in states if state is not None]
            state_counts: dict[str, int] = {}
            left_counts = {mark: 0 for mark in ("TAIL", "ARROW", "CIRCLE")}
            right_counts = {mark: 0 for mark in ("TAIL", "ARROW", "CIRCLE")}
            for left_mark, right_mark in present:
                state = f"{left_mark}-{right_mark}"
                state_counts[state] = state_counts.get(state, 0) + 1
                left_counts[left_mark] += 1
                right_counts[right_mark] += 1

            directed_states = {
                "TAIL-ARROW": state_counts.get("TAIL-ARROW", 0),
                "ARROW-TAIL": state_counts.get("ARROW-TAIL", 0),
            }
            directed_count = sum(directed_states.values())
            n_present = len(present)
            total = len(resampling_seeds)
            adjacency_rows.append(
                {
                    "pair": list(pair),
                    "adjacency_count": n_present,
                    "adjacency_frequency": n_present / total,
                    "endpoint_frequency_by_canonical_side": {
                        pair[0]: {
                            mark: {"count": count, "frequency_per_repetition": count / total}
                            for mark, count in left_counts.items()
                        },
                        pair[1]: {
                            mark: {"count": count, "frequency_per_repetition": count / total}
                            for mark, count in right_counts.items()
                        },
                    },
                    "edge_state_frequency": {
                        state: {"count": count, "frequency_per_repetition": count / total}
                        for state, count in sorted(state_counts.items())
                    },
                    "orientation_stability": {
                        "definition": "Most frequent definite tail-arrow direction divided by repetitions with a definite directed edge; circle and tail-tail states are excluded.",
                        "definitely_directed_repetitions": directed_count,
                        "agreement": max(directed_states.values()) / directed_count if directed_count else None,
                    },
                }
            )

        runtimes = [run["runtime_seconds"] for run in per_run]
        regime_results[regime] = {
            "window_bounds": [start, end],
            "window_row_count": len(fixed_window),
            "per_run": per_run,
            "adjacencies": adjacency_rows,
            "graph_level_stability": {
                "metric": "mean_pairwise_skeleton_jaccard",
                "value": _mean_pairwise_jaccard(skeletons),
                "empty_union_definition": "Jaccard is 1.0 when both compared skeletons are empty.",
            },
            "runtime_seconds": {
                "per_run": runtimes,
                "mean": statistics.fmean(runtimes),
                "median": statistics.median(runtimes),
                "minimum": min(runtimes),
                "maximum": max(runtimes),
            },
        }

    pre = regime_results["pre_shift"]["graph_level_stability"]["value"]
    post = regime_results["post_shift"]["graph_level_stability"]["value"]
    recurrent = {
        regime: [row["pair"] for row in result["adjacencies"] if row["adjacency_count"] == len(resampling_seeds)]
        for regime, result in regime_results.items()
    }
    return {
        "experiment": "fixed_dataset_observational_fci_kci_resampling_stability",
        "metadata": {
            "dataset_seed": dataset_seed,
            "dataset_rows": len(data),
            "dataset_columns": list(data.columns),
            "algorithm": "fci",
            "ci_test": "kci",
            "alpha": alpha,
            "max_samples": max_samples,
            "subsampling_strategy": "uniform_random_without_replacement",
            "resampling_seeds": list(resampling_seeds),
            "repetitions_per_window": len(resampling_seeds),
            "enforce_setpoint_tiers": False,
            "preprocessing": "Existing discovery validation and variable selection; all eight observable columns; no additional preprocessing.",
            "regime_boundary_source": "Configured simulator regime_shift_timestep supplied as window metadata; not used to orient or filter edges.",
            "limitations": [
                "Uniform sampling without replacement does not account for temporal dependence and is not a time-series bootstrap.",
                "Recurrence frequencies are empirical under this resampling procedure, not probabilities that an edge is causal or correct.",
                "The fixed synthetic realization and selected windows do not establish real-world validity or regime invariance.",
                "No simulator ground truth or background constraints are used to orient or filter discovered graphs.",
            ],
            "software": {
                "python": sys.version.split()[0],
                "platform": platform.platform(),
                "causal_learn": CAUSAL_LEARN_VERSION,
            },
        },
        "summary": {
            "recurrent_adjacencies": recurrent,
            "pre_shift_mean_pairwise_jaccard": pre,
            "post_shift_mean_pairwise_jaccard": post,
            "difference_post_minus_pre": None if pre is None or post is None else post - pre,
            "interpretation": "Frequencies describe recurrence across uniform subsamples of one fixed dataset; they do not estimate causal truth. Pre/post windows are descriptive comparisons, not evidence of a causal change.",
        },
        "regimes": regime_results,
    }


def summarize_discovery_stability(report: dict[str, Any]) -> str:
    """Render a concise human-readable interpretation from machine-readable output."""
    metadata = report["metadata"]
    repetitions = metadata["repetitions_per_window"]
    delta = report["summary"]["difference_post_minus_pre"]
    lines = [
        "# Fixed-dataset FCI/KCI resampling stability",
        "",
        f"Dataset seed {metadata['dataset_seed']}, {metadata['dataset_rows']} rows; {repetitions} uniform subsamples per regime, cap {metadata['max_samples']}; seeds {', '.join(map(str, metadata['resampling_seeds']))}.",
        f"Mean skeleton Jaccard, post-shift minus pre-shift: {delta:+.3f}." if delta is not None else "Mean skeleton Jaccard difference: unavailable.",
        "",
    ]
    for regime in ("pre_shift", "post_shift"):
        result = report["regimes"][regime]
        jaccard = result["graph_level_stability"]["value"]
        recurrent = [" -- ".join(row["pair"]) for row in result["adjacencies"] if row["adjacency_count"] == repetitions]
        varying = [row for row in result["adjacencies"] if 0 < row["adjacency_count"] < repetitions]
        lines.extend(
            [
                f"## {regime.replace('_', ' ').title()}",
                f"Window rows {result['window_bounds'][0]}-{result['window_bounds'][1]} (n={result['window_row_count']}); mean pairwise skeleton Jaccard {jaccard:.3f}.",
                "Adjacencies present in every repetition: " + (", ".join(recurrent) if recurrent else "none"),
                "Adjacencies present in some but not all repetitions: " + (", ".join(" -- ".join(row["pair"]) for row in varying) if varying else "none"),
            ]
        )
        unresolved: list[str] = []
        varying_marks: list[str] = []
        for row in result["adjacencies"]:
            states = row["edge_state_frequency"]
            if any("CIRCLE" in state for state in states):
                circle_states = ", ".join(f"{state} {detail['count']}/{repetitions}" for state, detail in states.items() if "CIRCLE" in state)
                unresolved.append(f"{' -- '.join(row['pair'])}: {circle_states}")
            if len(states) > 1:
                all_states = ", ".join(f"{state} {detail['count']}/{repetitions}" for state, detail in states.items())
                varying_marks.append(f"{' -- '.join(row['pair'])}: {all_states}")
        lines.append("Observed states containing circle endpoints: " + ("; ".join(unresolved) if unresolved else "none"))
        lines.append("Pairs with varying edge states: " + ("; ".join(varying_marks) if varying_marks else "none"))
        runtime = result["runtime_seconds"]
        lines.append(f"Runtime per run: median {runtime['median']:.2f}s (min {runtime['minimum']:.2f}s, max {runtime['maximum']:.2f}s).")
        lines.append("")
    lines.extend(
        [
            "## Interpretation limits",
            "Endpoint and adjacency frequencies are empirical recurrence counts under uniform row subsampling, not causal probabilities. Uniform sampling does not account for temporal dependence. The windows are descriptive and recurrence does not establish that an edge is correct, causal, or invariant in real equipment.",
        ]
    )
    return "\n".join(lines) + "\n"
