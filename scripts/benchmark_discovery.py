"""Offline causal discovery and SCM benchmark CLI for CausalTwin."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from causaltwin.engine.simulator import load_simulator_config
from causaltwin.evaluation import run_benchmark

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "simulator.yaml"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results" / "discovery_benchmark.json"


def _fmt_metric(value: float | None, fmt: str = ".3f") -> str:
    return "null" if value is None else f"{value:{fmt}}"


def _print_summary(report: dict[str, Any], output_path: Path) -> None:
    meta = report["benchmark_metadata"]
    print("=" * 72)
    print("CausalTwin Offline Causal Evaluation Summary")
    print("=" * 72)
    print(
        f"Repeats: {meta['repeats']} | Sample caps: {meta['sample_sizes']} | "
        f"Regime shift at t={meta['regime_shift_timestep']}"
    )
    print(f"Note: {meta['sampling_limitation']}\n")

    for row in report["aggregated_results"]:
        print(
            f"[{row['regime_label']}] {row['algorithm'].upper()}/{row['ci_test']} "
            f"(max_samples={row['max_samples']}, bk={row['enforce_setpoint_tiers']}): "
            f"F1={_fmt_metric(row['mean_skeleton_f1'])} "
            f"(P={_fmt_metric(row['mean_skeleton_precision'])}, R={_fmt_metric(row['mean_skeleton_recall'])}), "
            f"oriented={_fmt_metric(row['mean_fully_oriented_rate'])}, "
            f"ambig={_fmt_metric(row['mean_ambiguity_rate'])}, "
            f"false_dir={_fmt_metric(row['mean_false_definite_ancestral_claims'], '.2f')}, "
            f"jaccard={_fmt_metric(row['mean_pairwise_skeleton_jaccard'])}, "
            f"time={_fmt_metric(row['mean_runtime_seconds'], '.2f')}s, "
            f"scm_ok={row['all_scm_checks_passed']}"
        )
    print(f"\nSaved strict JSON report to: {output_path}")
    print("=" * 72)


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for offline causal discovery benchmarking."""
    parser = argparse.ArgumentParser(
        description="Run offline CausalTwin discovery and SCM evaluation benchmark."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to simulator YAML configuration.",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=3,
        help="Number of independent simulator/discovery replications.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=400,
        help="Discovery sample cap (ignored if --sample-sizes is provided).",
    )
    parser.add_argument(
        "--sample-sizes",
        type=int,
        nargs="+",
        default=None,
        help="Optional list of sample caps to compare (e.g., --sample-sizes 200 400).",
    )
    parser.add_argument(
        "--include-constrained",
        action="store_true",
        help="Also run FCI/KCI with enforce_setpoint_tiers=True.",
    )
    parser.add_argument(
        "--skip-pc",
        action="store_true",
        help="Skip the 7-variable PC/Fisher-Z continuous baseline.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path to write strict JSON benchmark report.",
    )
    args = parser.parse_args(argv)

    sim_config = load_simulator_config(args.config)
    sample_sizes = tuple(args.sample_sizes) if args.sample_sizes else (args.samples,)

    report = run_benchmark(
        sim_config,
        repeats=args.repeats,
        sample_sizes=sample_sizes,
        include_constrained=args.include_constrained,
        include_pc=not args.skip_pc,
    )

    serialized = json.dumps(report, allow_nan=False, indent=2)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(args.output.parent), prefix=".tmp_benchmark_", suffix=".json"
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
        os.replace(tmp_path, args.output)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise

    _print_summary(report, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
