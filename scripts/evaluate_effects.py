"""Reproducible offline evaluation of causal effect estimates and abstentions."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from causaltwin.discovery import DiscoveryConfig
from causaltwin.engine.simulator import load_simulator_config
from causaltwin.evaluation import (
    run_effect_evaluation,
    write_effect_evaluation_json,
)
from causaltwin.scm import EffectEstimatorConfig

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "simulator.yaml"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results" / "effect_evaluation.json"


def _format(value: float | None) -> str:
    return "null" if value is None else f"{value:.4f}"


def _print_summary(report: dict[str, Any], output_path: Path) -> None:
    end_to_end = report["end_to_end"]
    metrics = end_to_end["metrics"]
    print(
        f"End-to-end attempted: {metrics['attempted_evaluations']} | "
        f"estimated: {metrics['estimated']} ({_format(metrics['estimated_percentage'])}%) | "
        f"abstained: {metrics['abstained']} ({_format(metrics['abstained_percentage'])}%) | "
        f"estimation skipped: {metrics['skipped_estimations']}"
    )
    print(
        f"Comparable estimates: {metrics['comparable_estimate_count']} | "
        f"MAE={_format(metrics['mean_absolute_error'])} | "
        f"RMSE={_format(metrics['root_mean_squared_error'])} | "
        f"CI coverage={_format(metrics['confidence_interval_coverage'])} | "
        f"mean CI width={_format(metrics['mean_confidence_interval_width'])}"
    )
    print(
        f"Correct expected abstentions: {metrics['correct_abstention_count']}/"
        f"{metrics['scored_expected_abstention_case_count']} scored "
        f"({metrics['unscored_expected_abstention_case_count']} unscored) | "
        f"incorrect estimates={metrics['incorrect_estimate_count']}"
    )
    for regime, summary in end_to_end["metrics_by_regime"].items():
        print(
            f"[end-to-end:{regime}] estimated={summary['estimated']}, "
            f"abstained={summary['abstained']}, "
            f"MAE={_format(summary['mean_absolute_error'])}, "
            f"RMSE={_format(summary['root_mean_squared_error'])}"
        )
    gate = report["gate_isolation"]["summary"]
    print(
        f"Gate isolation: estimated={gate['estimated']}, "
        f"abstained={gate['abstained']}, skipped estimations={gate['skipped_estimations']}, "
        f"MAE={_format(gate['mean_absolute_error'])}"
    )
    print("End-to-end case gates:")
    for case in end_to_end["cases"]:
        gates = case["outcomes"]
        print(
            f"  {case['case_id']}: identification={gates['identification']['status']} "
            f"({gates['identification']['result_status']}), "
            f"path={gates['possible_path_preflight']['status']}, "
            f"stationarity={gates['stationarity_preflight']['status']}, "
            f"eligibility={gates['estimator_eligibility']['status']}, "
            f"execution={gates['estimator_execution']['status']}"
            f"/{gates['estimator_execution']['result_status']}, "
            f"outcome={gates['final_case_outcome']['status']}, "
            f"first_stop={gates['final_case_outcome']['first_stopping_stage']}"
        )
    print(f"Saved strict JSON report to: {output_path}")


def main(argv: list[str] | None = None) -> int:
    """Run the existing estimator pipeline and write its offline evaluation."""
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate CausalTwin effect estimation against paired simulator "
            "ground-truth contrasts."
        )
    )
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG_PATH)
    parser.add_argument("--obs-seed", type=int, default=42)
    parser.add_argument(
        "--oracle-seed",
        type=int,
        default=None,
        help="Oracle seed (defaults to --obs-seed for matched source random streams).",
    )
    parser.add_argument("--discovery-seed", type=int, default=142)
    parser.add_argument("--estimator-seed", type=int, default=42)
    parser.add_argument("--oracle-repeats", type=int, default=10)
    parser.add_argument("--max-samples", type=int, default=400)
    parser.add_argument("--bootstrap", type=int, default=200)
    parser.add_argument(
        "--regimes",
        nargs="+",
        choices=("pre_shift", "post_shift", "full_transition"),
        default=["pre_shift", "post_shift", "full_transition"],
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    sim_config = load_simulator_config(args.config)
    report = run_effect_evaluation(
        sim_config,
        discovery_config=DiscoveryConfig(
            algorithm="fci",
            ci_test="kci",
            max_samples=args.max_samples,
            seed=args.discovery_seed,
        ),
        estimator_config=EffectEstimatorConfig(
            n_bootstrap=args.bootstrap,
            seed=args.estimator_seed,
        ),
        regimes=tuple(args.regimes),
        oracle_repeats=args.oracle_repeats,
        obs_seed=args.obs_seed,
        oracle_base_seed=args.oracle_seed,
    )
    write_effect_evaluation_json(report, args.output)
    _print_summary(report, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
