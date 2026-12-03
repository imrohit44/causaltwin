"""Measure FCI/KCI graph recurrence across subsamples of one fixed dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from causaltwin.engine import FactorySimulator, load_simulator_config
from causaltwin.evaluation.discovery_stability import (
    run_fixed_dataset_stability,
    summarize_discovery_stability,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "simulator.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "discovery_stability_diagnostic.json"


def _write(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repetitions", type=int, default=5)
    parser.add_argument("--resampling-seed", type=int, default=100)
    parser.add_argument("--max-samples", type=int, default=400)
    args = parser.parse_args(argv)
    if args.repetitions < 2:
        parser.error("--repetitions must be at least 2")

    config = load_simulator_config(args.config)
    dataset_seed = config.random_seed
    observations = FactorySimulator(config, seed=dataset_seed).run()
    seeds = tuple(args.resampling_seed + i for i in range(args.repetitions))
    report = run_fixed_dataset_stability(
        observations,
        dataset_seed=dataset_seed,
        regime_shift_timestep=config.regime_shift_timestep,
        resampling_seeds=seeds,
        max_samples=args.max_samples,
    )
    report["metadata"]["simulator_config_path"] = str(args.config.resolve())
    json_path = args.output.resolve()
    markdown_path = json_path.with_suffix(".md")
    _write(json_path, json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n")
    _write(markdown_path, summarize_discovery_stability(report))
    print(summarize_discovery_stability(report))
    print(f"Machine-readable results: {json_path}")
    print(f"Human-readable summary: {markdown_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
