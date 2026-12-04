"""Run a matched nested FCI/KCI sample-cap comparison on the seed-42 demo."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from causaltwin.engine import FactorySimulator, load_simulator_config
from causaltwin.evaluation.discovery_cap_comparison import (
    run_matched_cap_comparison,
    summarize_cap_comparison,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "simulator.yaml"
DEFAULT_OUTPUT = PROJECT_ROOT / "results" / "discovery_cap_comparison_diagnostic.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--caps", type=int, nargs="+", default=[200, 400, 800])
    parser.add_argument("--requested-caps", type=int, nargs="+", default=[200, 400, 800])
    parser.add_argument(
        "--incomplete-cap-reason",
        default="Not run in this invocation.",
        help="Reason to record for requested caps omitted from --caps.",
    )
    args = parser.parse_args(argv)

    config = load_simulator_config(args.config)
    seed = config.random_seed
    data = FactorySimulator(config, seed=seed).run()
    incomplete_caps = set(args.requested_caps) - set(args.caps)
    report = run_matched_cap_comparison(
        data,
        dataset_seed=seed,
        regime_shift_timestep=config.regime_shift_timestep,
        caps=tuple(args.caps),
        requested_caps=tuple(args.requested_caps),
        incomplete_cap_reasons={cap: args.incomplete_cap_reason for cap in incomplete_caps},
    )
    report["metadata"]["simulator_config_path"] = str(args.config.resolve())
    json_path = args.output.resolve()
    markdown_path = json_path.with_suffix(".md")
    json_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.write_text(json.dumps(report, indent=2, allow_nan=False, sort_keys=True) + "\n", encoding="utf-8")
    markdown_path.write_text(summarize_cap_comparison(report), encoding="utf-8")
    print(summarize_cap_comparison(report))
    print(f"Machine-readable results: {json_path}")
    print(f"Human-readable summary: {markdown_path}")
    return 0 if not report["failures"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
