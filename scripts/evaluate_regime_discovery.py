"""Reproducible offline graph-recovery evaluation across simulator regimes."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import tempfile
from typing import Any

from causaltwin.engine.simulator import load_simulator_config
from causaltwin.evaluation import run_regime_evaluation

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "simulator.yaml"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results" / "regime_discovery_evaluation.json"


def _format(value: float | int | None) -> str:
    return "null" if value is None else f"{value:.3f}"


def _print_summary(report: dict[str, Any], output_path: Path) -> None:
    metadata = report["evaluation_metadata"]
    print(
        "Seeds: "
        f"simulation={metadata['simulation_seeds']}, "
        f"discovery={metadata['discovery_seeds']} | "
        f"sample cap={metadata['sample_cap']}"
    )
    for row in report["aggregated_results"]:
        print(
            f"[{row['scenario']}] {row['algorithm'].upper()}/{row['ci_test']} "
            f"({len(row['variables'])} variables): "
            f"adjacency F1={_format(row['mean_adjacency_f1'])}, "
            f"directed P/R={_format(row['mean_directed_edge_precision'])}/"
            f"{_format(row['mean_directed_edge_recall'])}, "
            f"SHD={_format(row['mean_structural_hamming_distance'])}, "
            f"runtime={_format(row['mean_runtime_seconds'])}s"
        )
    print(
        "Cross-algorithm graph-recovery metrics directly comparable: "
        f"{metadata['comparison']['metrics_directly_comparable']}"
    )
    print(f"Saved JSON report to: {output_path}")


def main(argv: list[str] | None = None) -> int:
    """Run the deterministic-seed offline regime evaluation and write JSON."""
    parser = argparse.ArgumentParser(
        description=(
            "Compare FCI/KCI and PC/Fisher-Z graph recovery on pre-shift, "
            "post-shift, and full-transition simulator windows."
        )
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to simulator YAML configuration.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=[42, 43, 44],
        help="Explicit simulator seeds; discovery seeds increment from --discovery-seed.",
    )
    parser.add_argument(
        "--samples",
        type=int,
        default=400,
        help="Maximum number of rows passed to each discovery run.",
    )
    parser.add_argument(
        "--discovery-seed",
        type=int,
        default=100,
        help="Base seed for deterministic discovery subsampling.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="Path for the strict JSON evaluation report.",
    )
    args = parser.parse_args(argv)

    sim_config = load_simulator_config(args.config)
    report = run_regime_evaluation(
        sim_config,
        simulation_seeds=tuple(args.seeds),
        sample_cap=args.samples,
        base_discovery_seed=args.discovery_seed,
    )
    serialized = json.dumps(report, allow_nan=False, indent=2, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary_name = tempfile.mkstemp(
        dir=str(args.output.parent), prefix=".tmp_regime_evaluation_", suffix=".json"
    )
    temporary_path = Path(temporary_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(serialized)
            handle.flush()
        os.replace(temporary_path, args.output)
    except Exception:
        if temporary_path.exists():
            temporary_path.unlink()
        raise

    _print_summary(report, args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
