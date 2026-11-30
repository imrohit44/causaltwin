"""Placeholder verification script for Milestone 1 (Phase 1, Step 1)."""

from __future__ import annotations

import argparse
from pathlib import Path

from causaltwin.engine import FactorySimulator, load_simulator_config

DEFAULT_CONFIG_PATH = Path(__file__).resolve().parents[1] / "configs" / "simulator.yaml"


def verify_foundation(config_path: Path = DEFAULT_CONFIG_PATH) -> dict[str, object]:
    """Load simulator configuration and verify placeholder simulator initialization."""
    config = load_simulator_config(config_path)
    simulator = FactorySimulator(config)
    return simulator.get_metadata()


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for Milestone 1 foundation verification."""
    parser = argparse.ArgumentParser(
        description="Verify CausalTwin Phase 1 Step 1 foundation."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=DEFAULT_CONFIG_PATH,
        help="Path to the simulator YAML configuration file.",
    )
    args = parser.parse_args(argv)

    metadata = verify_foundation(args.config)
    print("CausalTwin Milestone 1 foundation check passed:")
    for key, value in metadata.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
