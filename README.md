# CausalTwin

**CausalTwin** is an industrial causal intelligence engine built for the SpectoV hackathon. It models factory equipment dynamics, sensor observations, regime shifts (such as coolant degradation), and equipment failure mechanisms under a structured causal framework.

## Current Development Phase

**Phase 1, Step 1 — Initial Project Foundation**

This milestone establishes:
- Python package configuration (`pyproject.toml`) targeting Python 3.11+.
- Core scientific dependencies (`numpy`, `pandas`, `PyYAML`, `pytest`).
- YAML-driven simulator configuration (`configs/simulator.yaml`).
- Placeholder interfaces for the factory simulator (`causaltwin.engine.simulator`) and Milestone 1 verification (`scripts/verify_m1.py`).
- Test discovery and baseline configuration tests (`tests/test_simulator.py`).

The full causal data generation and simulation logic is intentionally deferred to subsequent steps.

## Project Structure

```text
CausalTwin/
├── src/
│   └── causaltwin/
│       ├── __init__.py
│       └── engine/
│           ├── __init__.py
│           └── simulator.py
├── scripts/
│   └── verify_m1.py
├── tests/
│   └── test_simulator.py
├── configs/
│   └── simulator.yaml
├── datasets/
├── results/
├── pyproject.toml
└── README.md
```

## Setup & Verification

Install the package in editable mode with development dependencies:

```bash
pip install -e ".[dev]"
```

Run the test suite:

```bash
pytest
```

Run the Milestone 1 verification script:

```bash
python scripts/verify_m1.py
```
