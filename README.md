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

## Boundary Between Simulation, Observation, and Evaluation

CausalTwin enforces strict separation between what the simulator knows and what downstream discovery/monitoring sees:

1. **Simulation (`causaltwin.engine.simulator.FactorySimulator`)**:
   Owns the structural causal model (SCM), latent mechanical stress (`internal_stress`), regime shifts, and stochastic noise generation.
2. **Observation (`FactorySimulator.run()`)**:
   Returns a plain `pd.DataFrame` containing **only** the 8 measurable industrial variables (`machine_load_setpoint`, `machine_load`, `coolant_setpoint`, `coolant_flow`, `temperature`, `vibration`, `pressure`, `failure`) with empty `attrs`. Hidden variables, true causal edges, coefficients, and intervention effects are never exposed in observable data.
3. **Evaluation (`causaltwin.engine.ground_truth.SimulatorGroundTruth`)**:
   Accessible only via `FactorySimulator.get_ground_truth()` for benchmarking and evaluation. Holds `GroundTruthSpec` (true causal graph, structural equations, coefficients, hidden-variable definitions, failure mechanism, regime parameters, variable types/units, and actionable vs. non-actionable metadata) alongside the latent per-timestep state.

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
