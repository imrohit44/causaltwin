# CausalTwin

**CausalTwin** is an industrial causal intelligence engine built for the SpectoV hackathon. It models factory equipment dynamics, sensor observations, operational events, regime shifts (coolant pump degradation), `do()` causal interventions, and equipment failure mechanisms under a structured causal framework.

## Capabilities

- **Structural Causal Factory Simulator** (`causaltwin.engine.simulator.FactorySimulator`): Generates seeded industrial telemetry (`machine_load_setpoint`, `machine_load`, `coolant_setpoint`, `coolant_flow`, `temperature`, `vibration`, `pressure`, `failure`) with configurable noise, operating bounds, and latent mechanical stress (`internal_stress`).
- **Causal Interventions (`do()`)**: Supports replacing structural equations for actionable controls (`machine_load_setpoint`, `coolant_setpoint`), propagating downstream effects, and comparing paired baseline vs. intervention outcomes across repeated runs (`compare_interventions`).
- **Operational Event Log & Regime Shift**: Produces timestamped events (`shift_change`, `scheduled_maintenance`, `coolant_setpoint_adjustment`, `coolant_pump_degradation`) and models structural coolant degradation at `regime_shift_timestep`.
- **Telemetry Data-Quality Monitoring** (`causaltwin.monitoring.TelemetryQualityMonitor`): Deterministic, read-only quality checks for incoming telemetry (schema, timestamp continuity, missing/non-finite values, operating bounds, binary failure integrity, and constant/stale sensor warnings) returning a structured `DataQualityReport`.
- **Statistical Regime Monitoring** (`causaltwin.monitoring.RegimeMonitor`): Compares explicit reference and current telemetry windows for univariate distribution shifts (mean, standard deviation, two-sample KS shape statistic) and pairwise Pearson correlation changes, returning a structured `RegimeReport`.
- **Causal Discovery Engine** (`causaltwin.discovery.CausalDiscoveryEngine`): Estimates an uncertainty-aware Partial Ancestral Graph (PAG) from observable telemetry using FCI with KCI (and an optional PC + Fisher-Z continuous-only baseline).
- **Partial SCM Representation** (`causaltwin.scm.SCMBuilder`): Translates a `DiscoveryReport` PAG and observable telemetry into a deeply immutable `PartialSCM` preserving ancestral vs. ambiguous/confounded relationships, dataset SHA-256 provenance, and strictly non-causal observational summaries (`causal_claim=False`).
- **Offline Causal Evaluation Harness** (`causaltwin.evaluation`, `scripts/benchmark_discovery.py`): Evaluates discovery reports and `PartialSCM` ambiguity preservation offline against the simulator's latent-projected ground-truth graph across separate pre-shift and post-shift windows.

## Boundary Between Simulation, Observation, and Evaluation

CausalTwin enforces strict separation between what the simulator knows and what downstream discovery/monitoring sees:

1. **Simulation (`causaltwin.engine.simulator.FactorySimulator`)**:
   Owns the structural causal model (SCM), latent mechanical stress (`internal_stress`), regime shifts, and stochastic noise generation.
2. **Observation (`FactorySimulator.run()`)**:
   Returns a plain `pd.DataFrame` containing **only** the 8 measurable industrial variables (`machine_load_setpoint`, `machine_load`, `coolant_setpoint`, `coolant_flow`, `temperature`, `vibration`, `pressure`, `failure`) with empty `attrs`. Hidden variables, true causal edges, coefficients, and intervention effects are never exposed in observable data.
3. **Evaluation (`causaltwin.engine.ground_truth.SimulatorGroundTruth`)**:
   Accessible only via `FactorySimulator.get_ground_truth()` for benchmarking and evaluation. Holds `GroundTruthSpec` (true causal graph, structural equations, coefficients, hidden-variable definitions, failure mechanism, regime parameters, variable types/units, and actionable vs. non-actionable metadata) alongside the latent per-timestep state.

## Operational Event Log & Regime-Shift Design

- **Shared Timestamp Convention**: Both the observable DataFrame (`obs.index`, named `"timestamp"`) and the event log (`events["timestamp"]`) use integer step indices `0 .. n_samples - 1`.
- **Event Log Schema** (`FactorySimulator.get_event_log()`): Separate `pd.DataFrame` with columns:
  - `timestamp` (`int`): step index aligned with observable telemetry.
  - `event_type` (`str`): one of `shift_change`, `scheduled_maintenance`, `coolant_setpoint_adjustment`, `coolant_pump_degradation`.
  - `metadata` (`dict`): event-specific operational details (e.g., `shift_name`, `previous_setpoint`/`new_setpoint`/`delta`, `maintenance_type`).
- **Regime Shift**: At `regime_shift_timestep`, a `coolant_pump_degradation` event is emitted and the structural coefficient governing `coolant_flow -> temperature` shifts from `coolant_coefficients.initial` (`0.85`) to `coolant_coefficients.degraded` (`0.45`). Separate parameter sets for `initial` and `degraded` regimes are stored in `GroundTruthSpec.regime_parameters`, and the `regime` label is exposed only via `SimulatorGroundTruth`.

## Causal Discovery Design (`causaltwin.discovery`)

- **Why FCI and PAGs**: Industrial telemetry may involve unobserved variables (such as latent mechanical stress) and finite-sample ambiguity. Fast Causal Inference (FCI) with the Kernel-based Conditional Independence (KCI) test avoids assuming causal sufficiency and outputs a Partial Ancestral Graph (PAG) instead of forcing an unidentifiable directed DAG.
- **Homogeneous Regime Windows Required**: Discovery must be run separately on single-regime windows (e.g., segmented via `RegimeMonitor`). Mixing pre-shift and post-shift regimes violates stationarity and distorts conditional independence tests.
- **Endpoint Symbols**:
  - `A --> B` (`TAIL` at `A`, `ARROW` at `B`): `A` is a causal ancestor of `B` under the algorithm's assumptions (not necessarily a direct physical mechanism).
  - `A o-> B` (`CIRCLE` at `A`, `ARROW` at `B`): `A` may be an ancestor of `B` or share a latent confounder; `B` is not an ancestor of `A`.
  - `A o-o B` (`CIRCLE` at both): orientation is unidentifiable from the data alone.
  - `A <-> B` (`ARROW` at both): suggests latent confounding between `A` and `B`.
- **Invocation**:

```python
from causaltwin.discovery import CausalDiscoveryEngine, DiscoveryConfig

engine = CausalDiscoveryEngine(
    DiscoveryConfig(algorithm="fci", ci_test="kci", max_samples=400, seed=42)
)
report = engine.discover(telemetry_df, regime_label="pre_shift")
```

- **What Discovery Cannot Establish**: Discovered PAG edges are statistical estimates under finite-sample, single-regime, and kernel-encoding assumptions (including numeric `0/1` encoding of binary `failure` and potential within-plateau autocorrelation in `coolant_setpoint`). They do not constitute a verified physical causal graph.

## Project Structure

```text
CausalTwin/
├── src/
│   └── causaltwin/
│       ├── __init__.py
│       ├── discovery/
│       │   ├── __init__.py
│       │   ├── config.py
│       │   ├── engine.py
│       │   └── models.py
│       ├── engine/
│       │   ├── __init__.py
│       │   ├── ground_truth.py
│       │   └── simulator.py
│       ├── evaluation/
│       │   ├── __init__.py
│       │   └── benchmark.py
│       ├── monitoring/
│           ├── __init__.py
│           ├── data_quality.py
│           └── regime_monitor.py
│       └── scm/
│           ├── __init__.py
│           ├── builder.py
│           └── models.py
├── scripts/
│   ├── benchmark_discovery.py
│   └── verify_m1.py
├── tests/
│   ├── test_data_quality.py
│   ├── test_discovery.py
│   ├── test_evaluation_harness.py
│   ├── test_regime_monitor.py
│   ├── test_scm.py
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

Run the simulator verification and statistical audit script:

```bash
python scripts/verify_m1.py
```

Run the offline causal discovery benchmark:

```bash
python scripts/benchmark_discovery.py --repeats 3 --samples 400
```

## Offline Evaluation Benchmark (`causaltwin.evaluation`)

- **Latent-Projection Ground Truth**: Marginalizes hidden `internal_stress` out of `GroundTruthSpec.causal_graph`, yielding 9 directed edges over the 8 observable variables (and 6 over the 7 continuous variables for the PC/Fisher-Z track, scored separately).
- **Metrics**: Reports direct-edge skeleton precision/recall/F1, PAG endpoint compatibility (treating `o->` and `o-o` as valid unresolved ambiguity rather than orientation errors), false definite ancestral claims (using transitive reachability), pairwise skeleton Jaccard stability per `(regime, algorithm, config)` group, and `PartialSCM` ambiguity-preservation checks.
- **Limitations**: Synthetic data, finite-sample instability, strong collinearity among load/vibration/pressure, rare binary `failure` events, and piecewise-constant `coolant_setpoint` plateaus (uniform random subsampling does not establish IID observations).
