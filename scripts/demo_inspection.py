import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))

# Quick inspection of the key components
from causaltwin.engine.simulator import FactorySimulator, SimulatorConfig
from causaltwin.engine.ground_truth import GroundTruthSpec
from causaltwin.discovery import CausalDiscoveryEngine, DiscoveryConfig
from causaltwin.evaluation.benchmark import run_regime_evaluation
import numpy as np
import json

# Load config
sim_config = SimulatorConfig.from_yaml(
    PROJECT_ROOT / 'src' / 'causaltwin' / 'configs' / 'simulator.yaml'
)
print('=== Config ===')
print(f'n_observations: {sim_config.n_observations}')
print(f'regime_shift_timestep: {sim_config.regime_shift_timestep}')

# Run simulator with specific seed for determinism
sim = FactorySimulator(sim_config, seed=42)
obs = sim.run()

# Check ground truth graph
gt_spec = GroundTruthSpec.from_config(sim_config)
print('\n=== True causal graph ===')
for node, parents in gt_spec.causal_graph.items():
    print(f'  {node} <- {parents}')

# Now test the discovery pipeline
from causaltwin.discovery import CONTINUOUS_DISCOVERY_COLUMNS, DISCOVERY_COLUMNS
print(f'\n=== Discovery columns ==={DISCOVERY_COLUMNS}')
print(f'Continuous only: {CONTINUOUS_DISCOVERY_COLUMNS}')

# Run FCI/KCI discovery on pre-shift window
shift_t = sim_config.regime_shift_timestep
pre = obs.iloc[:shift_t]
post = obs.iloc[shift_t:]

engine = CausalDiscoveryEngine(DiscoveryConfig(algorithm='fci', ci_test='kci', max_samples=400, seed=100))
report_pre = engine.discover(pre, regime_label='pre_shift')
print(f'\n=== Pre-shift discovery ===')
print(f'Status: {report_pre.status}')
print(f'Variables: {report_pre.variables}')
print(f'n_rows_used: {report_pre.n_rows_used}')
print(f'Edges: {[(e.source, e.target, e.notation) for e in report_pre.edges]}')

engine2 = CausalDiscoveryEngine(DiscoveryConfig(algorithm='fci', ci_test='kci', max_samples=400, seed=100))
report_post = engine2.discover(post, regime_label='post_shift')
print(f'\n=== Post-shift discovery ===')
print(f'Status: {report_post.status}')
print(f'Variables: {report_post.variables}')
print(f'n_rows_used: {report_post.n_rows_used}')
print(f'Edges: {[(e.source, e.target, e.notation) for e in report_post.edges]}')

# Now try the regime evaluation
print(f'\n=== Running regime evaluation ===')
results = run_regime_evaluation(
    sim_config,
    simulation_seeds=(42,),
    sample_cap=400,
    base_discovery_seed=100,
)
print(json.dumps(results, indent=2, default=lambda x: x))

