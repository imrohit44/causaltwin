import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / 'src'))
import json
import numpy as np
import pandas as pd
from causaltwin.engine.simulator import FactorySimulator, SimulatorConfig
from causaltwin.engine.ground_truth import GroundTruthSpec
from causaltwin.discovery import CausalDiscoveryEngine, DiscoveryConfig
from causaltwin.evaluation.effect_evaluation import (
    InterventionEvalSpec, InterventionIdentifier, CausalEffectEstimator, EffectEstimatorConfig,
)
from causaltwin.scm import SCMBuilder

sim_config = SimulatorConfig.from_yaml(
    PROJECT_ROOT / 'src' / 'causaltwin' / 'configs' / 'simulator.yaml'
)
shift_t = sim_config.regime_shift_timestep
sim = FactorySimulator(sim_config, seed=42)
obs = sim.run()
gt_spec = GroundTruthSpec.from_config(sim_config)
print('True causal graph:')
for node, parents in gt_spec.causal_graph.items():
    print(f'  {node} <- {parents}')
pre = obs.iloc[:shift_t]
post = obs.iloc[shift_t:]

# Discovery
engine = CausalDiscoveryEngine(DiscoveryConfig(algorithm='fci', ci_test='kci', max_samples=400, seed=100))
report_pre = engine.discover(pre, regime_label='pre_shift')
report_post = engine.discover(post, regime_label='post_shift')
print('Pre-shift FCI/KCI edges:', [(e.source, e.target, e.notation) for e in report_pre.edges])
print('Post-shift FCI/KCI edges:', [(e.source, e.target, e.notation) for e in report_post.edges])

engine_pc = CausalDiscoveryEngine(DiscoveryConfig(algorithm='pc', ci_test='fisherz', max_samples=400, seed=100))
report_pre_pc = engine_pc.discover(pre, regime_label='pre_shift')
report_post_pc = engine_pc.discover(post, regime_label='post_shift')
print('Pre-shift PC/Fisher-Z edges:', [(e.source, e.target, e.notation) for e in report_pre_pc.edges])
print('Post-shift PC/Fisher-Z edges:', [(e.source, e.target, e.notation) for e in report_post_pc.edges])

# Identification
spec = InterventionEvalSpec('machine_load_setpoint', 0.25, 'temperature')
print(f'Intervention: {spec.treatment} -> {spec.outcome} at {spec.target_value}')

report = report_post_pc
scm_builder = SCMBuilder()
scm = scm_builder.fit(post, report)
identifier = InterventionIdentifier()
id_result = identifier.identify(scm, report, spec.treatment, spec.outcome, effect_type='total')
print(f'Identification: status={id_result.status}, rigour={id_result.rigour}')
print(f'  Possibly directed path: {id_result.possibly_directed_path_exists}')
print(f'  Adjustment set: {id_result.adjustment_set}')
print(f'  Reasoning: {" ; ".join(id_result.reasoning)}')

# Estimation
if id_result.status == 'IDENTIFIED' and id_result.rigour == 'FORMAL':
    print('Attempting estimation...')
    estimator = CausalEffectEstimator(EffectEstimatorConfig())
    try:
        estimate = estimator.estimate(post, id_result, scm,
            target_value=spec.target_value, baseline_value=None,
            single_regime_confirmed=True, temporal_continuity_confirmed=True,
            discovery_report=report)
        print(f'Estimation status: {estimate.status}')
        if estimate.status == 'ESTIMATED' and estimate.estimated_effect is not None:
            print(f'Estimated effect: {estimate.estimated_effect}')
            print(f'CI: [{estimate.ci_lower}, {estimate.ci_upper}]')
            t_obs = sim.run_paired(n_samples=5000, interventions={'machine_load_setpoint': 0.25}, seed=42)
            b_obs = sim.run_paired(n_samples=5000, interventions={'machine_load_setpoint': 0.10}, seed=43)
            oracle = float(t_obs['temperature'].mean()) - float(b_obs['temperature'].mean())
            print(f'Oracle contrast: {oracle:.4f}')
            print(f'Absolute error: {abs(estimate.estimated_effect - oracle):.4f}')
        else:
            print(f'Reasoning: {" ; ".join(estimate.reasoning)}')
    except Exception as e:
        print(f'Estimation error: {e}')
else:
    print(f'Identification blocked: status={id_result.status}')

print('DONE')
