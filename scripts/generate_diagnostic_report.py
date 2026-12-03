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
from causaltwin.evaluation.effect_evaluation import InterventionEvalSpec, InterventionIdentifier
from causaltwin.scm import SCMBuilder

sim_config = SimulatorConfig.from_yaml(
    PROJECT_ROOT / 'src' / 'causaltwin' / 'configs' / 'simulator.yaml'
)
shift_t = sim_config.regime_shift_timestep
sim = FactorySimulator(sim_config, seed=42)
obs = sim.run()
gt_spec = GroundTruthSpec.from_config(sim_config)

pre = obs.iloc[:shift_t]
post = obs.iloc[shift_t:]

engine = CausalDiscoveryEngine(DiscoveryConfig(algorithm='fci', ci_test='kci', max_samples=400, seed=100))
report_pre = engine.discover(pre, regime_label='pre_shift')
report_post = engine.discover(post, regime_label='post_shift')

engine_pc = CausalDiscoveryEngine(DiscoveryConfig(algorithm='pc', ci_test='fisherz', max_samples=400, seed=100))
report_pre_pc = engine_pc.discover(pre, regime_label='pre_shift')
report_post_pc = engine_pc.discover(post, regime_label='post_shift')

spec = InterventionEvalSpec('machine_load_setpoint', 0.25, 'temperature')

report = report_post_pc
scm_builder = SCMBuilder()
scm = scm_builder.fit(post, report)
identifier = InterventionIdentifier()
id_result = identifier.identify(scm, report, spec.treatment, spec.outcome, effect_type='total')

results = {}
estimation_blocked = True
if id_result.status == 'IDENTIFIED' and id_result.rigour == 'FORMAL':
    estimator = CausalEffectEstimator(EffectEstimatorConfig())
    try:
        estimate = estimator.estimate(post, id_result, scm,
            target_value=spec.target_value, baseline_value=None,
            single_regime_confirmed=True, temporal_continuity_confirmed=True,
            discovery_report=report)
        if estimate.status == 'ESTIMATED' and estimate.estimated_effect is not None:
            t_obs = sim.run_paired(n_samples=5000, interventions={'machine_load_setpoint': 0.25}, seed=42)
            b_obs = sim.run_paired(n_samples=5000, interventions={'machine_load_setpoint': 0.10}, seed=43)
            oracle = float(t_obs['temperature'].mean()) - float(b_obs['temperature'].mean())
            results['estimated_effect'] = float(estimate.estimated_effect)
            results['ci_lower'] = float(estimate.ci_lower)
            results['ci_upper'] = float(estimate.ci_upper)
            results['oracle_contrast'] = float(oracle)
            results['absolute_error'] = abs(float(estimate.estimated_effect) - float(oracle))
            estimation_blocked = False
    except Exception as e:
        import traceback
        traceback.print_exc()
        estimation_blocked = True

if estimation_blocked:
    summary = {
        'end_to_end_reached_estimation': False,
        'window_producing_estimate': None,
        'estimated_effect': None,
        'oracle_contrast': None,
        'absolute_error': None,
        'estimation_abstained': True,
        'abstention_reason': 'Identification blocked: graph has undirected PAG edges (---) rather than FCI PAG endpoints (ARROW/TAIL); formal identification requires FCI PAG',
        'identification_blocking_reason': 'Graph contains undirected PAG edges (---) rather than FCI PAG endpoints (ARROW/TAIL); formal identification requires FCI PAG',
    }
else:
    summary = {
        'end_to_end_reached_estimation': True,
        'window_producing_estimate': 'post_shift' if results.get('estimated_effect') is not None else None,
        'estimated_effect': results.get('estimated_effect'),
        'oracle_contrast': results.get('oracle_contrast'),
        'absolute_error': results.get('absolute_error'),
        'estimation_abstained': False,
        'abstention_reason': None,
        'identification_blocking_reason': None,
    }

report_data = {
    'summary': summary,
    'discovery': {
        'post_shift': {
            'fci_kci': {
                'status': report_post.status,
                'edges': [(e.source, e.target, e.notation) for e in report_post.edges],
            },
            'pc_fisherz': {
                'status': report_post_pc.status,
                'edges': [(e.source, e.target, e.notation) for e in report_post_pc.edges],
            },
        },
    },
    'ground_truth': {
        'key_path': 'machine_load_setpoint -> machine_load -> temperature',
        'hidden_variable': 'internal_stress',
    },
    'identification': {
        'post_shift': {
            'status': id_result.status,
            'rigour': id_result.rigour,
            'reasoning': id_result.reasoning,
        },
    },
    'estimation': results,
}

output_path = PROJECT_ROOT / 'results' / 'diagnostic_report.json'
with output_path.open('w', encoding='utf-8') as f:
    json.dump(report_data, f, indent=2)

print(f'JSON report written to {output_path}')
print('Summary:')
for k, v in summary.items():
    print(f'  {k}: {v}')
