import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import ts from 'typescript';

const source = await readFile(new URL('../src/workflowPrediction.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, {
  compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.ESNext },
}).outputText;
const workflow = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

function investigation(overrides = {}) {
  return {
    investigation_id: 'inv_persisted', revision: 3, problem_statement: 'Investigate failures',
    dataset_id: 'ds1', dataset_fingerprint: 'd'.repeat(64), specification_id: 'spec1',
    specification_version: '1', confirmed_objective: 'Reduce failures', confirmed_outcome_variable: 'failure',
    variable_mappings: [
      { source_column: 'failure_flag', variable_id: 'failure', status: 'CONFIRMED' },
      { source_column: 'coolant', variable_id: 'coolant_flow', status: 'CONFIRMED' },
      { source_column: 'temperature', variable_id: 'temperature', status: 'SUGGESTED' },
    ],
    selected_graph: { kind: 'OBSERVATIONAL_DISCOVERY', report_id: 'discovery1' },
    ...overrides,
  };
}

function observationalRun(status = 'SIMULATED', graphFingerprint = 'a'.repeat(64)) {
  const report = {
    status, treatment: 'coolant_flow', outcome: 'failure', baseline_value: 2, target_value: 3,
    reasons: status === 'SIMULATED' ? [] : ['Not enough support'],
    baseline_outcome: status === 'SIMULATED' ? { mean: 0.4 } : null,
    intervention_outcome: status === 'SIMULATED' ? { mean: 0.3 } : null,
    estimated_difference: status === 'SIMULATED' ? -0.1 : null,
    paired_difference_distribution: null, uncertainty: null, mechanisms: [], graph_provenance: {},
    identification: null, support_gate: null, simulation_metadata: null, assumptions: [], limitations: [],
    actual_intervention_executed: false,
  };
  return { kind: 'OBSERVATIONAL_SIMULATION', run: {
    run_id: 'obs_run1', prediction_kind: 'OBSERVATIONAL_MODEL_SIMULATION', graph_origin: 'OBSERVATIONAL_DISCOVERY',
    investigation_id: 'inv_persisted', investigation_revision: 3, dataset_id: 'ds1', dataset_fingerprint: 'd'.repeat(64),
    specification_id: 'spec1', specification_version: '1', discovery_report_id: 'discovery1', graph_snapshot_id: null,
    graph_fingerprint: graphFingerprint, graph_fingerprint_status: graphFingerprint ? 'AVAILABLE' : 'UNAVAILABLE_LEGACY',
    status, created_at: '2026-12-06T10:00:00Z', report, report_fingerprint: 'f'.repeat(64),
  } };
}

function engineerRun(status = 'CONDITIONALLY_PREDICTED') {
  const report = {
    status,
    provenance: { dataset_id: 'ds1', dataset_fingerprint: 'd'.repeat(64), specification_id: 'spec1',
      specification_version: '1', engineer_graph_id: 'eg1', engineer_graph_version: '1',
      engineer_graph_fingerprint: 'b'.repeat(64), graph_origin: 'ENGINEER_DECLARED' },
    treatment: 'coolant_flow', outcome: 'failure', baseline_value: 2, target_value: 3,
    row_window: null, row_count: null, mechanism_diagnostics: [], intervention_assigned_nodes: ['coolant_flow'],
    regime_diagnostic: null, baseline_outcome: status === 'CONDITIONALLY_PREDICTED' ? { mean: 0.4 } : null,
    target_outcome: status === 'CONDITIONALLY_PREDICTED' ? { mean: 0.3 } : null,
    paired_difference: status === 'CONDITIONALLY_PREDICTED' ? -0.1 : null,
    evidence_classification: 'conditional_prediction', actual_intervention_executed: false,
    uncertainty: { parameter_uncertainty_quantified: false, graph_uncertainty_quantified: false,
      residual_spread_is_confidence_interval: false }, reasons: [], engineer_assumptions: [], model_assumptions: [], limitations: [],
  };
  return { kind: 'ENGINEER_DECLARED_CONDITIONAL', run: {
    run_id: 'conditional_run1', investigation_id: 'inv_persisted', investigation_revision: 3,
    dataset_id: 'ds1', dataset_fingerprint: 'd'.repeat(64), specification_id: 'spec1', specification_version: '1',
    graph_id: 'eg1', graph_version: '1', graph_fingerprint: 'b'.repeat(64), graph_origin: 'ENGINEER_DECLARED',
    treatment: 'coolant_flow', outcome: 'failure', baseline_value: 2, target_value: 3,
    created_at: '2026-12-06T10:00:00Z', report_fingerprint: 'c'.repeat(64), report,
  } };
}

test('prediction stays disabled until graph, confirmed objective/outcome, and usable confirmed mappings exist', () => {
  const ready = workflow.predictionReadiness(investigation());
  assert.equal(ready.ready, true);
  assert.deepEqual(ready.treatmentOptions, ['coolant_flow']);
  assert.equal(workflow.predictionReadiness(investigation({ selected_graph: null })).ready, false);
  assert.equal(workflow.predictionReadiness(investigation({ confirmed_objective: null })).ready, false);
  assert.equal(workflow.predictionReadiness(investigation({ confirmed_outcome_variable: null })).ready, false);
  assert.equal(workflow.predictionReadiness(investigation({ variable_mappings: [] })).ready, false);
});

test('prediction readiness continues to accept both separately discriminated graph origins', () => {
  for (const selected_graph of [
    { kind: 'OBSERVATIONAL_DISCOVERY', report_id: 'report1', snapshot_id: 'snapshot1' },
    { kind: 'ENGINEER_DECLARED', graph_id: 'engineer1', graph_version: '1', graph_fingerprint: 'a'.repeat(64) },
  ]) {
    assert.equal(workflow.predictionReadiness(investigation({ selected_graph })).ready, true);
  }
});

test('observational native statuses and null outputs remain observational', () => {
  for (const status of ['SIMULATED', 'ABSTAINED', 'UNSUPPORTED']) {
    const run = observationalRun(status);
    assert.equal(workflow.isNativeRunEnvelope(run, 'inv_persisted'), true);
    const view = workflow.predictionReportView(run);
    assert.equal(view.status, status);
    assert.equal(view.graphOrigin, 'OBSERVATIONAL_DISCOVERY');
    assert.equal(view.kindLabel, 'Observational model-based simulation');
    if (status !== 'SIMULATED') {
      assert.equal(view.baseline, null);
      assert.equal(view.target, null);
      assert.equal(view.difference, null);
      assert.deepEqual(view.reasons, ['Not enough support']);
    }
  }
});

test('engineer-declared statuses and report fields are not translated to observational statuses', () => {
  for (const status of ['CONDITIONALLY_PREDICTED', 'ABSTAINED', 'UNSUPPORTED']) {
    const run = engineerRun(status);
    assert.equal(workflow.isNativeRunEnvelope(run, 'inv_persisted'), true);
    const view = workflow.predictionReportView(run);
    assert.equal(view.status, status);
    assert.equal(view.graphOrigin, 'ENGINEER_DECLARED');
    assert.equal(view.kindLabel, 'Engineer-declared conditional prediction');
    if (status !== 'CONDITIONALLY_PREDICTED') assert.equal(view.baseline, null);
  }
});

test('legacy observational graph fingerprints are explicitly unavailable, not recomputed', () => {
  const legacy = observationalRun('ABSTAINED', null);
  assert.equal(workflow.isNativeRunEnvelope(legacy, 'inv_persisted'), true);
  const view = workflow.predictionReportView(legacy);
  assert.equal(view.graphFingerprint, null);
  assert.equal(view.graphFingerprintStatus, 'UNAVAILABLE_LEGACY');
});

test('run summaries preserve native measurements and render missing values as unavailable', () => {
  assert.equal(workflow.runOutcomeSummary(observationalRun('SIMULATED')), 'Baseline {"mean":0.4} · target {"mean":0.3} · difference -0.1');
  assert.equal(workflow.runOutcomeSummary(observationalRun('ABSTAINED')), 'Outcome summary unavailable');
  assert.match(workflow.runOutcomeSummary(engineerRun('CONDITIONALLY_PREDICTED')), /difference -0.1/);
  assert.equal(workflow.runOutcomeSummary(engineerRun('UNSUPPORTED')), 'Outcome summary unavailable');
});

test('run history distinguishes linked events from runs that need reconciliation', () => {
  const obs = observationalRun();
  const event = { event_type: 'OBSERVATIONAL_SIMULATION_RUN_RECORDED', payload: { run_id: 'obs_run1' } };
  assert.equal(workflow.runHasHistoryEvent(obs, [event]), true);
  assert.equal(workflow.runHasHistoryEvent(obs, []), false);
  assert.equal(workflow.runHasHistoryEvent(engineerRun(), [event]), false);
});

test('detail ownership guard rejects run data belonging to another persisted investigation', () => {
  assert.equal(workflow.isNativeRunEnvelope(observationalRun(), 'inv_persisted'), true);
  assert.equal(workflow.isNativeRunEnvelope(observationalRun(), 'inv_other'), false);
});

test('prediction history loading, empty, ready and error states are explicit', () => {
  assert.equal(workflow.predictionHistoryState(true, '', []), 'LOADING');
  assert.equal(workflow.predictionHistoryState(false, '', []), 'EMPTY');
  assert.equal(workflow.predictionHistoryState(false, '', [observationalRun()]), 'READY');
  assert.equal(workflow.predictionHistoryState(false, 'offline', []), 'ERROR');
  assert.match(workflow.predictionErrorText(Object.assign(new Error('stale lineage'), { status: 409 })), /HTTP 409: stale lineage/);
  assert.match(workflow.predictionErrorText(new TypeError('fetch failed')), /Could not reach the CausalTwin API/);
});

test('prediction submission gate prevents a second request while the first is pending', async () => {
  const gate = workflow.createPredictionSubmissionGate();
  let release;
  let requestCount = 0;
  const first = gate(async () => {
    requestCount += 1;
    await new Promise(resolve => { release = resolve; });
  });
  const duplicate = await gate(async () => { requestCount += 1; });
  assert.equal(duplicate, false);
  assert.equal(requestCount, 1);
  release();
  assert.equal(await first, true);
});
