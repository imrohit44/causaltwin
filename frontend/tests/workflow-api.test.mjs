import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import ts from 'typescript';

const source = await readFile(new URL('../src/api/workflow.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, {
  compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.ESNext },
}).outputText;
const api = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);
const response = (payload, status = 200) => new Response(JSON.stringify(payload), {
  status, headers: { 'Content-Type': 'application/json' },
});

async function withFetch(handler, run) {
  const original = globalThis.fetch;
  globalThis.fetch = handler;
  try { await run(); } finally { globalThis.fetch = original; }
}

test('every workflow method uses its backend path, HTTP method, and JSON request body', async () => {
  const calls = [];
  const inv = 'inv /1';
  const methods = [
    ['createWorkflowInvestigation', [ { dataset_id: 'ds1', problem_statement: 'overheating', assumptions: ['review'], actor: 'engineer' } ], '/api/workflow-investigations', 'POST', { dataset_id: 'ds1', problem_statement: 'overheating', assumptions: ['review'], actor: 'engineer' }],
    ['getWorkflowInvestigation', [inv], '/api/workflow-investigations/inv%20%2F1', 'GET'],
    ['getWorkflowInvestigationEvents', [inv], '/api/workflow-investigations/inv%20%2F1/events', 'GET'],
    ['suggestWorkflowObjective', [inv, { objective: 'reduce failures', actor: 'engineer' }], '/api/workflow-investigations/inv%20%2F1/objective-suggestions', 'POST', { objective: 'reduce failures', actor: 'engineer' }],
    ['confirmWorkflowObjective', [inv, { objective: 'reduce failures', suggestion_event_id: 'event1', confirmed_at: '2026-12-05T10:00:00+05:30', actor: 'engineer' }], '/api/workflow-investigations/inv%20%2F1/objective-confirmations', 'POST', { objective: 'reduce failures', suggestion_event_id: 'event1', confirmed_at: '2026-12-05T10:00:00+05:30', actor: 'engineer' }],
    ['suggestWorkflowOutcome', [inv, { outcome_variable: 'failure', actor: 'engineer' }], '/api/workflow-investigations/inv%20%2F1/outcome-suggestions', 'POST', { outcome_variable: 'failure', actor: 'engineer' }],
    ['confirmWorkflowOutcome', [inv, { outcome_variable: 'failure', suggestion_event_id: 'event2', confirmed_at: '2026-12-05T10:00:00Z' }], '/api/workflow-investigations/inv%20%2F1/outcome-confirmations', 'POST', { outcome_variable: 'failure', suggestion_event_id: 'event2', confirmed_at: '2026-12-05T10:00:00Z' }],
    ['suggestWorkflowVariableMapping', [inv, { source_column: 'temp_c', variable_id: 'temperature' }], '/api/workflow-investigations/inv%20%2F1/variable-mapping-suggestions', 'POST', { source_column: 'temp_c', variable_id: 'temperature' }],
    ['confirmWorkflowVariableMapping', [inv, { source_column: 'temp_c', variable_id: 'temperature', suggestion_event_id: 'event3', confirmed_at: '2026-12-05T10:00:00Z' }], '/api/workflow-investigations/inv%20%2F1/variable-mapping-confirmations', 'POST', { source_column: 'temp_c', variable_id: 'temperature', suggestion_event_id: 'event3', confirmed_at: '2026-12-05T10:00:00Z' }],
    ['attachWorkflowGraph', [inv, { actor: 'user', reference: { kind: 'OBSERVATIONAL_DISCOVERY', report_id: 'discovery1', snapshot_id: 'snapshot1' } }], '/api/workflow-investigations/inv%20%2F1/graph', 'PUT', { actor: 'user', reference: { kind: 'OBSERVATIONAL_DISCOVERY', report_id: 'discovery1', snapshot_id: 'snapshot1' } }],
    ['attachWorkflowGraph', [inv, { actor: 'user', reference: { kind: 'ENGINEER_DECLARED', graph_id: 'engineer1' } }], '/api/workflow-investigations/inv%20%2F1/graph', 'PUT', { actor: 'user', reference: { kind: 'ENGINEER_DECLARED', graph_id: 'engineer1' } }],
    ['registerWorkflowEngineerGraph', ['ds1', { graph_id: 'engineer1', graph_version: 'v1', variable_ids: ['load', 'failure'], edges: [{ source: 'load', target: 'failure' }], author: 'Engineering', source: 'review-1', declared_at: '2026-12-06T10:00:00Z', assumptions: ['Reviewed engineering hypothesis'] }], '/api/datasets/ds1/engineer-graphs', 'POST', { graph_id: 'engineer1', graph_version: 'v1', variable_ids: ['load', 'failure'], edges: [{ source: 'load', target: 'failure' }], author: 'Engineering', source: 'review-1', declared_at: '2026-12-06T10:00:00Z', assumptions: ['Reviewed engineering hypothesis'] }],
    ['createWorkflowPredictionRun', [inv, { treatment: 'coolant', outcome: 'failure', baseline_value: 30, target_value: 25, single_regime_confirmed: true, temporal_continuity_confirmed: false }], '/api/workflow-investigations/inv%20%2F1/prediction-runs', 'POST', { treatment: 'coolant', outcome: 'failure', baseline_value: 30, target_value: 25, single_regime_confirmed: true, temporal_continuity_confirmed: false }],
    ['listWorkflowPredictionRuns', [inv], '/api/workflow-investigations/inv%20%2F1/prediction-runs', 'GET'],
    ['getWorkflowPredictionRun', [inv, 'run /1'], '/api/workflow-investigations/inv%20%2F1/prediction-runs/run%20%2F1', 'GET'],
    ['reconcileWorkflowPredictionRun', [inv, 'run1', { actor: 'engineer' }], '/api/workflow-investigations/inv%20%2F1/prediction-runs/run1/reconcile', 'POST', { actor: 'engineer' }],
  ];

  await withFetch(async (url, init = {}) => {
    calls.push({ url, init });
    return response({ ok: true });
  }, async () => {
    for (const [name, args, path, method, body] of methods) {
      await api[name](...args);
      const call = calls.at(-1);
      assert.equal(call.url, path, `${name} path`);
      assert.equal(call.init.method ?? 'GET', method, `${name} method`);
      if (body !== undefined) assert.deepEqual(JSON.parse(call.init.body), body, `${name} body`);
      else assert.equal(call.init.body, undefined, `${name} body`);
    }
  });
  assert.equal(calls.length, methods.length);
});

test('prediction run preserves each provider status and complete report payload', async () => {
  const statuses = ['CONDITIONALLY_PREDICTED', 'ABSTAINED', 'UNSUPPORTED'];
  for (const status of statuses) {
    const report = {
      status,
      provenance: { graph_origin: 'ENGINEER_DECLARED' },
      treatment: 'control', outcome: 'failure',
      baseline_outcome: status === 'CONDITIONALLY_PREDICTED' ? { mean: 0.2 } : null,
      target_outcome: status === 'CONDITIONALLY_PREDICTED' ? { mean: 0.1 } : null,
      paired_difference: status === 'CONDITIONALLY_PREDICTED' ? -0.1 : null,
      mechanism_diagnostics: [{ variable: 'failure', diagnostics: { iterations: 9 } }],
      reasons: status === 'CONDITIONALLY_PREDICTED' ? [] : [{ code: 'NO_SUPPORT', message: 'unsupported' }],
    };
    const body = { recording_status: 'RECORDED', run_id: 'run1', investigation_id: 'inv1', report_status: status,
      report_fingerprint: 'f'.repeat(64), run: { run_id: 'run1', report }, reconciliation_required: false,
      reconciliation_path: null, message: null, real_world_outcome_verified: false };
    await withFetch(async () => response(body, 201), async () => {
      const result = await api.createWorkflowPredictionRun('inv1', {
        treatment: 'control', outcome: 'failure', baseline_value: 0, target_value: 1,
      });
      assert.equal(result.report_status, status);
      assert.deepEqual(result.run.report, report);
    });
  }
});

test('HTTP 202 partial persistence becomes an explicit retryable error, not a completed response', async () => {
  const partial = { recording_status: 'PARTIAL_FAILURE', run_id: 'run42', investigation_id: 'inv1',
    report_status: 'ABSTAINED', report_fingerprint: 'a'.repeat(64), reconciliation_required: true,
    message: 'retry reconciliation' };
  await withFetch(async () => response(partial, 202), async () => {
    await assert.rejects(
      api.createWorkflowPredictionRun('inv1', { treatment: 'x', outcome: 'y', baseline_value: 0, target_value: 1 }),
      error => error instanceof api.WorkflowPartialFailureError
        && error.status === 202 && error.payload.run_id === 'run42' && error.payload.reconciliation_required,
    );
  });
  await withFetch(async () => response(partial, 202), async () => {
    await assert.rejects(api.reconcileWorkflowPredictionRun('inv1', 'run42'), api.WorkflowPartialFailureError);
  });
});

test('mixed run detail and reconciliation preserve each native discriminator and status', async () => {
  const observational = { kind: 'OBSERVATIONAL_SIMULATION', run: {
    run_id: 'obs1', investigation_id: 'inv1', status: 'ABSTAINED', graph_fingerprint: null,
    graph_fingerprint_status: 'UNAVAILABLE_LEGACY', report: { status: 'ABSTAINED', baseline_outcome: null },
  } };
  const engineer = { kind: 'ENGINEER_DECLARED_CONDITIONAL', run: {
    run_id: 'cond1', investigation_id: 'inv1', graph_origin: 'ENGINEER_DECLARED',
    report: { status: 'UNSUPPORTED', provenance: { graph_origin: 'ENGINEER_DECLARED' } },
  } };
  const responses = [observational, engineer, {
    kind: 'OBSERVATIONAL_SIMULATION', recording_status: 'RECORDED', run_id: 'obs1',
    investigation_id: 'inv1', report_status: 'ABSTAINED', report_fingerprint: 'f'.repeat(64),
    reconciliation_required: false, message: null,
  }];
  await withFetch(async () => response(responses.shift()), async () => {
    assert.deepEqual(await api.getWorkflowPredictionRun('inv1', 'obs1'), observational);
    assert.deepEqual(await api.getWorkflowPredictionRun('inv1', 'cond1'), engineer);
    const reconciled = await api.reconcileWorkflowPredictionRun('inv1', 'obs1');
    assert.equal(reconciled.kind, 'OBSERVATIONAL_SIMULATION');
    assert.equal(reconciled.report_status, 'ABSTAINED');
  });
});

test('workflow errors preserve HTTP status, backend message, and structured details', async () => {
  for (const status of [404, 409, 422, 500]) {
    const payload = { detail: { code: `error_${status}`, message: `backend ${status}`, conflict_field: 'dataset' } };
    await withFetch(async () => response(payload, status), async () => {
      await assert.rejects(api.getWorkflowInvestigation('inv1'), error =>
        error instanceof api.WorkflowApiError
          && error.status === status
          && error.message === `backend ${status}`
          && error.details.code === `error_${status}`
          && error.details.conflict_field === 'dataset',
      );
    });
  }
});
