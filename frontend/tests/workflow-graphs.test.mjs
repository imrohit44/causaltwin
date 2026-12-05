import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import ts from 'typescript';

function compile(source) {
  return ts.transpileModule(source, {
    compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.ESNext },
  }).outputText;
}

const apiSource = await readFile(new URL('../src/api/workflow.ts', import.meta.url), 'utf8');
const apiUrl = `data:text/javascript;base64,${Buffer.from(compile(apiSource)).toString('base64')}`;
const api = await import(apiUrl);
const actionsSource = await readFile(new URL('../src/workflowGraphActions.ts', import.meta.url), 'utf8');
const actionsJs = compile(actionsSource).replace("from './api/workflow'", `from '${apiUrl}'`);
const actions = await import(`data:text/javascript;base64,${Buffer.from(actionsJs).toString('base64')}`);
const suggestionsSource = await readFile(new URL('../src/workflowSuggestions.ts', import.meta.url), 'utf8');
const suggestionsJs = compile(suggestionsSource).replace("from './api/workflow'", `from '${apiUrl}'`);
const suggestions = await import(`data:text/javascript;base64,${Buffer.from(suggestionsJs).toString('base64')}`);

async function withFetch(handler, run) {
  const original = globalThis.fetch;
  globalThis.fetch = handler;
  try { await run(); } finally { globalThis.fetch = original; }
}

const response = (body, status = 200) => new Response(JSON.stringify(body), { status });
const registration = {
  status: 'REGISTERED',
  declaration: {
    graph_id: 'eng_graph_1', version: '1', origin: 'ENGINEER_DECLARED', dataset_id: 'ds1',
    variables: ['temperature', 'failure'], edges: [{ source: 'temperature', target: 'failure' }],
    dataset_fingerprint: 'a'.repeat(64), specification_identifier: 'spec1', specification_version: '1',
    author: 'engineer', source_reference: 'engineering note', declared_at: '2026-12-05T10:00:00Z', assumptions: ['declared'],
  },
  graph_fingerprint: 'b'.repeat(64),
  compatibility: { compatible: true, dataset_id: 'ds1', graph_id: 'eng_graph_1', checked_variables: ['temperature', 'failure'], issues: [] },
  limitations: ['Compatibility does not establish causal truth.'],
};

test('observational report attachment uses its own reference type and refreshes canonical state', async () => {
  const calls = [];
  let refreshed = null;
  await withFetch(async (url, init) => {
    calls.push({ url, init });
    return response({ investigation: { investigation_id: 'inv1', revision: 4 }, revision: 4, graph_origin: 'OBSERVATIONAL_DISCOVERY' });
  }, async () => {
    await actions.attachWorkflowGraphAndRefresh(api.persistedInvestigationId('inv1'), {
      actor: 'user', reference: { kind: 'OBSERVATIONAL_DISCOVERY', report_id: 'report_1' },
    }, async result => { refreshed = result; });
  });
  assert.equal(calls[0].url, '/api/workflow-investigations/inv1/graph');
  assert.equal(calls[0].init.method, 'PUT');
  assert.deepEqual(JSON.parse(calls[0].init.body), {
    actor: 'user', reference: { kind: 'OBSERVATIONAL_DISCOVERY', report_id: 'report_1' },
  });
  assert.equal(refreshed.graph_origin, 'OBSERVATIONAL_DISCOVERY');
});

test('snapshot attachment keeps the snapshot ID distinct from the discovery report ID', async () => {
  await withFetch(async (url, init) => {
    assert.equal(url, '/api/workflow-investigations/inv1/graph');
    const body = JSON.parse(init.body);
    assert.deepEqual(body.reference, { kind: 'OBSERVATIONAL_DISCOVERY', snapshot_id: 'snapshot_1' });
    assert.equal('report_id' in body.reference, false);
    return response({ investigation: { investigation_id: 'inv1', revision: 2 }, revision: 2, graph_origin: 'OBSERVATIONAL_DISCOVERY' });
  }, async () => {
    await actions.attachWorkflowGraphAndRefresh(api.persistedInvestigationId('inv1'), {
      actor: 'user', reference: { kind: 'OBSERVATIONAL_DISCOVERY', snapshot_id: 'snapshot_1' },
    }, async () => {});
  });
});

test('missing or stale observational references remain visible and do not masquerade as an attachment', async () => {
  let refreshed = false;
  await withFetch(async () => response({ detail: { code: 'reference_not_found', message: 'Observational discovery report was not found.' } }, 404), async () => {
    await assert.rejects(actions.attachWorkflowGraphAndRefresh(api.persistedInvestigationId('inv1'), {
      actor: 'user', reference: { kind: 'OBSERVATIONAL_DISCOVERY', report_id: 'stale_report' },
    }, async () => { refreshed = true; }), error => error instanceof api.WorkflowApiError && error.status === 404);
  });
  assert.equal(refreshed, false);
});

test('engineer graph registration and attachment are separate; retry after attach failure does not register a duplicate', async () => {
  const calls = [];
  let registered = null;
  let attachAttempts = 0;
  await withFetch(async (url, init = {}) => {
    calls.push({ url, init });
    if (url === '/api/datasets/ds1/engineer-graphs') return response(registration);
    attachAttempts += 1;
    if (attachAttempts === 1) return response({ detail: { code: 'lineage_conflict', message: 'Lineage changed.' } }, 409);
    return response({ investigation: { investigation_id: 'inv1', revision: 3 }, revision: 3, graph_origin: 'ENGINEER_DECLARED' });
  }, async () => {
    await actions.registerEngineerGraphDeclaration('ds1', {
      graph_id: 'eng_graph_1', graph_version: '1', variable_ids: ['temperature', 'failure'],
      edges: [{ source: 'temperature', target: 'failure' }], author: 'engineer', source: 'engineering note',
      declared_at: '2026-12-05T10:00:00Z', assumptions: ['declared'],
    }, value => { registered = value; });
    assert.equal(registered.graph_fingerprint, 'b'.repeat(64));
    assert.equal(registered.compatibility.compatible, true);
    const engineerReference = { actor: 'user', reference: { kind: 'ENGINEER_DECLARED', graph_id: registered.declaration.graph_id } };
    await assert.rejects(actions.attachWorkflowGraphAndRefresh(api.persistedInvestigationId('inv1'), engineerReference, async () => {}),
      error => error instanceof api.WorkflowApiError && error.status === 409);
    assert.ok(registered, 'successful registration remains available after the attachment failure');
    let refreshed = false;
    await actions.attachWorkflowGraphAndRefresh(api.persistedInvestigationId('inv1'), engineerReference, async () => { refreshed = true; });
    assert.equal(refreshed, true);
  });
  assert.deepEqual(calls.map(call => call.url), [
    '/api/datasets/ds1/engineer-graphs',
    '/api/workflow-investigations/inv1/graph',
    '/api/workflow-investigations/inv1/graph',
  ]);
});

test('registration compatibility and validation errors preserve backend details', async () => {
  await withFetch(async () => response(registration), async () => {
    const result = await api.registerEngineerGraph('ds1', {
      graph_id: 'eng_graph_1', graph_version: '1', variable_ids: ['temperature', 'failure'],
      edges: [{ source: 'temperature', target: 'failure' }], author: 'engineer', source: 'note',
      declared_at: '2026-12-05T10:00:00Z', assumptions: ['declared'],
    });
    assert.equal(result.compatibility.compatible, true);
    assert.equal(result.declaration.origin, 'ENGINEER_DECLARED');
    assert.deepEqual(result.limitations, registration.limitations);
  });
  await withFetch(async () => response({ detail: { code: 'engineer_graph_incompatible', message: 'Variable is not eligible.', compatibility: { issues: [{ code: 'unsupported_type' }] } } }, 422), async () => {
    await assert.rejects(api.registerEngineerGraph('ds1', {
      graph_id: 'eng_graph_2', graph_version: '1', variable_ids: ['category'], edges: [],
      author: 'engineer', source: 'note', declared_at: '2026-12-05T10:00:00Z', assumptions: ['declared'],
    }), error => error instanceof api.WorkflowApiError && error.status === 422 && error.details.compatibility.issues[0].code === 'unsupported_type');
  });
});

test('duplicate engineer graph registration remains a visible conflict', async () => {
  await withFetch(async () => response({ detail: { code: 'duplicate_engineer_graph_id', message: 'This graph_id is already registered; declarations are immutable.' } }, 409), async () => {
    await assert.rejects(api.registerEngineerGraph('ds1', {
      graph_id: 'eng_graph_1', graph_version: '1', variable_ids: ['temperature'], edges: [],
      author: 'engineer', source: 'note', declared_at: '2026-12-05T10:00:00Z', assumptions: ['declared'],
    }), error => error instanceof api.WorkflowApiError && error.status === 409 && error.message.includes('already registered'));
  });
});

test('in-flight graph actions use the shared duplicate-submission gate', async () => {
  const gate = suggestions.createWorkflowSubmissionGate();
  let release;
  const waiting = new Promise(resolve => { release = resolve; });
  let submissions = 0;
  const first = gate(async () => { submissions += 1; await waiting; });
  assert.equal(await gate(async () => { submissions += 1; }), false);
  assert.equal(submissions, 1);
  release();
  assert.equal(await first, true);
});
