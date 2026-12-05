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
const recoverySource = await readFile(new URL('../src/workflowRecovery.ts', import.meta.url), 'utf8');
const recoveryJs = compile(recoverySource).replace("from './api/workflow'", `from '${apiUrl}'`);
const recovery = await import(`data:text/javascript;base64,${Buffer.from(recoveryJs).toString('base64')}`);

const response = (body, status = 200) => new Response(JSON.stringify(body), { status });
const investigation = {
  investigation_id: 'inv_saved_1', revision: 2, problem_statement: 'The machine fails during operation.',
  dataset_id: 'ds_registered_1', dataset_fingerprint: 'd'.repeat(64), specification_id: 'factory',
  specification_version: '1', confirmed_outcome_variable: null, confirmed_objective: null,
  variable_mappings: [], selected_graph: null, status: 'DRAFT',
  created_at: '2026-12-05T00:00:00+00:00', updated_at: '2026-12-05T00:00:00+00:00',
  provenance: {}, assumptions: [],
};
const events = [{ event_id: 'event_created', investigation_id: 'inv_saved_1', revision: 1,
  event_type: 'INVESTIGATION_CREATED', timestamp: '2026-12-05T00:00:00+00:00', actor: 'user', source: 'api', payload: {}, provenance: {} }];
const recordResponse = { investigation, revision: investigation.revision };
const historyResponse = { investigation_id: investigation.investigation_id, events };

class MemoryStorage {
  values = new Map();
  getItem(key) { return this.values.get(key) ?? null; }
  setItem(key, value) { this.values.set(key, value); }
  removeItem(key) { this.values.delete(key); }
}

async function withFetch(handler, run) {
  const original = globalThis.fetch;
  globalThis.fetch = handler;
  try { await run(); } finally { globalThis.fetch = original; }
}

test('create persists only minimum recovery context and reloads the record plus event history', async () => {
  const storage = new MemoryStorage();
  const calls = [];
  await withFetch(async (url, init = {}) => {
    calls.push({ url, init });
    if (url === '/api/workflow-investigations') return response(recordResponse, 201);
    if (url.endsWith('/events')) return response(historyResponse);
    return response(recordResponse);
  }, async () => {
    const loaded = await recovery.createPersistedWorkflowInvestigation(storage, {
      dataset_id: 'ds_registered_1', problem_statement: 'The machine fails during operation.', assumptions: ['Operator report'], actor: 'user',
    });
    assert.equal(loaded.investigation.investigation_id, 'inv_saved_1');
    assert.equal(loaded.events[0].event_id, 'event_created');
    assert.equal(loaded.recovery_saved, true);
    assert.deepEqual(JSON.parse(storage.getItem(recovery.WORKFLOW_RECOVERY_KEY)), {
      version: 1, investigation_id: 'inv_saved_1', dataset_id: 'ds_registered_1', specification_id: 'factory', specification_version: '1',
    });
    assert.equal(calls[0].url, '/api/workflow-investigations');
    assert.equal(calls[0].init.method, 'POST');
    assert.equal(JSON.parse(calls[0].init.body).problem_statement, 'The machine fails during operation.');
    assert.deepEqual(calls.slice(1).map(call => call.url), [
      '/api/workflow-investigations/inv_saved_1', '/api/workflow-investigations/inv_saved_1/events',
    ]);
  });
});

test('open by persisted ID loads current snapshot and event history', async () => {
  const calls = [];
  await withFetch(async url => {
    calls.push(url);
    return response(url.endsWith('/events') ? historyResponse : recordResponse);
  }, async () => {
    const loaded = await recovery.loadWorkflowInvestigation(api.persistedInvestigationId('inv_saved_1'));
    assert.equal(loaded.investigation.revision, 2);
    assert.equal(loaded.events.length, 1);
    assert.deepEqual(calls, ['/api/workflow-investigations/inv_saved_1', '/api/workflow-investigations/inv_saved_1/events']);
  });
});

test('refresh recovery validates the saved lineage context against the fetched record', async () => {
  const storage = new MemoryStorage();
  const context = recovery.recoveryContextFor(investigation);
  recovery.saveWorkflowRecovery(storage, context);
  const saved = recovery.readWorkflowRecovery(storage);
  assert.equal(saved.status, 'VALID');
  await withFetch(async url => response(url.endsWith('/events') ? historyResponse : recordResponse), async () => {
    const loaded = await recovery.loadWorkflowInvestigation(saved.context.investigation_id);
    assert.equal(recovery.recoveryMatches(saved.context, loaded.investigation), true);
    assert.equal(loaded.events[0].event_type, 'INVESTIGATION_CREATED');
  });
  assert.equal(recovery.recoveryMatches({ ...context, specification_version: 'old' }, investigation), false);
});

test('malformed or incomplete browser context is surfaced as invalid', () => {
  const storage = new MemoryStorage();
  storage.setItem(recovery.WORKFLOW_RECOVERY_KEY, '{broken');
  assert.equal(recovery.readWorkflowRecovery(storage).status, 'INVALID');
  storage.setItem(recovery.WORKFLOW_RECOVERY_KEY, JSON.stringify({ version: 1, investigation_id: 'inv1' }));
  assert.equal(recovery.readWorkflowRecovery(storage).status, 'INVALID');
  storage.setItem(recovery.WORKFLOW_RECOVERY_KEY, JSON.stringify({
    version: 1, investigation_id: 'bad id', dataset_id: 'ds1', specification_id: 'spec', specification_version: '1',
  }));
  assert.equal(recovery.readWorkflowRecovery(storage).status, 'INVALID');
});

test('missing persisted records and network errors remain visible API failures', async () => {
  await withFetch(async () => response({ detail: { code: 'workflow_record_not_found', message: 'Investigation was not found.' } }, 404), async () => {
    await assert.rejects(recovery.loadWorkflowInvestigation(api.persistedInvestigationId('inv_missing')), error =>
      error instanceof api.WorkflowApiError && error.status === 404 && error.message === 'Investigation was not found.');
  });
  await withFetch(async () => { throw new TypeError('network down'); }, async () => {
    await assert.rejects(recovery.loadWorkflowInvestigation(api.persistedInvestigationId('inv_saved_1')), TypeError);
  });
});
