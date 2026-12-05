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
const helpersSource = await readFile(new URL('../src/workflowSuggestions.ts', import.meta.url), 'utf8');
const helpersJs = compile(helpersSource).replace("from './api/workflow'", `from '${apiUrl}'`);
const helpers = await import(`data:text/javascript;base64,${Buffer.from(helpersJs).toString('base64')}`);

const suggestionEvent = (eventId, eventType, payload, provenance = {}) => ({
  event_id: eventId, investigation_id: 'inv_saved', revision: 2, event_type: eventType,
  timestamp: '2026-12-05T12:00:00+00:00', actor: 'user', source: 'api', payload, provenance,
});

async function withFetch(handler, run) {
  const original = globalThis.fetch;
  globalThis.fetch = handler;
  try { await run(); } finally { globalThis.fetch = original; }
}

test('suggestion display selects unconfirmed objective and outcome events and excludes consumed suggestions', () => {
  const objective = suggestionEvent('obj1', 'OBJECTIVE_SUGGESTED', { objective_suggestion: 'Reduce failure frequency', confirmed: false });
  const outcome = suggestionEvent('out1', 'OUTCOME_SUGGESTED', { outcome_variable: 'failure', confirmed: false });
  const consumed = suggestionEvent('obj2', 'OBJECTIVE_SUGGESTED', { objective_suggestion: 'Old objective', confirmed: false });
  const confirmation = suggestionEvent('confirmed1', 'OBJECTIVE_CONFIRMED', { objective: 'Old objective', confirmed: true }, { suggestion_event_id: 'obj2' });
  const objectiveItems = helpers.pendingObjectiveSuggestions([objective, outcome, consumed, confirmation]);
  const outcomeItems = helpers.pendingOutcomeSuggestions([objective, outcome, consumed, confirmation]);
  assert.deepEqual(objectiveItems.map(item => [item.event.event_id, item.value]), [['obj1', 'Reduce failure frequency']]);
  assert.deepEqual(outcomeItems.map(item => [item.event.event_id, item.value]), [['out1', 'failure']]);
});

test('confirmation is explicit and binds the exact suggested value and event ID, then refreshes', async () => {
  const suggestion = { event: suggestionEvent('objective_event_7', 'OBJECTIVE_SUGGESTED', {
    objective_suggestion: 'Reduce failure frequency', confirmed: false,
  }), value: 'Reduce failure frequency' };
  const calls = [];
  let refreshed = false;
  await withFetch(async (url, init = {}) => {
    calls.push({ url, init });
    return new Response(JSON.stringify({ investigation: { investigation_id: 'inv_saved', revision: 3 }, revision: 3 }));
  }, async () => {
    await helpers.confirmObjectiveSuggestion(api.persistedInvestigationId('inv_saved'), suggestion,
      '2026-12-05T12:30:00.000Z', async () => { refreshed = true; });
  });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, '/api/workflow-investigations/inv_saved/objective-confirmations');
  assert.equal(calls[0].init.method, 'POST');
  assert.deepEqual(JSON.parse(calls[0].init.body), {
    objective: 'Reduce failure frequency', suggestion_event_id: 'objective_event_7',
    confirmed_at: '2026-12-05T12:30:00.000Z', actor: 'user',
  });
  assert.equal(refreshed, true);
});

test('outcome confirmation uses its event-bound value and refreshes after a successful response', async () => {
  const suggestion = { event: suggestionEvent('outcome_event_4', 'OUTCOME_SUGGESTED', {
    outcome_variable: 'failure', confirmed: false,
  }), value: 'failure' };
  let refreshCount = 0;
  await withFetch(async (url, init) => {
    assert.equal(url, '/api/workflow-investigations/inv_saved/outcome-confirmations');
    assert.deepEqual(JSON.parse(init.body), {
      outcome_variable: 'failure', suggestion_event_id: 'outcome_event_4',
      confirmed_at: '2026-12-05T12:30:00.000Z', actor: 'user',
    });
    return new Response(JSON.stringify({ investigation: { investigation_id: 'inv_saved', revision: 4 }, revision: 4 }));
  }, async () => {
    await helpers.confirmOutcomeSuggestion(api.persistedInvestigationId('inv_saved'), suggestion,
      '2026-12-05T12:30:00.000Z', async () => { refreshCount += 1; });
  });
  assert.equal(refreshCount, 1);
});

test('mapping display shows exact source and target and excludes mappings consumed by confirmation events', () => {
  const pending = suggestionEvent('mapping_event_1', 'VARIABLE_MAPPING_SUGGESTED', {
    mapping: { source_column: 'sensor_temp', variable_id: 'temperature', status: 'SUGGESTED' },
  });
  const consumed = suggestionEvent('mapping_event_2', 'VARIABLE_MAPPING_SUGGESTED', {
    mapping: { source_column: 'sensor_pressure', variable_id: 'pressure', status: 'SUGGESTED' },
  });
  const confirmed = suggestionEvent('mapping_confirmed_1', 'VARIABLE_MAPPING_CONFIRMED', {
    mapping: { source_column: 'sensor_pressure', variable_id: 'pressure', status: 'CONFIRMED' },
  }, { suggestion_event_id: 'mapping_event_2' });
  const malformed = suggestionEvent('mapping_event_3', 'VARIABLE_MAPPING_SUGGESTED', {
    mapping: { source_column: 'ignored' },
  });
  const result = helpers.pendingVariableMappingSuggestions([pending, consumed, confirmed, malformed]);
  assert.deepEqual(result.map(item => [item.event.event_id, item.mapping.source_column, item.mapping.variable_id]), [
    ['mapping_event_1', 'sensor_temp', 'temperature'],
  ]);
});

test('mapping confirmation sends the exact suggested mapping and event ID, then refreshes investigation and history', async () => {
  const suggestion = {
    event: suggestionEvent('mapping_event_7', 'VARIABLE_MAPPING_SUGGESTED', {
      mapping: { source_column: 'sensor_temp', variable_id: 'temperature', status: 'SUGGESTED' },
    }),
    mapping: { source_column: 'sensor_temp', variable_id: 'temperature' },
  };
  const calls = [];
  let refreshCount = 0;
  await withFetch(async (url, init = {}) => {
    calls.push({ url, init });
    return new Response(JSON.stringify({ investigation: { investigation_id: 'inv_saved', revision: 5 }, revision: 5 }));
  }, async () => {
    await helpers.confirmVariableMappingSuggestion(api.persistedInvestigationId('inv_saved'), suggestion,
      '2026-12-05T12:30:00.000Z', async () => { refreshCount += 1; });
  });
  assert.equal(calls.length, 1);
  assert.equal(calls[0].url, '/api/workflow-investigations/inv_saved/variable-mapping-confirmations');
  assert.equal(calls[0].init.method, 'POST');
  assert.deepEqual(JSON.parse(calls[0].init.body), {
    source_column: 'sensor_temp', variable_id: 'temperature', suggestion_event_id: 'mapping_event_7',
    confirmed_at: '2026-12-05T12:30:00.000Z', actor: 'user',
  });
  assert.equal(refreshCount, 1);
});

test('stale mapping confirmation remains a visible conflict and does not report a refresh', async () => {
  const suggestion = {
    event: suggestionEvent('used_mapping_event', 'VARIABLE_MAPPING_SUGGESTED', {
      mapping: { source_column: 'sensor_temp', variable_id: 'temperature', status: 'SUGGESTED' },
    }),
    mapping: { source_column: 'sensor_temp', variable_id: 'temperature' },
  };
  let refreshed = false;
  await withFetch(async () => new Response(JSON.stringify({ detail: {
    code: 'workflow_conflict', message: 'The mapping suggestion is no longer pending confirmation.',
  } }), { status: 409 }), async () => {
    await assert.rejects(
      helpers.confirmVariableMappingSuggestion(api.persistedInvestigationId('inv_saved'), suggestion,
        '2026-12-05T12:30:00.000Z', async () => { refreshed = true; }),
      error => error instanceof api.WorkflowApiError && error.status === 409 && error.message.includes('mapping suggestion'),
    );
  });
  assert.equal(refreshed, false);
});

test('submission gate prevents duplicate confirmation while the first request is in flight', async () => {
  const gate = helpers.createWorkflowSubmissionGate();
  let release;
  const wait = new Promise(resolve => { release = resolve; });
  let calls = 0;
  const first = gate(async () => { calls += 1; await wait; });
  const duplicate = await gate(async () => { calls += 1; });
  assert.equal(duplicate, false);
  assert.equal(calls, 1);
  release();
  assert.equal(await first, true);
});

test('submission gate prevents duplicate mapping confirmations while the first request is in flight', async () => {
  const gate = helpers.createWorkflowSubmissionGate();
  let release;
  const wait = new Promise(resolve => { release = resolve; });
  let confirmationRequests = 0;
  const first = gate(async () => { confirmationRequests += 1; await wait; });
  const duplicate = await gate(async () => { confirmationRequests += 1; });
  assert.equal(duplicate, false);
  assert.equal(confirmationRequests, 1);
  release();
  assert.equal(await first, true);
});

test('stale suggestion conflict stays a visible 409 and does not pretend refresh succeeded', async () => {
  const suggestion = { event: suggestionEvent('used_event', 'OBJECTIVE_SUGGESTED', {
    objective_suggestion: 'Already confirmed', confirmed: false,
  }), value: 'Already confirmed' };
  let refreshed = false;
  await withFetch(async () => new Response(JSON.stringify({ detail: {
    code: 'workflow_conflict', message: 'The suggestion event does not match this investigation and value.',
  } }), { status: 409 }), async () => {
    await assert.rejects(
      helpers.confirmObjectiveSuggestion(api.persistedInvestigationId('inv_saved'), suggestion,
        '2026-12-05T12:30:00.000Z', async () => { refreshed = true; }),
      error => error instanceof api.WorkflowApiError && error.status === 409 && error.message.includes('suggestion event'),
    );
  });
  assert.equal(refreshed, false);
});
