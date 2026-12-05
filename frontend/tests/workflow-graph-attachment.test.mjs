import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import { test } from 'node:test';
import ts from 'typescript';

const source = await readFile(new URL('../src/workflowGraphAttachment.ts', import.meta.url), 'utf8');
const compiled = ts.transpileModule(source, {
  compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.ESNext },
}).outputText;
const graph = await import(`data:text/javascript;base64,${Buffer.from(compiled).toString('base64')}`);

test('observational attachment keeps report and snapshot identifiers distinct and uses exact wrapper', () => {
  assert.deepEqual(graph.observationalGraphAttachment('report-7', 'snapshot-9'), {
    actor: 'user',
    reference: { kind: 'OBSERVATIONAL_DISCOVERY', report_id: 'report-7', snapshot_id: 'snapshot-9' },
  });
  assert.deepEqual(graph.observationalGraphAttachment('', 'snapshot-9'), {
    actor: 'user', reference: { kind: 'OBSERVATIONAL_DISCOVERY', snapshot_id: 'snapshot-9' },
  });
  assert.throws(() => graph.observationalGraphAttachment('', ''), /report ID.*snapshot ID/);
});

test('engineer declaration uses registration contract, preserves order, and requires valid edge endpoints', () => {
  const payload = graph.buildEngineerGraphRegistration({
    graphId: 'eng-1', version: 'v1', variableLines: 'load\nflow\nfailure',
    edgeLines: 'load -> failure\nflow -> failure', author: 'Engineering', source: 'review-42',
    declaredAtLocal: '2026-12-06T10:30', assumptionLines: 'Edges represent a reviewed hypothesis.\nSingle regime assumed.',
  });
  assert.deepEqual(payload, {
    graph_id: 'eng-1', graph_version: 'v1', variable_ids: ['load', 'flow', 'failure'],
    edges: [{ source: 'load', target: 'failure' }, { source: 'flow', target: 'failure' }],
    author: 'Engineering', source: 'review-42', declared_at: new Date('2026-12-06T10:30').toISOString(),
    assumptions: ['Edges represent a reviewed hypothesis.', 'Single regime assumed.'],
  });
  assert.match(payload.declared_at, /(?:Z|[+-]\d\d:\d\d)$/);
  assert.throws(() => graph.buildEngineerGraphRegistration({
    graphId: 'eng-2', version: '1', variableLines: 'x', edgeLines: 'x -> missing', author: 'a', source: 's',
    declaredAtLocal: '2026-12-06T10:30', assumptionLines: 'assumption',
  }), /not present in the declared variable list/);
});

test('registration is attempted once and failed attachment can retry using only the stored graph ID', async () => {
  let registrations = 0;
  const attachedIds = [];
  const declaration = { declaration: { graph_id: 'eng-registered' }, compatibility: { compatible: true, issues: [] } };
  const first = await graph.registerEngineerGraphThenAttach(async () => {
    registrations += 1;
    return declaration;
  }, async graphId => {
    attachedIds.push(graphId);
    throw new Error('revision conflict');
  });
  assert.equal(first.attached, false);
  assert.equal(first.registration, declaration);
  assert.match(first.error.message, /revision conflict/);

  await graph.retryRegisteredEngineerGraphAttachment(first.registration, async graphId => { attachedIds.push(graphId); });
  assert.equal(registrations, 1);
  assert.deepEqual(attachedIds, ['eng-registered', 'eng-registered']);
});

test('attachment actions use the shared synchronous in-flight submission gate', async () => {
  const suggestionSource = await readFile(new URL('../src/workflowSuggestions.ts', import.meta.url), 'utf8');
  const gateStart = suggestionSource.indexOf('export function createWorkflowSubmissionGate');
  const gateEnd = suggestionSource.indexOf('export async function confirmObjectiveSuggestion', gateStart);
  const helperSource = suggestionSource.slice(gateStart, gateEnd);
  const helper = await import(`data:text/javascript;base64,${Buffer.from(ts.transpileModule(helperSource, {
    compilerOptions: { target: ts.ScriptTarget.ES2020, module: ts.ModuleKind.ESNext },
  }).outputText).toString('base64')}`);
  const panel = await readFile(new URL('../src/WorkflowGraphAttachmentPanel.tsx', import.meta.url), 'utf8');
  assert.match(panel, /createWorkflowSubmissionGate/);
  assert.match(panel, /actionGate\.current!/);
  const gate = helper.createWorkflowSubmissionGate();
  let submissions = 0;
  let release;
  const pending = gate(async () => { submissions += 1; await new Promise(resolve => { release = resolve; }); });
  assert.equal(await gate(async () => { submissions += 1; }), false);
  assert.equal(submissions, 1);
  release();
  assert.equal(await pending, true);
});

test('persisted workspace keys attachment state by investigation and keeps prediction panel mounted after it', async () => {
  const workspace = await readFile(new URL('../src/PersistedInvestigationWorkspace.tsx', import.meta.url), 'utf8');
  assert.match(workspace, /<WorkflowGraphAttachmentPanel\s+key=\{`graph-\$\{investigation\.investigation_id\}`\}/);
  assert.match(workspace, /<WorkflowPredictionPanel\s+key=\{investigation\.investigation_id\}/);
  assert.ok(workspace.indexOf('<WorkflowGraphAttachmentPanel') < workspace.indexOf('<WorkflowPredictionPanel'));
});
