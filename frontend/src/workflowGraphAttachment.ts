import type {
  AttachWorkflowGraphRequest,
  DiscoveryReportId,
  EngineerGraphId,
  EngineerGraphRegistrationRequest,
  EngineerGraphRegistrationResponse,
  GraphSnapshotId,
} from './api/workflow';

export interface EngineerGraphDraft {
  graphId: string;
  version: string;
  variableLines: string;
  edgeLines: string;
  author: string;
  source: string;
  declaredAtLocal: string;
  assumptionLines: string;
}

function lines(value: string): string[] {
  return value.split(/\r?\n/).map(item => item.trim()).filter(Boolean);
}

export function buildEngineerGraphRegistration(draft: EngineerGraphDraft): EngineerGraphRegistrationRequest {
  const graphId = draft.graphId.trim();
  const version = draft.version.trim();
  const author = draft.author.trim();
  const source = draft.source.trim();
  if (!graphId || !version || !author || !source || !draft.declaredAtLocal) {
    throw new Error('Graph ID, version, author, source/reference, and declaration time are required.');
  }
  const variable_ids = lines(draft.variableLines);
  if (!variable_ids.length) throw new Error('Enter at least one declared variable ID.');
  if (new Set(variable_ids).size !== variable_ids.length) throw new Error('Declared variable IDs must be unique.');
  const variables = new Set(variable_ids);
  const edges = lines(draft.edgeLines).map((line, index) => {
    const match = line.match(/^\s*([^\s]+)\s*->\s*([^\s]+)\s*$/);
    if (!match) throw new Error(`Edge line ${index + 1} must use “source -> target” with variable IDs.`);
    const [, sourceId, targetId] = match;
    if (!variables.has(sourceId) || !variables.has(targetId)) {
      throw new Error(`Edge line ${index + 1} references a variable not present in the declared variable list.`);
    }
    return { source: sourceId, target: targetId };
  });
  const edgeKeys = edges.map(edge => `${edge.source}\u0000${edge.target}`);
  if (new Set(edgeKeys).size !== edgeKeys.length) throw new Error('Directed edges must be unique.');
  const assumptions = lines(draft.assumptionLines);
  if (!assumptions.length) throw new Error('Enter at least one explicit graph assumption.');
  const declared = new Date(draft.declaredAtLocal);
  if (!Number.isFinite(declared.getTime())) throw new Error('Enter a valid declaration date and time.');

  return {
    graph_id: graphId as EngineerGraphId,
    graph_version: version,
    variable_ids,
    edges,
    author,
    source,
    // datetime-local is timezone-naive. Convert the user's local entry to an explicit UTC instant.
    declared_at: declared.toISOString(),
    assumptions,
  };
}

export function observationalGraphAttachment(
  reportValue: string,
  snapshotValue: string,
  actor = 'user',
): AttachWorkflowGraphRequest {
  const report = reportValue.trim();
  const snapshot = snapshotValue.trim();
  if (!report && !snapshot) throw new Error('Enter a discovery report ID, a graph snapshot ID, or both.');
  return {
    actor,
    reference: {
      kind: 'OBSERVATIONAL_DISCOVERY',
      ...(report ? { report_id: report as DiscoveryReportId } : {}),
      ...(snapshot ? { snapshot_id: snapshot as GraphSnapshotId } : {}),
    },
  };
}

export function engineerGraphAttachment(graphId: string, actor = 'user'): AttachWorkflowGraphRequest {
  const value = graphId.trim();
  if (!value) throw new Error('A registered engineer graph ID is required.');
  return { actor, reference: { kind: 'ENGINEER_DECLARED', graph_id: value as EngineerGraphId } };
}

export type RegistrationAttachmentResult =
  | { registration: EngineerGraphRegistrationResponse; attached: true }
  | { registration: EngineerGraphRegistrationResponse; attached: false; error: unknown };

/** Registration is performed once; a failed attachment can be retried with the returned graph ID only. */
export async function registerEngineerGraphThenAttach(
  register: () => Promise<EngineerGraphRegistrationResponse>,
  attach: (graphId: string) => Promise<unknown>,
): Promise<RegistrationAttachmentResult> {
  const registration = await register();
  try {
    await attach(registration.declaration.graph_id);
    return { registration, attached: true };
  } catch (error) {
    return { registration, attached: false, error };
  }
}

export async function retryRegisteredEngineerGraphAttachment(
  registration: EngineerGraphRegistrationResponse,
  attach: (graphId: string) => Promise<unknown>,
): Promise<void> {
  await attach(registration.declaration.graph_id);
}
