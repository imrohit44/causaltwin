import {
  attachWorkflowGraph,
  registerEngineerGraph,
  type AttachWorkflowGraphRequest,
  type AttachWorkflowGraphResponse,
  type EngineerGraphDeclarationRequest,
  type EngineerGraphRegistrationResponse,
  type PersistedInvestigationId,
} from './api/workflow';

/** Attach an already registered graph reference, then let the caller reload canonical state. */
export async function attachWorkflowGraphAndRefresh(
  investigationId: PersistedInvestigationId,
  reference: AttachWorkflowGraphRequest,
  refresh: (response: AttachWorkflowGraphResponse) => Promise<void>,
): Promise<AttachWorkflowGraphResponse> {
  const result = await attachWorkflowGraph(investigationId, reference);
  await refresh(result);
  return result;
}

/** A separate registration step; notification runs before any later attachment request. */
export async function registerEngineerGraphDeclaration(
  datasetId: string,
  declaration: EngineerGraphDeclarationRequest,
  onRegistered: (result: EngineerGraphRegistrationResponse) => void,
): Promise<EngineerGraphRegistrationResponse> {
  const result = await registerEngineerGraph(datasetId, declaration);
  onRegistered(result);
  return result;
}
