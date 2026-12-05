import {
  createWorkflowInvestigation,
  getWorkflowInvestigation,
  getWorkflowInvestigationEvents,
  persistedInvestigationId,
  type CreateWorkflowInvestigationRequest,
  type InvestigationEventResponse,
  type InvestigationSnapshot,
  type PersistedInvestigationId,
} from './api/workflow';

export const WORKFLOW_RECOVERY_KEY = 'causaltwin.workflow-investigation.v1';

export interface WorkflowRecoveryContext {
  version: 1;
  investigation_id: PersistedInvestigationId;
  dataset_id: string;
  specification_id: string;
  specification_version: string;
}

export interface WorkflowRecoveryStorage {
  getItem(key: string): string | null;
  setItem(key: string, value: string): void;
  removeItem(key: string): void;
}

export type StoredWorkflowRecovery =
  | { status: 'EMPTY' }
  | { status: 'VALID'; context: WorkflowRecoveryContext }
  | { status: 'INVALID'; message: string };

export interface LoadedWorkflowInvestigation {
  investigation: InvestigationSnapshot;
  events: InvestigationEventResponse['events'];
}

export function recoveryContextFor(investigation: InvestigationSnapshot): WorkflowRecoveryContext {
  return {
    version: 1,
    investigation_id: persistedInvestigationId(investigation.investigation_id),
    dataset_id: investigation.dataset_id,
    specification_id: investigation.specification_id,
    specification_version: investigation.specification_version,
  };
}

export function readWorkflowRecovery(storage: WorkflowRecoveryStorage): StoredWorkflowRecovery {
  let raw: string | null;
  try {
    raw = storage.getItem(WORKFLOW_RECOVERY_KEY);
  } catch {
    return { status: 'INVALID', message: 'Browser storage is unavailable; reopen the investigation by ID.' };
  }
  if (raw === null) return { status: 'EMPTY' };

  try {
    const value: unknown = JSON.parse(raw);
    if (!value || typeof value !== 'object' || Array.isArray(value)) throw new Error();
    const item = value as Record<string, unknown>;
    if (item.version !== 1
      || typeof item.investigation_id !== 'string'
      || typeof item.dataset_id !== 'string' || !item.dataset_id.trim()
      || typeof item.specification_id !== 'string' || !item.specification_id.trim()
      || typeof item.specification_version !== 'string' || !item.specification_version.trim()) throw new Error();
    return {
      status: 'VALID',
      context: {
        version: 1,
        investigation_id: persistedInvestigationId(item.investigation_id),
        dataset_id: item.dataset_id,
        specification_id: item.specification_id,
        specification_version: item.specification_version,
      },
    };
  } catch {
    return {
      status: 'INVALID',
      message: 'Saved recovery information is malformed or incomplete. Reopen by persisted investigation ID or create a new investigation.',
    };
  }
}

export function saveWorkflowRecovery(storage: WorkflowRecoveryStorage, context: WorkflowRecoveryContext): void {
  storage.setItem(WORKFLOW_RECOVERY_KEY, JSON.stringify(context));
}

export function clearWorkflowRecovery(storage: WorkflowRecoveryStorage): void {
  storage.removeItem(WORKFLOW_RECOVERY_KEY);
}

export async function loadWorkflowInvestigation(id: PersistedInvestigationId): Promise<LoadedWorkflowInvestigation> {
  const [record, history] = await Promise.all([
    getWorkflowInvestigation(id),
    getWorkflowInvestigationEvents(id),
  ]);
  if (record.investigation.investigation_id !== id || history.investigation_id !== id) {
    throw new Error('The API returned records for a different persisted investigation ID.');
  }
  return { investigation: record.investigation, events: history.events };
}

export function recoveryMatches(context: WorkflowRecoveryContext, investigation: InvestigationSnapshot): boolean {
  return context.investigation_id === investigation.investigation_id
    && context.dataset_id === investigation.dataset_id
    && context.specification_id === investigation.specification_id
    && context.specification_version === investigation.specification_version;
}

export async function createPersistedWorkflowInvestigation(
  storage: WorkflowRecoveryStorage | null,
  request: CreateWorkflowInvestigationRequest,
): Promise<LoadedWorkflowInvestigation & { recovery_saved: boolean }> {
  const created = await createWorkflowInvestigation(request);
  const context = recoveryContextFor(created.investigation);
  // Save as soon as creation succeeds so a later event-history request failure
  // does not lose the only client-side reference to the persisted record.
  let recovery_saved = storage !== null;
  try {
    if (!storage) throw new Error('Browser storage is unavailable.');
    saveWorkflowRecovery(storage, context);
  }
  catch { recovery_saved = false; }
  const loaded = await loadWorkflowInvestigation(context.investigation_id);
  return { ...loaded, recovery_saved };
}

