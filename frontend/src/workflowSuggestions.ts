import {
  confirmWorkflowObjective,
  confirmWorkflowOutcome,
  confirmWorkflowVariableMapping,
  type InvestigationEvent,
  type PersistedInvestigationId,
} from './api/workflow';

export interface PendingWorkflowSuggestion {
  event: InvestigationEvent;
  value: string;
}

export interface SuggestedVariableMapping {
  source_column: string;
  variable_id: string;
}

function pending(events: InvestigationEvent[], eventType: string, field: string): PendingWorkflowSuggestion[] {
  const consumed = new Set(events
    .map(event => event.provenance.suggestion_event_id)
    .filter((value): value is string => typeof value === 'string'));
  return events.flatMap(event => {
    const value = event.payload[field];
    return event.event_type === eventType && !consumed.has(event.event_id) && typeof value === 'string'
      ? [{ event, value }]
      : [];
  });
}

export function pendingObjectiveSuggestions(events: InvestigationEvent[]): PendingWorkflowSuggestion[] {
  return pending(events, 'OBJECTIVE_SUGGESTED', 'objective_suggestion');
}

export function pendingOutcomeSuggestions(events: InvestigationEvent[]): PendingWorkflowSuggestion[] {
  return pending(events, 'OUTCOME_SUGGESTED', 'outcome_variable');
}

export interface PendingMappingSuggestion {
  event: InvestigationEvent;
  mapping: SuggestedVariableMapping;
}

export function pendingVariableMappingSuggestions(events: InvestigationEvent[]): PendingMappingSuggestion[] {
  const consumed = new Set(events
    .map(event => event.provenance.suggestion_event_id)
    .filter((value): value is string => typeof value === 'string'));
  return events.flatMap(event => {
    const mapping = event.payload.mapping;
    if (event.event_type !== 'VARIABLE_MAPPING_SUGGESTED' || consumed.has(event.event_id)
      || !mapping || typeof mapping !== 'object') return [];
    const value = mapping as Record<string, unknown>;
    if (value.status !== 'SUGGESTED' || typeof value.source_column !== 'string' || typeof value.variable_id !== 'string') return [];
    return [{ event, mapping: { source_column: value.source_column, variable_id: value.variable_id } }];
  });
}

export function appendSuggestionEvent(events: InvestigationEvent[], event: InvestigationEvent): InvestigationEvent[] {
  return [...events.filter(item => item.event_id !== event.event_id), event]
    .sort((left, right) => left.revision - right.revision || left.timestamp.localeCompare(right.timestamp));
}

/** A reusable in-flight guard for buttons/forms that must not submit twice. */
export function createWorkflowSubmissionGate(): (operation: () => Promise<void>) => Promise<boolean> {
  let inFlight = false;
  return async operation => {
    if (inFlight) return false;
    inFlight = true;
    try {
      await operation();
      return true;
    } finally {
      inFlight = false;
    }
  };
}

export async function confirmObjectiveSuggestion(
  investigationId: PersistedInvestigationId,
  suggestion: PendingWorkflowSuggestion,
  confirmedAt: string,
  refresh: () => Promise<void>,
): Promise<void> {
  await confirmWorkflowObjective(investigationId, {
    objective: suggestion.value,
    suggestion_event_id: suggestion.event.event_id,
    confirmed_at: confirmedAt,
    actor: 'user',
  });
  await refresh();
}

export async function confirmOutcomeSuggestion(
  investigationId: PersistedInvestigationId,
  suggestion: PendingWorkflowSuggestion,
  confirmedAt: string,
  refresh: () => Promise<void>,
): Promise<void> {
  await confirmWorkflowOutcome(investigationId, {
    outcome_variable: suggestion.value,
    suggestion_event_id: suggestion.event.event_id,
    confirmed_at: confirmedAt,
    actor: 'user',
  });
  await refresh();
}

export async function confirmVariableMappingSuggestion(
  investigationId: PersistedInvestigationId,
  suggestion: PendingMappingSuggestion,
  confirmedAt: string,
  refresh: () => Promise<void>,
): Promise<void> {
  await confirmWorkflowVariableMapping(investigationId, {
    source_column: suggestion.mapping.source_column,
    variable_id: suggestion.mapping.variable_id,
    suggestion_event_id: suggestion.event.event_id,
    confirmed_at: confirmedAt,
    actor: 'user',
  });
  await refresh();
}

