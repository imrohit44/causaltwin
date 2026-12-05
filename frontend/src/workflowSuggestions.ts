import {
  confirmWorkflowObjective,
  confirmWorkflowOutcome,
  type InvestigationEvent,
  type PersistedInvestigationId,
} from './api/workflow';

export interface PendingWorkflowSuggestion {
  event: InvestigationEvent;
  value: string;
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

