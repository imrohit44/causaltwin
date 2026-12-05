import type {
  InvestigationEvent,
  InvestigationSnapshot,
  WorkflowPredictionRun,
} from './api/workflow';

export interface PredictionReadiness {
  ready: boolean;
  reasons: string[];
  treatmentOptions: string[];
  confirmedMappings: Array<{ source_column: string; variable_id: string }>;
}

export type PredictionHistoryState = 'LOADING' | 'ERROR' | 'EMPTY' | 'READY';

export function predictionHistoryState(loading: boolean, error: string, runs: WorkflowPredictionRun[]): PredictionHistoryState {
  if (loading) return 'LOADING';
  if (error) return 'ERROR';
  return runs.length ? 'READY' : 'EMPTY';
}

export function predictionErrorText(error: unknown): string {
  if (error instanceof TypeError) return 'Could not reach the CausalTwin API. Check the connection and try again.';
  if (error instanceof Error) {
    const status = (error as Error & { status?: number }).status;
    return status ? `HTTP ${status}: ${error.message}` : error.message;
  }
  return String(error);
}

export function createPredictionSubmissionGate(): (operation: () => Promise<void>) => Promise<boolean> {
  let inFlight = false;
  return async operation => {
    if (inFlight) return false;
    inFlight = true;
    try { await operation(); return true; }
    finally { inFlight = false; }
  };
}

export function predictionReadiness(investigation: InvestigationSnapshot): PredictionReadiness {
  const confirmedMappings = investigation.variable_mappings
    .filter(mapping => mapping.status === 'CONFIRMED'
      && mapping.source_column.trim() !== '' && mapping.variable_id.trim() !== '')
    .map(({ source_column, variable_id }) => ({ source_column, variable_id }));
  const outcome = investigation.confirmed_outcome_variable;
  const outcomeMapped = Boolean(outcome && confirmedMappings.some(mapping => mapping.variable_id === outcome));
  const treatmentOptions = [...new Set(confirmedMappings
    .map(mapping => mapping.variable_id)
    .filter(variable => variable !== outcome))];
  const reasons: string[] = [];
  if (!investigation.selected_graph) reasons.push('Attach an observational or engineer-declared graph first.');
  if (!investigation.confirmed_objective?.trim()) reasons.push('Confirm the investigation objective first.');
  if (!outcome?.trim()) reasons.push('Confirm an outcome variable first.');
  if (!confirmedMappings.length || !outcomeMapped || !treatmentOptions.length) {
    reasons.push('Confirm variable mappings for the outcome and at least one distinct treatment first.');
  }
  return { ready: reasons.length === 0, reasons, treatmentOptions, confirmedMappings };
}

export function runKindLabel(run: WorkflowPredictionRun): string {
  return run.kind === 'OBSERVATIONAL_SIMULATION'
    ? 'Observational model-based simulation'
    : 'Engineer-declared conditional prediction';
}

export function runNativeStatus(run: WorkflowPredictionRun): string {
  return run.kind === 'OBSERVATIONAL_SIMULATION' ? run.run.status : run.run.report.status;
}

export function runOutcomeSummary(run: WorkflowPredictionRun): string {
  if (run.kind === 'OBSERVATIONAL_SIMULATION') {
    const { baseline_outcome: baseline, intervention_outcome: target, estimated_difference: difference } = run.run.report;
    if (baseline === null || target === null || difference === null) return 'Outcome summary unavailable';
    return `Baseline ${JSON.stringify(baseline)} · target ${JSON.stringify(target)} · difference ${difference}`;
  }
  const { baseline_outcome: baseline, target_outcome: target, paired_difference: difference } = run.run.report;
  if (baseline === null || target === null || difference === null) return 'Outcome summary unavailable';
  return `Baseline ${JSON.stringify(baseline)} · target ${JSON.stringify(target)} · difference ${difference}`;
}

export function runHasHistoryEvent(run: WorkflowPredictionRun, events: InvestigationEvent[]): boolean {
  const expectedType = run.kind === 'OBSERVATIONAL_SIMULATION'
    ? 'OBSERVATIONAL_SIMULATION_RUN_RECORDED'
    : 'CONDITIONAL_PREDICTION_RUN_RECORDED';
  return events.some(event => event.event_type === expectedType && event.payload.run_id === run.run.run_id);
}

export interface PredictionReportView {
  kindLabel: string;
  status: string;
  treatment: string | null;
  outcome: string | null;
  baseline: unknown | null;
  target: unknown | null;
  difference: number | null;
  graphOrigin: string;
  graphReference: string;
  graphSnapshotId: string | null;
  graphFingerprint: string | null;
  graphFingerprintStatus: 'AVAILABLE' | 'UNAVAILABLE_LEGACY';
  reasons: string[];
  diagnostics: Array<{ label: string; value: unknown }>;
  assumptions: Array<{ label: string; values: string[] }>;
  limitations: string[];
}

/** Display data without translating either provider's status or report vocabulary. */
export function predictionReportView(item: WorkflowPredictionRun): PredictionReportView {
  if (item.kind === 'OBSERVATIONAL_SIMULATION') {
    const run = item.run;
    const report = run.report;
    return {
      kindLabel: runKindLabel(item), status: report.status,
      treatment: report.treatment, outcome: report.outcome,
      baseline: report.baseline_outcome, target: report.intervention_outcome,
      difference: report.estimated_difference, graphOrigin: run.graph_origin,
      graphReference: run.discovery_report_id, graphFingerprint: run.graph_fingerprint,
      graphSnapshotId: run.graph_snapshot_id,
      graphFingerprintStatus: run.graph_fingerprint_status,
      reasons: report.reasons,
      diagnostics: [
        { label: 'Graph provenance', value: report.graph_provenance },
        { label: 'Identification diagnostic (as returned)', value: report.identification },
        { label: 'Support diagnostics', value: report.support_gate },
        { label: 'Fitted mechanisms and diagnostics', value: report.mechanisms },
        { label: 'Uncertainty information', value: report.uncertainty },
        { label: 'Paired output distribution (not necessarily an interval)', value: report.paired_difference_distribution },
        { label: 'Simulation metadata', value: report.simulation_metadata },
      ],
      assumptions: [{ label: 'Assumptions', values: report.assumptions }],
      limitations: report.limitations,
    };
  }
  const run = item.run;
  const report = run.report;
  return {
    kindLabel: runKindLabel(item), status: report.status,
    treatment: report.treatment, outcome: report.outcome,
    baseline: report.baseline_outcome, target: report.target_outcome,
    difference: report.paired_difference, graphOrigin: run.graph_origin,
    graphReference: run.graph_id, graphFingerprint: run.graph_fingerprint,
    graphSnapshotId: null,
    graphFingerprintStatus: 'AVAILABLE',
    reasons: report.reasons.map(reason => `${reason.code}: ${reason.message}`),
    diagnostics: [
      { label: 'Mechanism diagnostics', value: report.mechanism_diagnostics },
      { label: 'Regime diagnostic', value: report.regime_diagnostic },
      { label: 'Uncertainty information', value: report.uncertainty },
    ],
    assumptions: [
      { label: 'Engineer-declared assumptions', values: report.engineer_assumptions },
      { label: 'Model assumptions', values: report.model_assumptions },
    ],
    limitations: report.limitations,
  };
}

export function isNativeRunEnvelope(value: WorkflowPredictionRun, investigationId: string): boolean {
  if (!value || !value.run || value.run.investigation_id !== investigationId) return false;
  if (value.kind === 'OBSERVATIONAL_SIMULATION') {
    return value.run.prediction_kind === 'OBSERVATIONAL_MODEL_SIMULATION'
      && value.run.graph_origin === 'OBSERVATIONAL_DISCOVERY'
      && value.run.status === value.run.report?.status
      && ['SIMULATED', 'ABSTAINED', 'UNSUPPORTED'].includes(value.run.status);
  }
  if (value.kind === 'ENGINEER_DECLARED_CONDITIONAL') {
    return value.run.graph_origin === 'ENGINEER_DECLARED'
      && value.run.report?.provenance?.graph_origin === 'ENGINEER_DECLARED'
      && value.run.graph_id === value.run.report.provenance.engineer_graph_id
      && value.run.graph_fingerprint === value.run.report.provenance.engineer_graph_fingerprint
      && ['CONDITIONALLY_PREDICTED', 'ABSTAINED', 'UNSUPPORTED'].includes(value.run.report.status);
  }
  return false;
}

