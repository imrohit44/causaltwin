/** Typed client for the durable /api/workflow-investigations API. */

declare const persistedInvestigationIdBrand: unique symbol;
declare const discoveryReportIdBrand: unique symbol;
declare const graphSnapshotIdBrand: unique symbol;
declare const engineerGraphIdBrand: unique symbol;
declare const investigationEventIdBrand: unique symbol;

export type PersistedInvestigationId = string & { readonly [persistedInvestigationIdBrand]: true };
export type DiscoveryReportId = string & { readonly [discoveryReportIdBrand]: true };
export type GraphSnapshotId = string & { readonly [graphSnapshotIdBrand]: true };
export type EngineerGraphId = string & { readonly [engineerGraphIdBrand]: true };
export type InvestigationEventId = string & { readonly [investigationEventIdBrand]: true };

export function persistedInvestigationId(value: string): PersistedInvestigationId {
  if (!/^[A-Za-z_][A-Za-z0-9_.-]*$/.test(value)) {
    throw new Error('Enter a valid persisted investigation ID.');
  }
  return value as PersistedInvestigationId;
}

/** Generic discovery currently names its registered report ID `investigation_id`. */
export function discoveryReportIdFromGenericInvestigationId(value: string): DiscoveryReportId {
  return value as DiscoveryReportId;
}

export type PredictionStatus = 'CONDITIONALLY_PREDICTED' | 'ABSTAINED' | 'UNSUPPORTED';
export type InvestigationStatus = 'DRAFT' | 'ACTIVE' | 'COMPLETE' | 'CLOSED';
export type MappingStatus = 'SUGGESTED' | 'CONFIRMED' | 'REJECTED';

export interface InvestigationVariableMapping {
  source_column: string;
  variable_id: string;
  status: MappingStatus;
  provenance: Record<string, unknown>;
  confirmed_by: string | null;
  confirmed_at: string | null;
}

export interface ObservationalDiscoveryGraphReference {
  kind: 'OBSERVATIONAL_DISCOVERY';
  dataset_id: string;
  dataset_fingerprint: string;
  specification_id: string;
  specification_version: string;
  report_id: DiscoveryReportId;
  snapshot_id: GraphSnapshotId | null;
}

export interface EngineerDeclaredGraphReference {
  kind: 'ENGINEER_DECLARED';
  dataset_id: string;
  dataset_fingerprint: string;
  specification_id: string;
  specification_version: string;
  graph_id: EngineerGraphId;
  graph_version: string;
  graph_fingerprint: string;
}

export type WorkflowGraphReference = ObservationalDiscoveryGraphReference | EngineerDeclaredGraphReference;

/** Identifiers only; lineage is resolved by the backend. Graph kind stays inside the wrapper. */
export interface AttachWorkflowGraphRequest {
  actor: string;
  reference:
    | { kind: 'OBSERVATIONAL_DISCOVERY'; report_id?: DiscoveryReportId; snapshot_id?: GraphSnapshotId }
    | { kind: 'ENGINEER_DECLARED'; graph_id: EngineerGraphId };
}

export interface InvestigationSnapshot {
  investigation_id: PersistedInvestigationId;
  revision: number;
  problem_statement: string;
  dataset_id: string;
  dataset_fingerprint: string;
  specification_id: string;
  specification_version: string;
  confirmed_outcome_variable: string | null;
  confirmed_objective: string | null;
  variable_mappings: InvestigationVariableMapping[];
  selected_graph: WorkflowGraphReference | null;
  status: InvestigationStatus;
  created_at: string;
  updated_at: string;
  provenance: Record<string, unknown>;
  assumptions: string[];
}

export interface InvestigationSnapshotResponse {
  investigation: InvestigationSnapshot;
  revision: number;
}

export type WorkflowEventType =
  | 'INVESTIGATION_CREATED'
  | 'PROBLEM_INTERPRETATION_SUGGESTED'
  | 'OUTCOME_SUGGESTED'
  | 'OUTCOME_CONFIRMED'
  | 'OUTCOME_CHANGED'
  | 'OBJECTIVE_SUGGESTED'
  | 'OBJECTIVE_CONFIRMED'
  | 'OBJECTIVE_CHANGED'
  | 'VARIABLE_MAPPING_SUGGESTED'
  | 'VARIABLE_MAPPING_CONFIRMED'
  | 'GRAPH_SELECTED'
  | 'GRAPH_REPLACED'
  | 'GRAPH_ASSUMPTIONS_CONFIRMED'
  | 'ANALYSIS_RUN_ATTACHED'
  | 'CONDITIONAL_PREDICTION_RUN_RECORDED'
  | 'OBSERVATIONAL_SIMULATION_RUN_RECORDED'
  | 'RECOMMENDATION_EVALUATED'
  | 'VERIFICATION_MEASUREMENT_RECORDED';

export interface InvestigationEvent {
  event_id: InvestigationEventId;
  investigation_id: PersistedInvestigationId;
  revision: number;
  event_type: WorkflowEventType;
  timestamp: string;
  actor: string;
  source: string;
  payload: Record<string, unknown>;
  provenance: Record<string, unknown>;
}

export interface InvestigationEventResponse {
  investigation_id: PersistedInvestigationId;
  events: InvestigationEvent[];
}

export interface WorkflowEventOnlyResponse {
  event: InvestigationEvent;
  state_effect: 'EVENT_ONLY' | string;
}

export interface WorkflowMappingSuggestionResponse extends InvestigationSnapshotResponse {
  suggestion_event: InvestigationEvent | null;
  state_effect: string;
}

export interface AttachWorkflowGraphResponse extends InvestigationSnapshotResponse {
  graph_origin: WorkflowGraphReference['kind'] | null;
}

export interface EngineerDeclaredEdgeRequest {
  source: string;
  target: string;
}

/** Matches POST /api/datasets/{dataset_id}/engineer-graphs exactly. */
export interface EngineerGraphRegistrationRequest {
  graph_id: EngineerGraphId;
  graph_version: string;
  variable_ids: string[];
  edges: EngineerDeclaredEdgeRequest[];
  author: string;
  source: string;
  declared_at: string;
  assumptions: string[];
}

export interface EngineerGraphCompatibilityIssue {
  code: string;
  message: string;
  variable: string | null;
  details: Record<string, unknown>;
}

export interface EngineerGraphRegistrationResponse {
  status: 'REGISTERED';
  declaration: {
    graph_id: EngineerGraphId;
    version: string;
    origin: 'ENGINEER_DECLARED';
    dataset_id: string;
    variables: string[];
    edges: EngineerDeclaredEdgeRequest[];
    dataset_fingerprint: string;
    specification_identifier: string;
    specification_version: string;
    author: string;
    source_reference: string;
    declared_at: string;
    assumptions: string[];
  };
  graph_fingerprint: string;
  compatibility: {
    compatible: boolean;
    dataset_id: string;
    graph_id: EngineerGraphId;
    checked_variables: string[];
    issues: EngineerGraphCompatibilityIssue[];
  };
  limitations: string[];
}

export interface ConditionalPredictionReason {
  code: string;
  message: string;
  variable: string | null;
  details: Record<string, unknown>;
}

export interface ConditionalMechanismDiagnostic {
  variable: string;
  mechanism_type: 'continuous' | 'binary';
  fitting_method: string;
  diagnostics: Record<string, unknown>;
}

/** Complete serialized provider report; diagnostics and provenance remain intact. */
export interface ConditionalPredictionReport {
  status: PredictionStatus;
  provenance: {
    dataset_id: string;
    dataset_fingerprint: string;
    specification_id: string;
    specification_version: string;
    engineer_graph_id: EngineerGraphId;
    engineer_graph_version: string;
    engineer_graph_fingerprint: string;
    graph_origin: 'ENGINEER_DECLARED';
  };
  treatment: string | null;
  outcome: string | null;
  baseline_value: number | null;
  target_value: number | null;
  row_window: { start_row: number; end_row: number } | null;
  row_count: number | null;
  mechanism_diagnostics: ConditionalMechanismDiagnostic[];
  intervention_assigned_nodes: string[];
  regime_diagnostic: Record<string, unknown> | null;
  baseline_outcome: Record<string, unknown> | null;
  target_outcome: Record<string, unknown> | null;
  paired_difference: number | null;
  evidence_classification: string;
  actual_intervention_executed: false;
  uncertainty: {
    parameter_uncertainty_quantified: false;
    graph_uncertainty_quantified: false;
    residual_spread_is_confidence_interval: false;
  };
  reasons: ConditionalPredictionReason[];
  engineer_assumptions: string[];
  model_assumptions: string[];
  limitations: string[];
}

export interface ConditionalPredictionRequest {
  treatment: string;
  outcome: string;
  baseline_value: number;
  target_value: number;
  single_regime_confirmed?: boolean;
  temporal_continuity_confirmed?: boolean;
}

export interface PredictionRunSummary {
  run_id: string;
  investigation_id: PersistedInvestigationId;
  investigation_revision: number;
  dataset_id: string;
  dataset_fingerprint: string;
  specification_id: string;
  specification_version: string;
  graph_id: EngineerGraphId;
  graph_version: string;
  graph_fingerprint: string;
  graph_origin: 'ENGINEER_DECLARED';
  treatment: string | null;
  outcome: string | null;
  baseline_value: number | null;
  target_value: number | null;
  created_at: string;
  report_fingerprint: string;
}

export interface ConditionalPredictionRun extends PredictionRunSummary {
  report: ConditionalPredictionReport;
}

export type ObservationalSimulationStatus = 'SIMULATED' | 'ABSTAINED' | 'UNSUPPORTED';

/** Native ModelBasedSimulationReport.to_dict() payload; fields are not remapped. */
export interface ModelBasedSimulationReport {
  status: ObservationalSimulationStatus;
  treatment: string;
  outcome: string;
  target_value: number;
  baseline_value: number;
  reasons: string[];
  baseline_outcome: Record<string, unknown> | null;
  intervention_outcome: Record<string, unknown> | null;
  estimated_difference: number | null;
  paired_difference_distribution: Record<string, unknown> | null;
  uncertainty: Record<string, unknown> | null;
  mechanisms: Record<string, unknown>[];
  graph_provenance: Record<string, unknown> | null;
  identification: Record<string, unknown> | null;
  support_gate: Record<string, unknown> | null;
  simulation_metadata: Record<string, unknown> | null;
  assumptions: string[];
  limitations: string[];
  actual_intervention_executed: false;
  [key: string]: unknown;
}

export interface ObservationalSimulationRun {
  run_id: string;
  prediction_kind: 'OBSERVATIONAL_MODEL_SIMULATION';
  graph_origin: 'OBSERVATIONAL_DISCOVERY';
  investigation_id: PersistedInvestigationId;
  investigation_revision: number;
  dataset_id: string;
  dataset_fingerprint: string;
  specification_id: string;
  specification_version: string;
  discovery_report_id: DiscoveryReportId;
  graph_snapshot_id: GraphSnapshotId | null;
  /** Null only for pre-v2 records whose execution graph was never fingerprinted. */
  graph_fingerprint: string | null;
  graph_fingerprint_status: 'AVAILABLE' | 'UNAVAILABLE_LEGACY';
  status: ObservationalSimulationStatus;
  created_at: string;
  report: ModelBasedSimulationReport;
  report_fingerprint: string;
}

export type WorkflowPredictionRun =
  | { kind: 'OBSERVATIONAL_SIMULATION'; run: ObservationalSimulationRun }
  | { kind: 'ENGINEER_DECLARED_CONDITIONAL'; run: ConditionalPredictionRun };

export interface EngineerCreatePredictionRunResponse {
  kind: 'ENGINEER_DECLARED_CONDITIONAL';
  recording_status: 'RECORDED';
  run_id: string;
  investigation_id: PersistedInvestigationId;
  report_status: PredictionStatus;
  report_fingerprint: string;
  run: ConditionalPredictionRun;
  reconciliation_required: false;
  reconciliation_path: null;
  message: string | null;
  real_world_outcome_verified: false;
}

export interface ObservationalCreatePredictionRunResponse {
  kind: 'OBSERVATIONAL_SIMULATION';
  recording_status: 'RECORDED';
  run_id: string;
  investigation_id: PersistedInvestigationId;
  report_status: ObservationalSimulationStatus;
  report_fingerprint: string;
  run: ObservationalSimulationRun;
  reconciliation_required: false;
  reconciliation_path: null;
  message: string | null;
  real_world_outcome_verified: false;
}

export type CreatePredictionRunResponse = EngineerCreatePredictionRunResponse | ObservationalCreatePredictionRunResponse;

export interface PartialReconciliationResponse {
  recording_status: 'PARTIAL_FAILURE';
  kind?: WorkflowPredictionRun['kind'];
  run_id: string;
  investigation_id: PersistedInvestigationId;
  report_status?: PredictionStatus | ObservationalSimulationStatus;
  report_fingerprint?: string;
  reconciliation_required: true;
  reconciliation_path?: string | null;
  message: string | null;
}

export interface PredictionRunListResponse {
  investigation_id: PersistedInvestigationId;
  runs: WorkflowPredictionRun[];
}

export type PredictionRunResponse = WorkflowPredictionRun;

export interface ReconcilePredictionRunResponse {
  recording_status: 'RECORDED';
  kind: WorkflowPredictionRun['kind'];
  run_id: string;
  investigation_id: PersistedInvestigationId;
  report_status: PredictionStatus | ObservationalSimulationStatus;
  report_fingerprint: string;
  reconciliation_required: false;
  message: string | null;
}

export interface WorkflowErrorDetail {
  code?: string;
  message?: string;
  [key: string]: unknown;
}

export class WorkflowApiError extends Error {
  readonly details: unknown;

  constructor(readonly status: number, readonly payload: unknown) {
    const detail = payload && typeof payload === 'object' && 'detail' in payload
      ? (payload as { detail?: unknown }).detail
      : payload;
    const message = detail && typeof detail === 'object' && 'message' in detail
      ? String((detail as WorkflowErrorDetail).message)
      : typeof detail === 'string' ? detail : `Workflow API request failed with HTTP ${status}.`;
    super(message);
    this.name = 'WorkflowApiError';
    this.details = detail;
  }
}

/** HTTP 202 means the report is durable but its history event needs reconciliation. */
export class WorkflowPartialFailureError extends WorkflowApiError {
  declare readonly payload: PartialReconciliationResponse;

  constructor(payload: PartialReconciliationResponse) {
    super(202, { detail: { code: 'prediction_event_pending', message: payload.message }, ...payload });
    this.name = 'WorkflowPartialFailureError';
    this.payload = payload;
  }
}

async function requestWorkflow<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: { 'Content-Type': 'application/json', ...init?.headers },
  });
  const raw = await response.text();
  let body: unknown;
  try { body = raw ? JSON.parse(raw) : null; } catch { body = raw; }

  if (response.status === 202 && isPartialFailure(body)) {
    throw new WorkflowPartialFailureError(body);
  }
  if (!response.ok) throw new WorkflowApiError(response.status, body);
  return body as T;
}

function isPartialFailure(value: unknown): value is PartialReconciliationResponse {
  return Boolean(value && typeof value === 'object'
    && (value as { recording_status?: unknown }).recording_status === 'PARTIAL_FAILURE'
    && typeof (value as { run_id?: unknown }).run_id === 'string');
}

const idPath = (id: string) => encodeURIComponent(id);
const base = '/api/workflow-investigations';
const json = (method: 'POST' | 'PUT', body: unknown): RequestInit => ({ method, body: JSON.stringify(body) });

export interface CreateWorkflowInvestigationRequest {
  dataset_id: string;
  problem_statement: string;
  assumptions?: string[];
  actor?: string;
}

export function createWorkflowInvestigation(body: CreateWorkflowInvestigationRequest): Promise<InvestigationSnapshotResponse> {
  return requestWorkflow(base, json('POST', body));
}

export function getWorkflowInvestigation(id: PersistedInvestigationId): Promise<InvestigationSnapshotResponse> {
  return requestWorkflow(`${base}/${idPath(id)}`);
}

export function getWorkflowInvestigationEvents(id: PersistedInvestigationId): Promise<InvestigationEventResponse> {
  return requestWorkflow(`${base}/${idPath(id)}/events`);
}

export interface SuggestWorkflowObjectiveRequest { objective: string; actor?: string }
export interface ConfirmWorkflowObjectiveRequest extends SuggestWorkflowObjectiveRequest {
  suggestion_event_id: InvestigationEventId;
  confirmed_at: string;
}
export interface SuggestWorkflowOutcomeRequest { outcome_variable: string; actor?: string }
export interface ConfirmWorkflowOutcomeRequest extends SuggestWorkflowOutcomeRequest {
  suggestion_event_id: InvestigationEventId;
  confirmed_at: string;
}
export interface SuggestWorkflowVariableMappingRequest { source_column: string; variable_id: string; actor?: string }
export interface ConfirmWorkflowVariableMappingRequest extends SuggestWorkflowVariableMappingRequest {
  suggestion_event_id: InvestigationEventId;
  confirmed_at: string;
}

export function suggestWorkflowObjective(id: PersistedInvestigationId, body: SuggestWorkflowObjectiveRequest): Promise<WorkflowEventOnlyResponse> {
  return requestWorkflow(`${base}/${idPath(id)}/objective-suggestions`, json('POST', body));
}

export function confirmWorkflowObjective(id: PersistedInvestigationId, body: ConfirmWorkflowObjectiveRequest): Promise<InvestigationSnapshotResponse> {
  return requestWorkflow(`${base}/${idPath(id)}/objective-confirmations`, json('POST', body));
}

export function suggestWorkflowOutcome(id: PersistedInvestigationId, body: SuggestWorkflowOutcomeRequest): Promise<WorkflowEventOnlyResponse> {
  return requestWorkflow(`${base}/${idPath(id)}/outcome-suggestions`, json('POST', body));
}

export function confirmWorkflowOutcome(id: PersistedInvestigationId, body: ConfirmWorkflowOutcomeRequest): Promise<InvestigationSnapshotResponse> {
  return requestWorkflow(`${base}/${idPath(id)}/outcome-confirmations`, json('POST', body));
}

export function suggestWorkflowVariableMapping(id: PersistedInvestigationId, body: SuggestWorkflowVariableMappingRequest): Promise<WorkflowMappingSuggestionResponse> {
  return requestWorkflow(`${base}/${idPath(id)}/variable-mapping-suggestions`, json('POST', body));
}

export function confirmWorkflowVariableMapping(id: PersistedInvestigationId, body: ConfirmWorkflowVariableMappingRequest): Promise<InvestigationSnapshotResponse> {
  return requestWorkflow(`${base}/${idPath(id)}/variable-mapping-confirmations`, json('POST', body));
}

export function attachWorkflowGraph(id: PersistedInvestigationId, body: AttachWorkflowGraphRequest): Promise<AttachWorkflowGraphResponse> {
  return requestWorkflow(`${base}/${idPath(id)}/graph`, json('PUT', body));
}

export function registerWorkflowEngineerGraph(
  datasetId: string,
  body: EngineerGraphRegistrationRequest,
): Promise<EngineerGraphRegistrationResponse> {
  return requestWorkflow(`/api/datasets/${idPath(datasetId)}/engineer-graphs`, json('POST', body));
}

export function createWorkflowPredictionRun(
  id: PersistedInvestigationId,
  body: ConditionalPredictionRequest,
): Promise<CreatePredictionRunResponse> {
  return requestWorkflow(`${base}/${idPath(id)}/prediction-runs`, json('POST', body));
}

export function listWorkflowPredictionRuns(id: PersistedInvestigationId): Promise<PredictionRunListResponse> {
  return requestWorkflow(`${base}/${idPath(id)}/prediction-runs`);
}

export function getWorkflowPredictionRun(id: PersistedInvestigationId, runId: string): Promise<PredictionRunResponse> {
  return requestWorkflow(`${base}/${idPath(id)}/prediction-runs/${idPath(runId)}`);
}

export interface ReconcileWorkflowPredictionRunRequest { actor?: string }

export function reconcileWorkflowPredictionRun(
  id: PersistedInvestigationId,
  runId: string,
  body: ReconcileWorkflowPredictionRunRequest = {},
): Promise<ReconcilePredictionRunResponse> {
  return requestWorkflow(`${base}/${idPath(id)}/prediction-runs/${idPath(runId)}/reconcile`, json('POST', body));
}
