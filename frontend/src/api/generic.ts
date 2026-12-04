export type VariableRole = 'observed' | 'actionable' | 'outcome' | 'ignored';
export type VariableDataType = 'continuous' | 'binary' | 'categorical' | 'integer_count';

export interface VariableSpecification {
  identifier: string;
  display_name: string;
  roles: VariableRole[];
  data_type: VariableDataType;
  unit?: string | null;
  description?: string | null;
  validation?: {
    minimum?: number | null;
    maximum?: number | null;
    allowed_values?: Array<string | number | boolean> | null;
    nullable?: boolean;
  } | null;
  required: boolean;
  discovery_eligible: boolean;
  estimation_eligible: boolean;
  intervention_eligible: boolean;
}

export interface DatasetSpecification {
  identifier: string;
  version: string;
  domain_identifier: string;
  variables: VariableSpecification[];
  time?: {
    timestamp_column?: string | null;
    use_index?: boolean;
    timezone?: string | null;
    expected_cadence?: number | null;
    cadence_unit?: string | null;
    ordering_policy?: 'require_monotonic' | 'sort' | 'unordered';
    duplicate_timestamp_policy?: 'reject' | 'allow' | 'aggregate';
    gap_handling_policy?: 'allow' | 'warn' | 'reject' | 'resample';
  } | null;
  events?: {
    event_timestamp_field: string; event_type_field: string; affected_variable_field?: string | null;
    entity_field?: string | null; event_id_field?: string | null; attributes_field?: string | null;
    timezone?: string | null; ordering_policy?: 'preserve' | 'require_monotonic' | 'sort';
    schema: Array<{ identifier: string; data_type: string; required: boolean; description?: string | null }>;
  } | null;
  metadata?: Record<string, unknown>;
  domain_config?: Record<string, unknown>;
}

export interface GenericIngestionResponse {
  dataset_id: string;
  source: 'user_uploaded_generic';
  filename: string;
  specification: DatasetSpecification;
  row_count: number;
  column_count: number;
  columns: string[];
  dtypes: Record<string, string>;
  preview: Array<Record<string, unknown>>;
  dataset_fingerprint: string;
  validation: {
    status: string;
    errors: Array<Record<string, unknown>>;
    warnings: Array<Record<string, unknown>>;
    unmapped_columns: string[];
  };
  timestamp_availability: Record<string, unknown>;
  declared_variables: Array<VariableSpecification & { present: boolean }>;
  capability_assessment: {
    schema_valid: boolean;
    available_roles: string[];
    operations: Record<string, { status: string; reasons: string[] }>;
    reasons: string[];
    scope_note: string;
  };
  unsupported_operations_or_missing_evidence: Array<{
    operation: string;
    status: string;
    reasons: string[];
  }>;
  event_ingestion: { status: string; reason?: string };
  simulator_context_available: boolean;
  limitations: string[];
}

export interface EventIngestionResponse {
  status: string; dataset_id: string; event_stream_id: string; dataset_fingerprint: string;
  specification_identifier: string; specification_version: string; event_stream_fingerprint: string;
  filename: string; record_count: number; columns: string[]; timezone: string;
  ordering_policy: string; duplicate_policy: string; preview: Array<Record<string, unknown>>;
  measurement_data_modified: boolean; limitations: string[];
}

export interface EventAlignmentResponse {
  status: string; dataset_id: string; event_stream_id: string; provenance: Record<string, unknown>;
  measurement_window: Record<string, unknown>; windows: Array<{ window_start: string; window_end: string; event_count: number; event_counts_by_type: Record<string, number>; source_rows: number[] }>;
  outside_measurement_range_count: number; outside_measurement_range_events: Array<Record<string, unknown>>;
  input_event_count: number; aligned_event_count: number; causal_features_created: boolean; limitations: string[];
}

export interface GraphSnapshotResponse {
  snapshot_id: string; status: string; series_id: string | null; dataset_id: string;
  dataset_fingerprint: string; specification_identifier: string; specification_version: string;
  window_start_row: number; window_end_row: number; window: { start_row: number; end_row: number; timestamps?: unknown };
  method: 'fci_kci' | 'pc_fisherz'; selected_variables: string[];
  variable_metadata: GenericInvestigationResponse['selected_variables'];
  discovery_configuration: Record<string, unknown>; assumptions: string[]; warnings: string[]; limitations: string[];
  failure_reasons: string[]; investigation_id: string | null; report_reference: string | null;
  graph: null | { status: string; variables: string[]; edges: GraphEdge[]; endpoint_semantics?: Record<string, string> };
  discovery_report: Record<string, unknown> | null; created_at: string;
}

export interface GraphSnapshotListResponse { dataset_id: string; series_id: string | null; snapshot_count: number; snapshots: GraphSnapshotResponse[] }
export interface GraphSnapshotComparisonResponse {
  status: 'COMPARABLE' | 'NOT_COMPARABLE' | string; comparable: boolean; reasons: string[];
  shared_variables: string[]; shared_variable_count: number; variables_only_in_earlier: string[]; variables_only_in_later: string[];
  edge_set_jaccard: number | null; edge_changes: Array<{ variables: string[]; category: 'PERSISTENT' | 'APPEARED' | 'DISAPPEARED' | 'ORIENTATION_CHANGED' | string; earlier: Record<string, unknown> | null; later: Record<string, unknown> | null; interpretation?: string | null }>;
  edge_change_counts: Record<string, number>; background_knowledge_provenance: Record<string, unknown>;
}

export interface GraphEdge {
  source: string;
  target: string;
  source_endpoint: 'TAIL' | 'ARROW' | 'CIRCLE';
  target_endpoint: 'TAIL' | 'ARROW' | 'CIRCLE';
  notation: string;
  [key: string]: unknown;
}

export interface GenericInvestigationResponse {
  status: string;
  investigation_id: string | null;
  dataset_id: string;
  specification_version: string;
  dataset_fingerprint: string;
  selected_variables: Array<{
    identifier: string;
    display_name: string;
    data_type: VariableDataType;
    unit?: string | null;
    roles: VariableRole[];
  }>;
  excluded_variables: string[];
  window: { start_row: number; end_row: number; temporal_axis_declared: boolean; timestamps?: unknown };
  method: 'fci_kci' | 'pc_fisherz';
  discovery_configuration?: Record<string, unknown>;
  assumptions?: string[];
  capability_warnings?: string[];
  limitations?: string[];
  graph: null | {
    status: string;
    variables: string[];
    edges: GraphEdge[];
    endpoint_semantics?: Record<string, string>;
  };
  unsupported_types?: Array<{ identifier: string; data_type: string }>;
  [key: string]: unknown;
}

export interface GenericEffectResponse {
  status: string;
  dataset_id: string;
  investigation_id: string;
  specification_identifier: string;
  specification_version: string;
  dataset_fingerprint: string;
  treatment: { identifier: string; display_name: string; data_type: string; unit?: string | null };
  outcome: { identifier: string; display_name: string; data_type: string; unit?: string | null };
  identification: { status: string; reasoning?: string[]; adjustment_set?: string[]; [key: string]: unknown };
  estimation: { status: string; reason?: string; estimated_effect?: number | null; ci_lower?: number | null; ci_upper?: number | null; diagnostics?: Record<string, unknown>; reasoning?: string[]; limitations?: string[]; [key: string]: unknown };
  effect: null | { estimated_effect?: number; estimated_target_mean?: number; estimated_baseline_mean?: number; ci_lower?: number | null; ci_upper?: number | null; effect_unit?: string | null; estimator_name?: string; bootstrap_method?: string | null };
  adjustment_set: string[];
  support_and_positivity: Record<string, unknown>;
  assumptions: string[];
  limitations: string[];
  evidence_classification: string;
  graph?: { status: string; variables: string[]; edges: GraphEdge[] };
}

export interface GenericSimulationResponse {
  status: 'SIMULATED' | 'UNSUPPORTED' | 'ABSTAINED' | string;
  reasons: string[];
  treatment: string;
  outcome: string;
  target_value: number;
  baseline_value: number;
  baseline_outcome: Record<string, number> | null;
  intervention_outcome: Record<string, number> | null;
  estimated_difference: number | null;
  paired_difference_distribution?: Record<string, unknown> | null;
  uncertainty?: Record<string, unknown> | null;
  mechanisms: Array<Record<string, unknown>>;
  graph_provenance?: Record<string, unknown> | null;
  identification?: Record<string, unknown> | null;
  support_gate?: Record<string, unknown> | null;
  simulation_metadata?: Record<string, unknown> | null;
  assumptions: string[];
  limitations: string[];
  actual_intervention_executed: false;
  dataset_id: string;
  investigation_id: string;
  dataset_fingerprint: string;
  specification_version: string;
  outcome_unit?: string | null;
  estimated_difference_unit?: string | null;
  analysis_window: { start_row: number; end_row: number };
  evidence_classification: string;
  [key: string]: unknown;
}

export interface CandidateResult {
  candidate_value: number;
  cost: number;
  cost_rank: number;
  simulation_status: string;
  feasible: boolean | null;
  predicted_outcome: Record<string, number> | null;
  baseline_outcome: Record<string, number> | null;
  estimated_difference_from_baseline: number | null;
  rejection_reasons: string[];
  simulation_report: GenericSimulationResponse | null;
}

export interface GenericRecommendationResponse {
  status: 'RECOMMENDED' | 'NO_FEASIBLE_CANDIDATE' | 'ABSTAINED' | string;
  treatment: string;
  outcome: string;
  baseline_value: number;
  goal: 'AT_MOST' | 'AT_LEAST';
  outcome_threshold: number;
  candidate_results: CandidateResult[];
  selected_candidate: null | {
    candidate_value: number;
    cost: number;
    cost_rank: number;
    predicted_outcome: Record<string, number>;
    estimated_difference_from_baseline: number | null;
  };
  closest_candidate?: Record<string, unknown> | null;
  baseline_outcome: Record<string, number> | null;
  abstention_reasons: string[];
  provenance: Record<string, unknown>;
  graph_provenance?: Record<string, unknown> | null;
  mechanisms: Array<Record<string, unknown>>;
  assumptions: string[];
  limitations: string[];
  policy_statement: string;
  cost_definition: string;
  tie_breaker: string;
  treatment_unit?: string | null;
  outcome_unit?: string | null;
  [key: string]: unknown;
}

export class GenericApiError extends Error {
  constructor(readonly status: number, readonly payload: unknown) {
    super(`Request failed with HTTP ${status}.`);
    this.name = 'GenericApiError';
  }
}

export function apiErrorMessage(error: unknown): string {
  if (error instanceof GenericApiError) {
    const detail = (error.payload as { detail?: unknown } | null)?.detail ?? error.payload;
    if (typeof detail === 'string') return detail;
    if (Array.isArray(detail)) return detail.map(item => {
      const entry = item as { loc?: unknown[]; msg?: string };
      const location = Array.isArray(entry.loc) ? entry.loc.filter(part => part !== 'body').join(' → ') : '';
      return location ? `${location}: ${entry.msg ?? 'Invalid value'}` : entry.msg ?? 'Invalid request value.';
    }).join('; ');
    if (detail && typeof detail === 'object') {
      const item = detail as { message?: string; issues?: Array<{ row?: number; column?: string; code?: string; message?: string }> };
      const issueText = item.issues?.map(issue =>
        `${issue.column ?? 'CSV'}${issue.row ? `, row ${issue.row}` : ''}: ${issue.message ?? issue.code ?? 'invalid value'}`,
      ).join('; ');
      if (issueText) return `${item.message ?? 'The dataset could not be loaded.'} ${issueText}`;
      if (item.message) return item.message;
    }
    return `The local API returned HTTP ${error.status}.`;
  }
  if (error instanceof TypeError) return 'Could not reach the local CausalTwin API. Check that the backend is running.';
  return error instanceof Error ? error.message : String(error);
}

async function request<T>(url: string, init?: RequestInit): Promise<T> {
  const form = init?.body instanceof FormData;
  const response = await fetch(url, {
    ...init,
    headers: form ? init?.headers : { 'Content-Type': 'application/json', ...init?.headers },
  });
  const raw = await response.text();
  let body: unknown;
  try { body = raw ? JSON.parse(raw) : null; } catch { body = raw; }
  if (!response.ok) throw new GenericApiError(response.status, body);
  return body as T;
}

export async function ingestGenericCsv(
  file: File,
  specificationJson: string,
  options: { selectedOutcome?: string; selectedTreatment?: string; discoveryMethod?: 'fci_kci' | 'pc_fisherz' },
): Promise<GenericIngestionResponse> {
  const form = new FormData();
  form.append('file', file);
  form.append('specification_json', specificationJson);
  if (options.selectedOutcome) form.append('selected_outcome', options.selectedOutcome);
  if (options.selectedTreatment) form.append('selected_treatment', options.selectedTreatment);
  form.append('requested_operations_json', JSON.stringify(['discovery', 'estimation', 'intervention', 'temporal_analysis', 'event_ingestion', 'event_alignment', 'event_analysis', 'recommendation']));
  form.append('discovery_method', options.discoveryMethod ?? 'fci_kci');
  return request('/api/datasets/ingest', { method: 'POST', body: form });
}

export async function ingestGenericEventCsv(datasetId: string, file: File, specification: NonNullable<DatasetSpecification['events']>): Promise<EventIngestionResponse> {
  const form = new FormData(); form.append('file', file); form.append('event_schema_json', JSON.stringify(specification));
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/events/ingest`, { method: 'POST', body: form });
}

export function alignGenericEvents(datasetId: string, body: { event_stream_id: string; window_seconds: number; start_row?: number; end_row?: number }): Promise<EventAlignmentResponse> {
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/events/align`, { method: 'POST', body: JSON.stringify(body) });
}

export function createGraphSnapshots(datasetId: string, body: { windows: Array<{ start_row: number; end_row: number }>; method: 'fci_kci' | 'pc_fisherz'; selected_variables?: string[]; alpha: number; max_samples: number; seed: number; series_id?: string }): Promise<GraphSnapshotListResponse> {
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/graph-snapshots`, { method: 'POST', body: JSON.stringify(body) });
}

export function listGraphSnapshots(datasetId: string, seriesId?: string): Promise<GraphSnapshotListResponse> {
  const query = seriesId ? `?series_id=${encodeURIComponent(seriesId)}` : '';
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/graph-snapshots${query}`);
}

export function getGraphSnapshot(datasetId: string, snapshotId: string): Promise<GraphSnapshotResponse> {
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/graph-snapshots/${encodeURIComponent(snapshotId)}`);
}

export function compareGraphSnapshots(datasetId: string, earlierSnapshotId: string, laterSnapshotId: string): Promise<GraphSnapshotComparisonResponse> {
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/graph-snapshots/compare`, { method: 'POST', body: JSON.stringify({ earlier_snapshot_id: earlierSnapshotId, later_snapshot_id: laterSnapshotId }) });
}

export function discoverGenericDataset(datasetId: string, body: {
  method: 'fci_kci' | 'pc_fisherz'; selected_variables: string[]; alpha: number; max_samples: number; seed: number; start_row?: number; end_row?: number;
}): Promise<GenericInvestigationResponse> {
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/investigations`, { method: 'POST', body: JSON.stringify(body) });
}

export function estimateGenericEffect(datasetId: string, body: {
  investigation_id: string; treatment: string; outcome: string; target_value?: number; baseline_value?: number; start_row?: number; end_row?: number; single_regime_confirmed: boolean; temporal_continuity_confirmed: boolean;
}): Promise<GenericEffectResponse> {
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/effects`, { method: 'POST', body: JSON.stringify(body) });
}

export function simulateGenericIntervention(datasetId: string, body: {
  investigation_id: string; treatment: string; outcome: string; target_value: number; baseline_value: number; start_row?: number; end_row?: number; single_regime_confirmed: boolean; temporal_continuity_confirmed: boolean;
}): Promise<GenericSimulationResponse> {
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/interventions/simulate`, { method: 'POST', body: JSON.stringify(body) });
}

export function recommendGenericIntervention(datasetId: string, body: {
  investigation_id: string; treatment: string; outcome: string; baseline_value: number; candidate_values: number[]; goal: 'AT_MOST' | 'AT_LEAST'; outcome_threshold: number; start_row?: number; end_row?: number; single_regime_confirmed: boolean; temporal_continuity_confirmed: boolean;
}): Promise<GenericRecommendationResponse> {
  return request(`/api/datasets/${encodeURIComponent(datasetId)}/interventions/recommend`, { method: 'POST', body: JSON.stringify(body) });
}
