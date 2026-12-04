import { useMemo, useState, type ComponentType } from 'react';
import { AlertTriangle, CheckCircle2, CircleHelp, Database, LoaderCircle, Upload } from 'lucide-react';
import {
  apiErrorMessage,
  alignGenericEvents,
  compareGraphSnapshots,
  createGraphSnapshots,
  discoverGenericDataset,
  estimateGenericEffect,
  ingestGenericCsv,
  ingestGenericEventCsv,
  getGraphSnapshot,
  listGraphSnapshots,
  recommendGenericIntervention,
  simulateGenericIntervention,
  type DatasetSpecification,
  type GenericEffectResponse,
  type GenericIngestionResponse,
  type GenericInvestigationResponse,
  type GenericRecommendationResponse,
  type GenericSimulationResponse,
  type EventIngestionResponse,
  type EventAlignmentResponse,
  type GraphSnapshotResponse,
  type GraphSnapshotComparisonResponse,
  type GraphEdge,
  type VariableSpecification,
} from './api/generic';

type GraphComponent = ComponentType<{ variables: string[]; edges: GraphEdge[]; backgroundKnowledge: boolean }>;

const label = (value: string) => value.replace(/_/g, ' ').replace(/\b\w/g, letter => letter.toUpperCase());
const num = (value: string, name: string): number => {
  if (value.trim() === '') throw new Error(`${name} is required.`);
  const parsed = Number(value);
  if (!Number.isFinite(parsed)) throw new Error(`${name} must be a finite number.`);
  return parsed;
};
const display = (value: unknown) => typeof value === 'number' ? value.toFixed(4) : '—';

async function csvHeaders(file: File): Promise<string[]> {
  const text = (await file.slice(0, 128 * 1024).text()).replace(/^\uFEFF/, '');
  const fields: string[] = [];
  let field = '';
  let quoted = false;
  for (let index = 0; index < text.length; index += 1) {
    const char = text[index];
    if (char === '"') {
      if (quoted && text[index + 1] === '"') { field += '"'; index += 1; }
      else quoted = !quoted;
    } else if (char === ',' && !quoted) {
      fields.push(field); field = '';
    } else if ((char === '\n' || char === '\r') && !quoted) {
      fields.push(field); return fields;
    } else field += char;
  }
  if (quoted) throw new Error('The CSV header has an unclosed quoted field.');
  fields.push(field);
  return fields;
}

function blankSpecification(headers: string[]): DatasetSpecification {
  return {
    identifier: 'uploaded_dataset',
    version: '1.0',
    domain_identifier: 'custom_domain',
    variables: headers.filter(Boolean).map(identifier => ({
      identifier,
      display_name: label(identifier),
      roles: ['observed'],
      data_type: 'continuous',
      required: true,
      discovery_eligible: false,
      estimation_eligible: false,
      intervention_eligible: false,
    })),
    time: null,
    events: null,
    metadata: {},
    domain_config: {},
  } as DatasetSpecification;
}

function orderedTime(specification: DatasetSpecification | undefined): boolean {
  const time = specification?.time;
  return Boolean(time && (time.use_index || time.timestamp_column) && time.ordering_policy !== 'unordered');
}

function currentEffectKey(
  investigationId: string | undefined,
  treatment: string,
  outcome: string,
  target: string,
  baseline: string,
  singleRegime: boolean,
  temporal: boolean,
  window: { start_row: number; end_row: number } | undefined,
): string {
  return JSON.stringify([investigationId, treatment, outcome, target, baseline, singleRegime, temporal, window]);
}

export default function GenericWorkspace({ CausalGraph }: { CausalGraph: GraphComponent }) {
  const [file, setFile] = useState<File | null>(null);
  const [eventFile, setEventFile] = useState<File | null>(null);
  const [eventHeaders, setEventHeaders] = useState<string[]>([]);
  const [eventTimestampField, setEventTimestampField] = useState('');
  const [eventTypeField, setEventTypeField] = useState('');
  const [eventTimezone, setEventTimezone] = useState('UTC');
  const [eventStream, setEventStream] = useState<EventIngestionResponse | null>(null);
  const [eventAlignment, setEventAlignment] = useState<EventAlignmentResponse | null>(null);
  const [eventWindowSeconds, setEventWindowSeconds] = useState('60');
  const [snapshotWindowsText, setSnapshotWindowsText] = useState('');
  const [snapshotSeriesId, setSnapshotSeriesId] = useState('');
  const [snapshots, setSnapshots] = useState<GraphSnapshotResponse[]>([]);
  const [activeSnapshot, setActiveSnapshot] = useState<GraphSnapshotResponse | null>(null);
  const [earlierSnapshotId, setEarlierSnapshotId] = useState('');
  const [laterSnapshotId, setLaterSnapshotId] = useState('');
  const [snapshotComparison, setSnapshotComparison] = useState<GraphSnapshotComparisonResponse | null>(null);
  const [specText, setSpecText] = useState('');
  const [dataset, setDataset] = useState<GenericIngestionResponse | null>(null);
  const [selectedVariables, setSelectedVariables] = useState<string[]>([]);
  const [method, setMethod] = useState<'fci_kci' | 'pc_fisherz'>('fci_kci');
  const [treatment, setTreatment] = useState('');
  const [outcome, setOutcome] = useState('');
  const [windowEnabled, setWindowEnabled] = useState(false);
  const [windowStart, setWindowStart] = useState('0');
  const [windowEnd, setWindowEnd] = useState('');
  const [seed, setSeed] = useState('42');
  const [maxSamples, setMaxSamples] = useState('400');
  const [investigation, setInvestigation] = useState<GenericInvestigationResponse | null>(null);
  const [effect, setEffect] = useState<GenericEffectResponse | null>(null);
  const [effectKey, setEffectKey] = useState('');
  const [targetValue, setTargetValue] = useState('');
  const [baselineValue, setBaselineValue] = useState('');
  const [singleRegimeConfirmed, setSingleRegimeConfirmed] = useState(false);
  const [temporalContinuityConfirmed, setTemporalContinuityConfirmed] = useState(false);
  const [simulation, setSimulation] = useState<GenericSimulationResponse | null>(null);
  const [recommendation, setRecommendation] = useState<GenericRecommendationResponse | null>(null);
  const [candidateText, setCandidateText] = useState('');
  const [goal, setGoal] = useState<'AT_MOST' | 'AT_LEAST'>('AT_MOST');
  const [threshold, setThreshold] = useState('');
  const [busy, setBusy] = useState('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');

  const spec = dataset?.specification;
  const variableMap = useMemo(() => new Map((spec?.variables ?? []).map(variable => [variable.identifier, variable])), [spec]);
  const eligibleVariables = (spec?.variables ?? []).filter(variable => variable.discovery_eligible && !variable.roles.includes('ignored'));
  const outcomeVariables = (spec?.variables ?? []).filter(variable => variable.roles.includes('outcome'));
  const treatmentVariables = (spec?.variables ?? []).filter(variable => variable.roles.includes('actionable') && variable.intervention_eligible);
  const temporalAvailable = orderedTime(spec);
  const validSelected = selectedVariables.map(name => variableMap.get(name)).filter((value): value is VariableSpecification => Boolean(value));
  const methodTypesSupported = validSelected.every(variable => method === 'fci_kci'
    ? ['continuous', 'binary'].includes(variable.data_type)
    : variable.data_type === 'continuous');
  const activeWindow = investigation?.window;
  const effectiveWindow = activeWindow && (activeWindow.start_row !== 0 || activeWindow.end_row !== dataset?.row_count)
    ? { start_row: activeWindow.start_row, end_row: activeWindow.end_row }
    : undefined;
  const formKey = currentEffectKey(
    investigation?.investigation_id ?? undefined, treatment, outcome, targetValue, baselineValue,
    singleRegimeConfirmed, temporalContinuityConfirmed, effectiveWindow,
  );
  const effectIsCurrent = Boolean(effect && effectKey === formKey);
  const graphEdges = investigation?.graph?.edges ?? effect?.graph?.edges ?? [];
  const graphFullyDirected = graphEdges.every(edge => edge.source_endpoint === 'TAIL' && edge.target_endpoint === 'ARROW');
  const graphHasBackgroundRules = Boolean(investigation?.discovery_configuration?.background_constraints_enabled);
  const graphTypesSupported = (investigation?.selected_variables ?? []).every(variable =>
    ['continuous', 'binary'].includes(variable.data_type) && variableMap.get(variable.identifier)?.estimation_eligible,
  );
  const simulationPrecheck = effectIsCurrent
    && effect?.identification?.status === 'IDENTIFIED'
    && effect?.estimation?.status === 'ESTIMATED'
    && graphEdges.length > 0
    && graphFullyDirected
    && !graphHasBackgroundRules
    && graphTypesSupported;
  const simulationsEnabled = simulationPrecheck && singleRegimeConfirmed
    && Number.isFinite(Number(targetValue)) && targetValue.trim() !== ''
    && Number.isFinite(Number(baselineValue)) && baselineValue.trim() !== '';
  const makeTemplate = async () => {
    if (!file) { setError('Choose a CSV file first.'); return; }
    try {
      const headers = await csvHeaders(file);
      if (headers.length === 0 || headers.some(header => !header.trim())) throw new Error('Every CSV header must have a name.');
      setSpecText(JSON.stringify(blankSpecification(headers), null, 2));
      setNotice('Blank schema created from the CSV headers. Data types are placeholders; verify each type and explicitly enable discovery, outcome, and intervention roles before upload.');
      setError('');
    } catch (reason) { setError(apiErrorMessage(reason)); }
  };

  const upload = async () => {
    if (!file) { setError('Choose a CSV file.'); return; }
    let parsed: DatasetSpecification;
    try {
      parsed = JSON.parse(specText) as DatasetSpecification;
      if (!parsed || !Array.isArray(parsed.variables)) throw new Error('DatasetSpec JSON must include a variables array.');
    } catch (reason) { setError(reason instanceof SyntaxError ? 'DatasetSpec must be valid JSON.' : apiErrorMessage(reason)); return; }
    setBusy('upload'); setError(''); setNotice('');
    try {
      if (eventFile) {
        const chosenTimestamp = eventTimestampField || parsed.events?.event_timestamp_field || '';
        const chosenType = eventTypeField || parsed.events?.event_type_field || '';
        const chosenTimezone = eventTimezone || parsed.events?.timezone || 'UTC';
        if (!chosenTimestamp || !chosenType || chosenTimestamp === chosenType) throw new Error('Choose distinct timestamp and event-type columns from the event CSV.');
        if (parsed.events && (parsed.events.event_timestamp_field !== chosenTimestamp || parsed.events.event_type_field !== chosenType || parsed.events.timezone !== chosenTimezone)) {
          throw new Error('The selected event columns/timezone differ from DatasetSpec.events. Update the schema selection or clear the event CSV.');
        }
        if (!parsed.events) {
          parsed.events = {
            event_timestamp_field: chosenTimestamp, event_type_field: chosenType, timezone: chosenTimezone,
            ordering_policy: 'preserve',
            schema: eventHeaders.map(identifier => ({ identifier, data_type: identifier === chosenTimestamp ? 'timestamp' : identifier === chosenType ? 'categorical' : 'string', required: identifier === chosenTimestamp || identifier === chosenType })),
          };
        }
      }
      const effectiveSpecText = JSON.stringify(parsed);
      setSpecText(JSON.stringify(parsed, null, 2));
      const treatmentChoice = parsed.variables.find(variable => variable.roles?.includes('actionable') && variable.intervention_eligible)?.identifier;
      const outcomeChoice = parsed.variables.find(variable => variable.roles?.includes('outcome'))?.identifier;
      const result = await ingestGenericCsv(file, effectiveSpecText, {
        selectedTreatment: treatmentChoice,
        selectedOutcome: outcomeChoice,
        discoveryMethod: method,
      });
      setDataset(result);
      setEventFile(null); setEventStream(null); setEventAlignment(null);
      setSnapshots([]); setActiveSnapshot(null); setSnapshotComparison(null); setEarlierSnapshotId(''); setLaterSnapshotId('');
      setSelectedVariables(result.specification.variables.filter(variable => variable.discovery_eligible && !variable.roles.includes('ignored')).map(variable => variable.identifier));
      setTreatment(result.specification.variables.find(variable => variable.roles.includes('actionable') && variable.intervention_eligible)?.identifier ?? '');
      setOutcome(result.specification.variables.find(variable => variable.roles.includes('outcome'))?.identifier ?? '');
      setWindowEnabled(false); setWindowStart('0'); setWindowEnd(String(result.row_count));
      setInvestigation(null); setEffect(null); setEffectKey(''); setSimulation(null); setRecommendation(null);
      setSingleRegimeConfirmed(false); setTemporalContinuityConfirmed(false);
      setNotice(`Registered ${result.filename} as dataset ${result.dataset_id}.`);
    } catch (reason) { setError(apiErrorMessage(reason)); }
    finally { setBusy(''); }
  };

  const selectFile = (fileValue: File | null) => {
    setEventFile(null); setEventHeaders([]); setEventTimestampField(''); setEventTypeField(''); setEventStream(null); setEventAlignment(null);
    setSnapshots([]); setActiveSnapshot(null); setSnapshotComparison(null);
    setFile(fileValue); setDataset(null); setInvestigation(null); setEffect(null); setEffectKey(''); setSimulation(null); setRecommendation(null);
    setSpecText(''); setSelectedVariables([]); setTreatment(''); setOutcome(''); setSingleRegimeConfirmed(false); setTemporalContinuityConfirmed(false); setError(''); setNotice('');
  };

  const selectEventFile = async (fileValue: File | null) => {
    setEventFile(fileValue); setEventStream(null); setEventAlignment(null);
    if (!fileValue) { setEventHeaders([]); setEventTimestampField(''); setEventTypeField(''); return; }
    try {
      const headers = await csvHeaders(fileValue);
      if (headers.some(header => !header.trim())) throw new Error('Every event CSV header must have a name.');
      setEventHeaders(headers);
      let existing = dataset?.specification.events;
      if (!existing && specText.trim()) {
        try { existing = (JSON.parse(specText) as DatasetSpecification).events ?? undefined; } catch { /* The DatasetSpec editor reports malformed JSON on submit. */ }
      }
      const timestampGuess = headers.find(name => /time|date/i.test(name)) ?? headers[0] ?? '';
      setEventTimestampField(existing?.event_timestamp_field ?? timestampGuess);
      setEventTypeField(existing?.event_type_field ?? headers.find(name => name !== timestampGuess && /type|event|name/i.test(name)) ?? headers.find(name => name !== timestampGuess) ?? '');
      if (existing?.timezone) setEventTimezone(existing.timezone);
    } catch (reason) { setEventFile(null); setError(apiErrorMessage(reason)); }
  };

  const ingestEvents = async () => {
    if (!dataset || !eventFile || !dataset.specification.events) return;
    setBusy('events'); setError(''); setEventAlignment(null);
    try {
      const result = await ingestGenericEventCsv(dataset.dataset_id, eventFile, dataset.specification.events);
      setEventStream(result); setNotice(`Validated ${result.record_count} separate event records.`);
    } catch (reason) { setError(apiErrorMessage(reason)); }
    finally { setBusy(''); }
  };

  const alignEvents = async () => {
    if (!dataset || !eventStream || !dataset.specification.time?.timestamp_column) return;
    setBusy('event-alignment'); setError('');
    try {
      const seconds = num(eventWindowSeconds, 'Window length in seconds');
      const result = await alignGenericEvents(dataset.dataset_id, {
        event_stream_id: eventStream.event_stream_id, window_seconds: seconds,
        ...(windowEnabled ? { start_row: num(windowStart, 'Window start row'), end_row: num(windowEnd, 'Window end row') } : {}),
      });
      setEventAlignment(result);
    } catch (reason) { setError(apiErrorMessage(reason)); }
    finally { setBusy(''); }
  };

  const discover = async () => {
    if (!dataset) return;
    setBusy('discovery'); setError(''); setNotice(''); setInvestigation(null); setEffect(null); setEffectKey(''); setSimulation(null); setRecommendation(null);
    try {
      const start = windowEnabled ? num(windowStart, 'Window start row') : undefined;
      const end = windowEnabled ? num(windowEnd, 'Window end row') : undefined;
      if (windowEnabled && (!Number.isInteger(start) || !Number.isInteger(end) || start! < 0 || end! <= start! || end! > dataset.row_count)) {
        throw new Error(`Choose a half-open row window within 0–${dataset.row_count}.`);
      }
      const result = await discoverGenericDataset(dataset.dataset_id, {
        method,
        selected_variables: selectedVariables,
        alpha: 0.05,
        max_samples: Number(maxSamples),
        seed: Number(seed),
        ...(windowEnabled ? { start_row: start, end_row: end } : {}),
      });
      setInvestigation(result);
      if (!result.investigation_id) setNotice('Discovery returned an unsupported result; no investigation report was registered. Review the capability reasons below.');
    } catch (reason) { setError(apiErrorMessage(reason)); }
    finally { setBusy(''); }
  };

  const loadSnapshots = async () => {
    if (!dataset) return;
    try {
      const response = await listGraphSnapshots(dataset.dataset_id, snapshotSeriesId.trim() || undefined);
      setSnapshots(response.snapshots);
      if (response.snapshots.length && !earlierSnapshotId) setEarlierSnapshotId(response.snapshots[0].snapshot_id);
    } catch (reason) { setError(apiErrorMessage(reason)); }
  };

  const createSnapshots = async () => {
    if (!dataset) return;
    setBusy('snapshots'); setError(''); setSnapshotComparison(null); setActiveSnapshot(null);
    try {
      const windows = snapshotWindowsText.split(/\r?\n/).map(line => line.trim()).filter(Boolean).map(line => {
        const matched = /^(\d+)\s*[-:,]\s*(\d+)$/.exec(line);
        if (!matched) throw new Error(`Invalid window ${JSON.stringify(line)}. Enter one half-open start-end pair per line, such as 0-500.`);
        return { start_row: Number(matched[1]), end_row: Number(matched[2]) };
      });
      if (!windows.length) throw new Error('Enter at least one row window.');
      const response = await createGraphSnapshots(dataset.dataset_id, {
        windows, method, selected_variables: selectedVariables,
        alpha: 0.05, max_samples: Number(maxSamples), seed: Number(seed),
        ...(snapshotSeriesId.trim() ? { series_id: snapshotSeriesId.trim() } : {}),
      });
      setSnapshots(await listGraphSnapshots(dataset.dataset_id, snapshotSeriesId.trim() || undefined).then(value => value.snapshots));
      if (response.snapshots[0]) setEarlierSnapshotId(response.snapshots[0].snapshot_id);
      if (response.snapshots[1]) setLaterSnapshotId(response.snapshots[1].snapshot_id);
      setNotice(`Stored ${response.snapshot_count} immutable graph snapshots, including any per-window failures.`);
    } catch (reason) { setError(apiErrorMessage(reason)); }
    finally { setBusy(''); }
  };

  const openSnapshot = async (snapshotId: string) => {
    if (!dataset) return;
    try { setActiveSnapshot(await getGraphSnapshot(dataset.dataset_id, snapshotId)); }
    catch (reason) { setError(apiErrorMessage(reason)); }
  };

  const compareSnapshots = async () => {
    if (!dataset || !earlierSnapshotId || !laterSnapshotId) return;
    setBusy('snapshot-comparison'); setError('');
    try { setSnapshotComparison(await compareGraphSnapshots(dataset.dataset_id, earlierSnapshotId, laterSnapshotId)); }
    catch (reason) { setError(apiErrorMessage(reason)); }
    finally { setBusy(''); }
  };

  const windowBody = activeWindow && effectiveWindow
    ? { start_row: effectiveWindow.start_row, end_row: effectiveWindow.end_row }
    : {};
  const estimate = async () => {
    if (!dataset || !investigation?.investigation_id) return;
    setBusy('effect'); setError(''); setNotice(''); setSimulation(null); setRecommendation(null);
    try {
      const target = targetValue.trim() ? num(targetValue, 'Target value') : undefined;
      const baseline = baselineValue.trim() ? num(baselineValue, 'Baseline value') : undefined;
      const result = await estimateGenericEffect(dataset.dataset_id, {
        investigation_id: investigation.investigation_id,
        treatment,
        outcome,
        ...(target !== undefined ? { target_value: target } : {}),
        ...(baseline !== undefined ? { baseline_value: baseline } : {}),
        ...windowBody,
        single_regime_confirmed: singleRegimeConfirmed,
        temporal_continuity_confirmed: temporalContinuityConfirmed,
      });
      setEffect(result); setEffectKey(formKey);
    } catch (reason) { setError(apiErrorMessage(reason)); }
    finally { setBusy(''); }
  };

  const simulate = async () => {
    if (!dataset || !investigation?.investigation_id || !simulationsEnabled) return;
    setBusy('simulation'); setError(''); setNotice('');
    try {
      const result = await simulateGenericIntervention(dataset.dataset_id, {
        investigation_id: investigation.investigation_id, treatment, outcome,
        target_value: num(targetValue, 'Target value'), baseline_value: num(baselineValue, 'Baseline value'),
        ...windowBody, single_regime_confirmed: singleRegimeConfirmed, temporal_continuity_confirmed: temporalContinuityConfirmed,
      });
      setSimulation(result);
    } catch (reason) { setError(apiErrorMessage(reason)); }
    finally { setBusy(''); }
  };

  const recommend = async () => {
    if (!dataset || !investigation?.investigation_id || !simulationsEnabled) return;
    setBusy('recommendation'); setError(''); setNotice('');
    try {
      const candidates = candidateText.split(/[\s,;]+/).filter(Boolean).map(value => Number(value));
      if (!candidates.length || candidates.length > 25 || candidates.some(value => !Number.isFinite(value))) {
        throw new Error('Enter 1–25 finite candidate values, separated by commas or spaces.');
      }
      if (new Set(candidates).size !== candidates.length) throw new Error('Candidate values must not contain duplicates.');
      const result = await recommendGenericIntervention(dataset.dataset_id, {
        investigation_id: investigation.investigation_id, treatment, outcome,
        baseline_value: num(baselineValue, 'Baseline value'), candidate_values: candidates,
        goal, outcome_threshold: num(threshold, 'Outcome threshold'),
        ...windowBody, single_regime_confirmed: singleRegimeConfirmed, temporal_continuity_confirmed: temporalContinuityConfirmed,
      });
      setRecommendation(result);
    } catch (reason) { setError(apiErrorMessage(reason)); }
    finally { setBusy(''); }
  };

  const changeAnalysis = (change: () => void) => {
    change(); setEffect(null); setEffectKey(''); setSimulation(null); setRecommendation(null);
  };
  const changeDiscovery = (change: () => void) => {
    change(); setInvestigation(null); setEffect(null); setEffectKey(''); setSimulation(null); setRecommendation(null);
    setSingleRegimeConfirmed(false); setTemporalContinuityConfirmed(false);
  };

  return <section className="generic-workspace">
    <div className="source-strip"><b>Generic dataset workflow</b> · uploaded observations stay separate from the built-in factory simulator.</div>
    {error && <div className="error" role="alert"><AlertTriangle size={16}/><span>{error}</span><button onClick={() => setError('')}>Dismiss</button></div>}
    {notice && <div className="generic-notice" role="status"><CheckCircle2 size={16}/>{notice}</div>}

    <section className="card generic-step">
      <div className="card-head"><div><span className="section-kicker">1 · DATASET</span><h2>Upload a CSV and describe its schema</h2></div><Database size={18}/></div>
      <div className="generic-upload-row">
        <label className="primary upload-select"><Upload size={15}/>{file ? 'Choose another CSV' : 'Choose CSV'}<input type="file" accept=".csv,text/csv" onChange={event => selectFile(event.target.files?.[0] ?? null)}/></label>
        {file && <span className="muted">{file.name} · {(file.size / 1024).toFixed(1)} KB</span>}
        <button className="outline" onClick={makeTemplate} disabled={!file || Boolean(busy)}>Create a blank schema template</button>
      </div>
      <div className="generic-upload-row event-file-setup"><label className="outline upload-select"><Upload size={15}/>{eventFile ? 'Change separate event CSV' : 'Optional: choose separate event CSV'}<input type="file" accept=".csv,text/csv" onChange={event => void selectEventFile(event.target.files?.[0] ?? null)}/></label>{eventFile && <span className="muted">{eventFile.name} · {(eventFile.size / 1024).toFixed(1)} KB</span>}</div>
      {eventFile && <div className="form-grid event-file-setup"><label>Event timestamp column<select value={eventTimestampField} onChange={event => setEventTimestampField(event.target.value)}>{eventHeaders.map(header => <option key={header} value={header}>{header}</option>)}</select></label><label>Event type/name column<select value={eventTypeField} onChange={event => setEventTypeField(event.target.value)}>{eventHeaders.map(header => <option key={header} value={header}>{header}</option>)}</select></label><label>Event timezone<input value={eventTimezone} onChange={event => setEventTimezone(event.target.value)} placeholder="UTC or IANA timezone"/><small>Required to interpret event timestamps.</small></label></div>}
      <p className="muted">The server accepts CSVs up to 10 MB and 100,000 rows, and requires at least 30 observations. CSV headers must be stable identifiers. No file is sent outside this local application.</p>
      <label className="generic-spec-label">DatasetSpec JSON<textarea className="generic-spec-editor" value={specText} onChange={event => setSpecText(event.target.value)} placeholder="Paste or generate an explicit DatasetSpec JSON object." spellCheck={false}/></label>
      <p className="generic-caution"><CircleHelp size={14}/>The blank template includes CSV headers as measured variables, marks them observed, and uses continuous as a placeholder type. Review every type. Discovery eligibility, outcome role, actionability, and intervention eligibility remain disabled until explicitly declared. If a header is a timestamp, remove it from variables and declare it under time.timestamp_column.</p>
      <button className="primary" onClick={upload} disabled={!file || !specText.trim() || Boolean(busy)}>{busy === 'upload' ? <><LoaderCircle size={15} className="spin"/> Validating and registering…</> : 'Validate and load generic dataset'}</button>
    </section>

    {dataset && <>
      <section className="card generic-step">
        <div className="card-head"><div><span className="section-kicker">REGISTERED DATASET · USER UPLOAD</span><h2>{dataset.filename}</h2></div><span className="badge neutral">{dataset.dataset_id}</span></div>
        <div className="generic-summary"><span><b>{dataset.row_count.toLocaleString()}</b> rows</span><span><b>{dataset.column_count}</b> columns</span><span><b>{dataset.validation.status}</b> validation</span><span><b>{dataset.specification.identifier}</b> spec v{dataset.specification.version}</span></div>
        <p className="fingerprint">Dataset fingerprint <code>{dataset.dataset_fingerprint}</code></p>
        {dataset.validation.warnings.length > 0 && <div className="generic-warning"><b>Validation warnings</b><ul>{dataset.validation.warnings.map((warning, index) => <li key={index}>{String(warning.message ?? warning.code ?? JSON.stringify(warning))}</li>)}</ul></div>}
        {dataset.validation.unmapped_columns.length > 0 && <p className="muted">Unmapped CSV columns are preserved in the uploaded dataset: {dataset.validation.unmapped_columns.map(label).join(', ')}.</p>}
        <div className="generic-subhead"><h3>Declared variables and roles</h3><span>Eligibility comes from the DatasetSpec you supplied.</span></div>
        <div className="table-wrap"><table><thead><tr><th>Variable</th><th>Type</th><th>Roles</th><th>Unit / validation</th><th>Eligible operations</th></tr></thead><tbody>
          {dataset.declared_variables.map(variable => <tr key={variable.identifier}><td><b>{variable.display_name}</b><small>{variable.identifier}</small></td><td>{variable.data_type}</td><td>{variable.roles.map(label).join(', ')}</td><td>{variable.unit ?? '—'}{variable.validation && <small>{variable.validation.minimum !== undefined ? `min ${variable.validation.minimum}` : ''}{variable.validation.maximum !== undefined ? ` · max ${variable.validation.maximum}` : ''}{variable.validation.allowed_values ? ` · allowed ${variable.validation.allowed_values.join(', ')}` : ''}</small>}</td><td>{[
            variable.discovery_eligible && 'discovery', variable.estimation_eligible && 'estimation', variable.intervention_eligible && 'intervention',
          ].filter(Boolean).join(', ') || 'none declared'}</td></tr>)}
        </tbody></table></div>
        <div className="generic-subhead"><h3>Capability assessment</h3><span>{dataset.capability_assessment.scope_note}</span></div>
        <div className="capability-grid">{Object.entries(dataset.capability_assessment.operations).map(([operation, capability]) => <article key={operation} className={`capability ${capability.status.toLowerCase()}`}><b>{label(operation)}</b><span>{label(capability.status)}</span>{capability.reasons.map((reason, index) => <small key={index}>{reason}</small>)}</article>)}</div>
        {dataset.unsupported_operations_or_missing_evidence.length > 0 && <details><summary>Unsupported operations and missing evidence</summary><ul>{dataset.unsupported_operations_or_missing_evidence.map((item, index) => <li key={index}><b>{label(item.operation)} · {label(item.status)}</b> — {item.reasons.join('; ')}</li>)}</ul></details>}
        <p className="muted">Timestamp availability: {JSON.stringify(dataset.timestamp_availability)}. Event ingestion: {dataset.event_ingestion.status}{dataset.event_ingestion.reason ? ` · ${dataset.event_ingestion.reason}` : ''}. Upload validation checks structure and values; it does not establish causal identifiability, sufficient sample support, or model validity.</p>
        <div className="table-wrap"><table><thead><tr><th>Row</th>{dataset.columns.map(column => <th key={column}>{label(column)}</th>)}</tr></thead><tbody>{dataset.preview.slice(0, 8).map((row, index) => <tr key={index}><td>{index}</td>{dataset.columns.map(column => <td key={column}>{String(row[column] ?? '—')}</td>)}</tr>)}</tbody></table></div>
        <details><summary>Full ingestion response and provenance</summary><pre className="json">{JSON.stringify(dataset, null, 2)}</pre></details>
      </section>

      <section className="card generic-step event-workflow">
        <div className="card-head"><div><span className="section-kicker">SEPARATE EVENT STREAM</span><h2>Upload and align event records</h2></div></div>
        {!dataset.specification.events ? <div className="generic-warning">This DatasetSpec has no event schema. Add an explicit <code>events</code> object and reload the measurement dataset to enable event ingestion.</div> : <>
          <p className="muted">Events stay separate from measurements and discovery variables. The declared event schema uses timestamp <b>{dataset.specification.events.event_timestamp_field}</b>, type <b>{dataset.specification.events.event_type_field}</b>, timezone <b>{dataset.specification.events.timezone ?? 'not declared'}</b>, ordering <b>{dataset.specification.events.ordering_policy ?? 'preserve'}</b>. Edit these declarations in DatasetSpec JSON and reload measurements to change them.</p>
          <div className="generic-upload-row">{eventFile && <span className="muted">Separate event file: {eventFile.name}</span>}<button className="primary" disabled={!eventFile || Boolean(busy)} onClick={ingestEvents}>{busy === 'events' ? 'Validating events…' : 'Validate event records'}</button></div>
          <p className="muted">Event CSVs are limited to 10 MB and 100,000 rows. Duplicate records are preserved; no event names or attributes are converted into measurements.</p>
          {eventStream && <><div className="generic-summary"><span><b>{eventStream.record_count}</b> events</span><span><b>{eventStream.status}</b> validation</span><span><b>{eventStream.timezone}</b> timezone</span><span><b>{eventStream.duplicate_policy}</b></span></div><div className="table-wrap"><table><thead><tr>{eventStream.columns.map(column => <th key={column}>{label(column)}</th>)}<th>Source row</th></tr></thead><tbody>{eventStream.preview.map((item, index) => <tr key={`${String(item.source_row)}-${index}`}>{eventStream.columns.map(column => <td key={column}>{String((item.record as Record<string, unknown>)?.[column] ?? '—')}</td>)}<td>{String(item.source_row)}</td></tr>)}</tbody></table></div>
            {!dataset.specification.time?.timestamp_column || !dataset.specification.time.timezone ? <div className="generic-warning">Alignment is unavailable until the measurement DatasetSpec declares a timestamp column and timezone.</div> : <div className="generic-window"><div className="form-grid"><label>Alignment window (seconds)<input type="number" min="0.001" step="any" value={eventWindowSeconds} onChange={event => setEventWindowSeconds(event.target.value)}/></label><div><small>Events are assigned to explicit fixed-duration UTC windows anchored at the selected measurement window start. Events outside the measurement time range are reported.</small></div></div><button className="outline" disabled={Boolean(busy)} onClick={alignEvents}>{busy === 'event-alignment' ? 'Aligning timestamps…' : 'Align events to measurement windows'}</button></div>}
          </>}
          {eventAlignment && <><div className="generic-summary"><span><b>{eventAlignment.aligned_event_count}</b> aligned</span><span><b>{eventAlignment.outside_measurement_range_count}</b> outside range</span><span><b>{eventAlignment.windows.length}</b> occupied windows</span></div><div className="table-wrap"><table><thead><tr><th>Window start (UTC)</th><th>Window end (UTC)</th><th>Events</th><th>Counts by event type</th></tr></thead><tbody>{eventAlignment.windows.map((window, index) => <tr key={`${window.window_start}-${index}`}><td>{window.window_start}</td><td>{window.window_end}</td><td>{window.event_count}</td><td>{Object.entries(window.event_counts_by_type).map(([name, count]) => `${name}: ${count}`).join(' · ')}</td></tr>)}</tbody></table></div><p className="generic-caution">Timestamp alignment only. Event precedence does not create causal edges, features, or intervention records.</p><details><summary>Alignment provenance and outside-range events</summary><pre className="json">{JSON.stringify(eventAlignment, null, 2)}</pre></details></>}
        </>}
      </section>

      <section className="card generic-step">
        <div className="card-head"><div><span className="section-kicker">2 · ANALYSIS SETUP</span><h2>Choose variables and a discovery method</h2></div></div>
        <div className="form-grid">
          <label>Discovery method<select value={method} onChange={event => changeDiscovery(() => setMethod(event.target.value as typeof method))}><option value="fci_kci">FCI / KCI · allows latent confounding; directions may remain unresolved</option><option value="pc_fisherz">PC / Fisher-Z · assumes causal sufficiency</option></select></label>
          <label>Outcome role<select value={outcome} onChange={event => changeAnalysis(() => setOutcome(event.target.value))}><option value="">Select declared outcome</option>{outcomeVariables.map(variable => <option key={variable.identifier} value={variable.identifier}>{variable.display_name}</option>)}</select></label>
          <label>Actionable treatment<select value={treatment} onChange={event => changeAnalysis(() => setTreatment(event.target.value))}><option value="">Select eligible treatment</option>{treatmentVariables.map(variable => <option key={variable.identifier} value={variable.identifier}>{variable.display_name}</option>)}</select></label>
          <label>Discovery sample cap<input type="number" min={10} step={1} value={maxSamples} onChange={event => changeDiscovery(() => setMaxSamples(event.target.value))}/><small>Backend minimum: 10. The configured cap applies to discovery.</small></label>
          <label>Sampling seed<input type="number" min={0} step={1} value={seed} onChange={event => changeDiscovery(() => setSeed(event.target.value))}/></label>
          <label>Analysis alpha<input type="number" value="0.05" readOnly/><small>Current generic API uses α = 0.05.</small></label>
        </div>
        {eligibleVariables.length === 0 ? <div className="generic-warning">No variables are currently discovery-eligible. Edit the DatasetSpec and upload the dataset again; eligibility is never inferred from column names.</div> : <div className="generic-variable-picker"><b>Variables included in discovery</b>{eligibleVariables.map(variable => <label key={variable.identifier}><input type="checkbox" checked={selectedVariables.includes(variable.identifier)} onChange={event => changeDiscovery(() => setSelectedVariables(current => event.target.checked ? [...current, variable.identifier] : current.filter(name => name !== variable.identifier)))}/><span>{variable.display_name} <small>{variable.data_type} · {variable.roles.join(', ')}</small></span></label>)}</div>}
        {selectedVariables.length > 0 && !methodTypesSupported && <div className="generic-warning">{method === 'fci_kci' ? 'FCI/KCI accepts declared continuous and binary variables only.' : 'PC/Fisher-Z accepts declared continuous variables only.'} Change the method or selected variables; categories and counts are not encoded automatically.</div>}
        {temporalAvailable && <div className="generic-window"><label><input type="checkbox" checked={windowEnabled} onChange={event => changeDiscovery(() => setWindowEnabled(event.target.checked))}/> Limit discovery to a row window</label>{windowEnabled && <div className="form-grid"><label>Start row (inclusive)<input type="number" min={0} max={dataset.row_count - 1} value={windowStart} onChange={event => changeDiscovery(() => setWindowStart(event.target.value))}/></label><label>End row (exclusive)<input type="number" min={1} max={dataset.row_count} value={windowEnd} onChange={event => changeDiscovery(() => setWindowEnd(event.target.value))}/></label></div>}<small>The DatasetSpec declares ordered time metadata. Window selection does not itself establish temporal causal direction.</small></div>}
        <button className="primary" disabled={Boolean(busy) || selectedVariables.length < 2 || !methodTypesSupported || !Number.isInteger(Number(maxSamples)) || Number(maxSamples) < 10 || !Number.isInteger(Number(seed)) || Number(seed) < 0} onClick={discover}>{busy === 'discovery' ? <><LoaderCircle size={15} className="spin"/> Discovering…</> : 'Discover possible relationships'}</button>
      </section>

      {investigation && <section className="card generic-step">
        <div className="card-head"><div><span className="section-kicker">3 · DISCOVERY RESULT</span><h2>Discovered graph</h2></div><span className={`badge ${investigation.status === 'SUCCESS' ? 'good' : 'warn'}`}>{label(investigation.status)}</span></div>
        {investigation.investigation_id && <p className="fingerprint">Investigation <code>{investigation.investigation_id}</code> · dataset <code>{investigation.dataset_id}</code> · spec v{investigation.specification_version}</p>}
        {investigation.graph ? <><p className="muted">{investigation.method === 'fci_kci' ? 'FCI/KCI · latent confounding is allowed; the PAG may retain unresolved endpoints.' : 'PC/Fisher-Z · relies on causal sufficiency; returned CPDAG edges may remain undirected.'} The graph is observational and is not causal proof.</p><CausalGraph variables={investigation.graph.variables} edges={investigation.graph.edges} backgroundKnowledge={Boolean(investigation.discovery_configuration?.background_constraints_enabled)}/><div className="generic-subhead"><h3>Discovery setup</h3></div><p className="muted">Selected: {investigation.selected_variables.map(variable => `${variable.display_name} (${variable.data_type}${variable.unit ? `, ${variable.unit}` : ''})`).join(' · ')}. Window: rows {investigation.window.start_row}–{investigation.window.end_row}. Method: {investigation.method}.</p><ul className="generic-reasons">{[...(investigation.assumptions ?? []), ...(investigation.capability_warnings ?? []), ...(investigation.limitations ?? [])].map((item, index) => <li key={index}>{item}</li>)}</ul></> : <div className="generic-warning">No graph was returned. {investigation.capability_warnings?.join(' ') ?? 'The requested discovery configuration is unsupported.'}</div>}
        <details><summary>Full discovery report and endpoint provenance</summary><pre className="json">{JSON.stringify(investigation, null, 2)}</pre></details>
      </section>}

      <section className="card generic-step snapshot-history">
        <div className="card-head"><div><span className="section-kicker">GRAPH HISTORY</span><h2>Compare discovery across windows</h2></div></div>
        <p className="muted">Each window runs the existing discovery workflow independently and stores a new immutable snapshot. Graph changes describe changes in the discovered representation, not confirmed causal changes.</p>
        <div className="form-grid"><label>Row windows (half-open; one start-end pair per line)<textarea value={snapshotWindowsText} onChange={event => setSnapshotWindowsText(event.target.value)} placeholder="0-500&#10;500-1000" rows={3}/><small>Every window must be within the dataset and contain at least 20 rows. Up to 50 windows per request.</small></label><label>Snapshot series ID<input value={snapshotSeriesId} onChange={event => setSnapshotSeriesId(event.target.value)} placeholder="Optional series name"/><small>Series are filtered by exact dataset and specification provenance.</small></label></div>
        <div className="generic-upload-row"><button className="primary" disabled={Boolean(busy) || !dataset || selectedVariables.length < 2 || !methodTypesSupported} onClick={createSnapshots}>{busy === 'snapshots' ? 'Discovering and storing snapshots…' : 'Create graph snapshots'}</button><button className="outline" disabled={Boolean(busy)} onClick={() => void loadSnapshots()}>Load graph history</button></div>
        {snapshots.length === 0 ? <p className="muted">No snapshots are loaded. Create snapshots or load this dataset’s stored history.</p> : <div className="snapshot-list">{snapshots.map(snapshot => <article className={`snapshot-row ${snapshot.status === 'SUCCESS' ? 'good' : 'warn'}`} key={snapshot.snapshot_id}><div><b>Rows {snapshot.window_start_row}–{snapshot.window_end_row}</b><span className={`badge ${snapshot.status === 'SUCCESS' ? 'good' : 'warn'}`}>{snapshot.status}</span><small>{snapshot.method} · {snapshot.snapshot_id} · {snapshot.series_id ?? 'no series'}</small></div><div className="snapshot-actions"><button className="outline" disabled={snapshot.status !== 'SUCCESS'} onClick={() => void openSnapshot(snapshot.snapshot_id)}>Open graph</button><small>{snapshot.investigation_id ? `Report ${snapshot.investigation_id}` : snapshot.failure_reasons.join('; ')}</small></div></article>)}</div>}
        {activeSnapshot && <div className="snapshot-detail"><div className="generic-subhead"><h3>Snapshot: rows {activeSnapshot.window_start_row}–{activeSnapshot.window_end_row}</h3><code>{activeSnapshot.snapshot_id}</code></div>{activeSnapshot.graph && <><p className="muted">{activeSnapshot.method} · dataset {activeSnapshot.dataset_fingerprint} · specification {activeSnapshot.specification_identifier} v{activeSnapshot.specification_version} · report {activeSnapshot.report_reference}</p><CausalGraph variables={activeSnapshot.graph.variables} edges={activeSnapshot.graph.edges} backgroundKnowledge={Boolean(activeSnapshot.discovery_configuration.background_constraints_enabled)}/></>}<ul className="generic-reasons">{[...activeSnapshot.assumptions, ...activeSnapshot.warnings, ...activeSnapshot.limitations, ...activeSnapshot.failure_reasons].map((reason, index) => <li key={index}>{reason}</li>)}</ul><details><summary>Snapshot provenance and original discovery report</summary><pre className="json">{JSON.stringify(activeSnapshot, null, 2)}</pre></details></div>}
        {snapshots.length >= 2 && <><div className="form-grid snapshot-compare-controls"><label>Earlier snapshot<select value={earlierSnapshotId} onChange={event => { setEarlierSnapshotId(event.target.value); setSnapshotComparison(null); }}>{snapshots.map(snapshot => <option key={snapshot.snapshot_id} value={snapshot.snapshot_id}>{snapshot.window_start_row}–{snapshot.window_end_row} · {snapshot.status} · {snapshot.snapshot_id}</option>)}</select></label><label>Later snapshot<select value={laterSnapshotId} onChange={event => { setLaterSnapshotId(event.target.value); setSnapshotComparison(null); }}>{snapshots.map(snapshot => <option key={snapshot.snapshot_id} value={snapshot.snapshot_id}>{snapshot.window_start_row}–{snapshot.window_end_row} · {snapshot.status} · {snapshot.snapshot_id}</option>)}</select></label></div><button className="outline" disabled={Boolean(busy) || !earlierSnapshotId || !laterSnapshotId || earlierSnapshotId === laterSnapshotId} onClick={compareSnapshots}>{busy === 'snapshot-comparison' ? 'Comparing…' : 'Compare selected snapshots'}</button></>}
        {snapshotComparison && <div className="snapshot-comparison"><div className={`generic-${snapshotComparison.comparable ? 'notice' : 'warning'}`}><b>{snapshotComparison.status}</b>{snapshotComparison.reasons.map((reason, index) => <p key={index}>{reason}</p>)}</div><div className="generic-summary"><span><b>{snapshotComparison.shared_variable_count}</b> shared variables</span><span><b>{snapshotComparison.edge_set_jaccard === null ? '—' : snapshotComparison.edge_set_jaccard.toFixed(3)}</b> edge Jaccard</span>{Object.entries(snapshotComparison.edge_change_counts).map(([name, count]) => <span key={name}><b>{count}</b> {label(name)} edges</span>)}</div><p className="muted">Variables only in earlier: {snapshotComparison.variables_only_in_earlier.join(', ') || 'none'} · only in later: {snapshotComparison.variables_only_in_later.join(', ') || 'none'}.</p>{snapshotComparison.comparable && <div className="table-wrap"><table><thead><tr><th>Relationship</th><th>Change</th><th>Earlier edge state / endpoints</th><th>Later edge state / endpoints</th></tr></thead><tbody>{snapshotComparison.edge_changes.map((change, index) => <tr key={`${change.variables.join('-')}-${index}`}><td>{change.variables.join(' — ')}</td><td>{label(change.category)}</td><td>{change.earlier ? `${label(String(change.earlier.edge_state))} · ${Array.isArray(change.earlier.endpoint_marks) ? (change.earlier.endpoint_marks as string[]).join(' / ') : ''}` : 'Absent'}</td><td>{change.later ? `${label(String(change.later.edge_state))} · ${Array.isArray(change.later.endpoint_marks) ? (change.later.endpoint_marks as string[]).join(' / ') : ''}` : 'Absent'}</td></tr>)}</tbody></table></div>}{snapshotComparison.edge_changes.some(change => change.category === 'ORIENTATION_CHANGED') && <p className="generic-caution">An orientation change is a change in graph representation. It does not prove that a causal relationship emerged or changed.</p>}<details><summary>Comparison and background-knowledge provenance</summary><pre className="json">{JSON.stringify(snapshotComparison, null, 2)}</pre></details></div>}
      </section>

      {investigation?.investigation_id && <>
        <section className="card generic-step">
          <div className="card-head"><div><span className="section-kicker">4 · OBSERVATIONAL EFFECT ANALYSIS</span><h2>Can the effect be identified and estimated?</h2></div></div>
          {(!outcome || !treatment) && <div className="generic-warning">Select a variable explicitly declared as an outcome and an intervention-eligible actionable treatment.</div>}
          <VariableSummary variable={variableMap.get(treatment)} title="Treatment"/>
          <VariableSummary variable={variableMap.get(outcome)} title="Outcome"/>
          <div className="form-grid">
            <label>Target treatment value<input type="number" step="any" value={targetValue} onChange={event => changeAnalysis(() => setTargetValue(event.target.value))} placeholder="Leave blank to run identification only"/></label>
            <label>Baseline treatment value<input type="number" step="any" value={baselineValue} onChange={event => changeAnalysis(() => setBaselineValue(event.target.value))} placeholder="Optional for continuous treatments"/></label>
          </div>
          {targetValue.trim() !== '' && <ConfirmationControls singleRegime={singleRegimeConfirmed} setSingleRegime={value => changeAnalysis(() => setSingleRegimeConfirmed(value))} temporalAvailable={temporalAvailable} temporal={temporalContinuityConfirmed} setTemporal={value => changeAnalysis(() => setTemporalContinuityConfirmed(value))}/ >}
          <p className="muted">This endpoint separates graph-based identification from estimation using observed data. A returned estimate is observational and depends on the stated graph and assumptions.</p>
          <button className="primary" disabled={Boolean(busy) || !treatment || !outcome || treatment === outcome} onClick={estimate}>{busy === 'effect' ? <><LoaderCircle size={15} className="spin"/> Checking identification and estimation…</> : 'Analyze selected effect'}</button>
          {effect && <EffectResult result={effect} current={effectIsCurrent}/>}
        </section>

        <section className="card generic-step">
          <div className="card-head"><div><span className="section-kicker">5 · MODEL-BASED WHAT-IF</span><h2>Simulate a treatment value</h2></div></div>
          <p className="generic-caution"><CircleHelp size={14}/>Model-based simulation from observationally fitted mechanisms. This is not an executed intervention or a verified real-world causal effect. The provider does not estimate parameter or graph uncertainty.</p>
          {!simulationPrecheck && <p className="muted">Simulation is enabled only after the backend reports an identified effect and a supported estimate, with a fully directed graph and supported declared mechanisms. The simulation provider performs its own final checks and may still abstain.</p>}
          {simulationPrecheck && !singleRegimeConfirmed && <p className="generic-warning">Confirm that this analysis window represents one consistent operating regime before running the model-based simulation.</p>}
          <button className="primary" disabled={Boolean(busy) || !simulationsEnabled} onClick={simulate}>{busy === 'simulation' ? <><LoaderCircle size={15} className="spin"/> Fitting and simulating…</> : 'Run what-if simulation'}</button>
          {simulation && <SimulationResult result={simulation}/>}
        </section>

        <section className="card generic-step">
          <div className="card-head"><div><span className="section-kicker">6 · CONSTRAINED CANDIDATE SEARCH</span><h2>Recommend among supplied candidates</h2></div></div>
          <p className="generic-caution"><CircleHelp size={14}/>Investigative model output only; never treat this result as an operational command. “Lowest cost” means the lowest numeric distance among the values you provide, not a financial or operating cost and not a global optimum.</p>
          <div className="form-grid">
            <label>Candidate treatment values<input value={candidateText} onChange={event => setCandidateText(event.target.value)} placeholder="e.g. 0.2, 0.5, 0.8"/><small>Provide 1–25 explicit finite values. No values are generated automatically.{variableMap.get(treatment)?.data_type === 'binary' ? ' Binary treatments accept only the declared 0/1 values; no interpolation.' : ''}</small></label>
            <label>Outcome goal<select value={goal} onChange={event => setGoal(event.target.value as typeof goal)}><option value="AT_MOST">At most threshold</option><option value="AT_LEAST">At least threshold</option></select></label>
            <label>Outcome threshold<input type="number" step="any" value={threshold} onChange={event => setThreshold(event.target.value)}/></label>
          </div>
          <button className="outline" disabled={Boolean(busy) || !simulationsEnabled || !candidateText.trim() || !threshold.trim()} onClick={recommend}>{busy === 'recommendation' ? <><LoaderCircle size={15} className="spin"/> Evaluating supplied candidates…</> : 'Evaluate and rank candidates'}</button>
          {recommendation && <RecommendationResult result={recommendation}/>}
        </section>
      </>}
    </>}
  </section>;
}

function VariableSummary({ variable, title }: { variable?: VariableSpecification; title: string }) {
  if (!variable) return null;
  return <div className="variable-summary"><b>{title}: {variable.display_name}</b><span>{variable.identifier} · {variable.data_type}{variable.unit ? ` · ${variable.unit}` : ''}</span><small>Roles: {variable.roles.join(', ')} · intervention eligible: {variable.intervention_eligible ? 'yes' : 'no'}{variable.validation?.minimum !== undefined ? ` · min ${variable.validation.minimum}` : ''}{variable.validation?.maximum !== undefined ? ` · max ${variable.validation.maximum}` : ''}</small></div>;
}

function ConfirmationControls({ singleRegime, setSingleRegime, temporalAvailable, temporal, setTemporal }: { singleRegime: boolean; setSingleRegime: (value: boolean) => void; temporalAvailable: boolean; temporal: boolean; setTemporal: (value: boolean) => void }) {
  return <div className="generic-confirmations"><label><input type="checkbox" checked={singleRegime} onChange={event => setSingleRegime(event.target.checked)}/><span><b>Confirm one consistent operating regime</b><small>This records your assumption; it does not verify that the selected window is stationary.</small></span></label>{temporalAvailable && <label><input type="checkbox" checked={temporal} onChange={event => setTemporal(event.target.checked)}/><span><b>Confirm temporal continuity</b><small>Use only if the selected ordered observations support this assumption.</small></span></label>}</div>;
}

function EffectResult({ result, current }: { result: GenericEffectResponse; current: boolean }) {
  const interval = result.effect?.ci_lower != null && result.effect?.ci_upper != null
    ? ` · interval ${display(result.effect.ci_lower)} to ${display(result.effect.ci_upper)}` : '';
  return <div className="generic-result">
    {!current && <div className="generic-warning">Analysis inputs changed after this result. Run the effect analysis again before using it to enable simulation.</div>}
    <div className="generic-result-head"><b>Identification</b><span className={`badge ${result.identification.status === 'IDENTIFIED' ? 'good' : 'warn'}`}>{result.identification.status}</span><b>Estimation</b><span className={`badge ${result.estimation.status === 'ESTIMATED' ? 'good' : 'warn'}`}>{result.estimation.status}</span></div>
    {result.effect && <div className="generic-estimate"><b>Observational estimate: {display(result.effect.estimated_effect)} {result.effect.effect_unit ?? ''}{interval}</b><small>Estimated using observed data under the returned graph and assumptions; no intervention was executed.</small></div>}
    {result.identification.reasoning?.length ? <ReasonList title="Identification explanation" items={result.identification.reasoning}/> : null}
    {result.estimation.reason && <p className="generic-warning">Estimation: {result.estimation.reason}</p>}
    {result.adjustment_set?.length > 0 && <p className="muted">Adjustment set: {result.adjustment_set.map(label).join(', ')}</p>}
    {result.support_and_positivity && <details><summary>Support and positivity diagnostics</summary><pre className="json">{JSON.stringify(result.support_and_positivity, null, 2)}</pre></details>}
    <ReasonList title="Assumptions and limitations" items={[...result.assumptions, ...result.limitations]}/>
    <details><summary>Full effect report and provenance</summary><pre className="json">{JSON.stringify(result, null, 2)}</pre></details>
  </div>;
}

function SimulationResult({ result }: { result: GenericSimulationResponse }) {
  return <div className={`generic-result ${result.status === 'SIMULATED' ? 'result-ok' : 'result-warn'}`}>
    <div className="generic-result-head"><b>Simulation status</b><span className={`badge ${result.status === 'SIMULATED' ? 'good' : 'warn'}`}>{result.status}</span></div>
    {result.status === 'SIMULATED' && result.baseline_outcome && result.intervention_outcome && <div className="generic-summary simulation-summary"><span>Baseline outcome mean <b>{display(result.baseline_outcome.mean)} {result.outcome_unit ?? ''}</b></span><span>Intervention outcome mean <b>{display(result.intervention_outcome.mean)} {result.outcome_unit ?? ''}</b></span><span>Difference <b>{display(result.estimated_difference)} {result.estimated_difference_unit ?? ''}</b></span></div>}
    {result.reasons?.length > 0 && <ReasonList title="Why simulation did not run" items={result.reasons}/>}
    <p className="muted">Model-based simulation from observationally fitted mechanisms; no intervention was executed. The paired simulation spread is not a confidence interval.</p>
    {result.mechanisms?.length > 0 && <MechanismSummary mechanisms={result.mechanisms}/>}
    <ReasonList title="Assumptions and limitations" items={[...(result.assumptions ?? []), ...(result.limitations ?? [])]}/>
    <details><summary>Full simulation report and provenance</summary><pre className="json">{JSON.stringify(result, null, 2)}</pre></details>
  </div>;
}

function RecommendationResult({ result }: { result: GenericRecommendationResponse }) {
  return <div className={`generic-result ${result.status === 'RECOMMENDED' ? 'result-ok' : 'result-warn'}`}>
    <div className="generic-result-head"><b>Recommendation status</b><span className={`badge ${result.status === 'RECOMMENDED' ? 'good' : 'warn'}`}>{result.status}</span></div>
    <p className="muted">Requested goal: {result.goal === 'AT_MOST' ? 'at most' : 'at least'} {display(result.outcome_threshold)} {result.outcome_unit ?? ''}.</p>
    {result.status === 'RECOMMENDED' && result.selected_candidate && <div className="generic-recommended"><b>Selected supplied candidate: {display(result.selected_candidate.candidate_value)} {result.treatment_unit ?? ''}</b><span>Predicted outcome mean {display(result.selected_candidate.predicted_outcome.mean)} {result.outcome_unit ?? ''} · numeric-distance cost {display(result.selected_candidate.cost)} (rank {result.selected_candidate.cost_rank})</span></div>}
    {result.status === 'NO_FEASIBLE_CANDIDATE' && <div className="generic-warning"><b>No supplied candidate met the requested goal.</b>{result.closest_candidate && <p>Closest evaluated candidate: {display(result.closest_candidate.candidate_value)} · {String(result.closest_candidate.reason ?? '')}</p>}</div>}
    {result.status === 'ABSTAINED' && <ReasonList title="Why the recommendation abstained" items={result.abstention_reasons}/>}
    <div className="table-wrap"><table><thead><tr><th>Value</th><th>Simulation</th><th>Goal met</th><th>Predicted outcome mean</th><th>Difference vs baseline</th><th>Distance cost / rank</th><th>Reason</th></tr></thead><tbody>{result.candidate_results.map(candidate => <tr key={candidate.candidate_value}><td>{display(candidate.candidate_value)} {result.treatment_unit ?? ''}</td><td>{candidate.simulation_status}</td><td>{candidate.feasible === null ? 'Not evaluated' : candidate.feasible ? 'Yes' : 'No'}</td><td>{display(candidate.predicted_outcome?.mean)} {result.outcome_unit ?? ''}</td><td>{display(candidate.estimated_difference_from_baseline)} {candidate.simulation_report?.estimated_difference_unit ?? ''}</td><td>{display(candidate.cost)} / {candidate.cost_rank}</td><td>{candidate.rejection_reasons.join('; ') || '—'}</td></tr>)}</tbody></table></div>
    <p className="generic-caution">{result.policy_statement}</p>
    <p className="muted">Cost: {result.cost_definition} Tie-break: {result.tie_breaker}</p>
    {result.mechanisms.length > 0 && <MechanismSummary mechanisms={result.mechanisms}/>}
    <ReasonList title="Assumptions and limitations" items={[...result.assumptions, ...result.limitations]}/>
    <details><summary>Full recommendation report and provenance</summary><pre className="json">{JSON.stringify(result, null, 2)}</pre></details>
  </div>;
}

function MechanismSummary({ mechanisms }: { mechanisms: Array<Record<string, unknown>> }) {
  return <div className="mechanism-summary"><b>Fitted mechanism checks</b><ul>{mechanisms.map((mechanism, index) => {
    const diagnostics = mechanism.diagnostics as Record<string, unknown> | undefined;
    const detail = [
      typeof diagnostics?.n_rows === 'number' ? `${diagnostics.n_rows} rows` : null,
      typeof diagnostics?.condition_number === 'number' ? `condition ${display(diagnostics.condition_number)}` : null,
      typeof diagnostics?.converged === 'boolean' ? `converged ${diagnostics.converged ? 'yes' : 'no'}` : null,
      typeof diagnostics?.n_positive === 'number' && typeof diagnostics?.n_negative === 'number' ? `${diagnostics.n_positive} positive / ${diagnostics.n_negative} negative` : null,
    ].filter(Boolean).join(' · ');
    return <li key={index}><b>{label(String(mechanism.variable ?? 'Variable'))}</b> · {String(mechanism.method ?? 'method not reported')}{detail ? ` · ${detail}` : ''}{typeof mechanism.noise_assumption === 'string' ? <small>{mechanism.noise_assumption}</small> : null}</li>;
  })}</ul></div>;
}

function ReasonList({ title, items }: { title: string; items: string[] }) {
  if (!items.length) return null;
  return <div className="generic-reasons-block"><b>{title}</b><ul className="generic-reasons">{items.map((item, index) => <li key={`${index}-${item}`}>{item}</li>)}</ul></div>;
}
