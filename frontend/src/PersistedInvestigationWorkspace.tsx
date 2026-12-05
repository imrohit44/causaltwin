import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, Clock3, Database, LoaderCircle, RefreshCw, Save, Search } from 'lucide-react';
import {
  persistedInvestigationId,
  WorkflowApiError,
  type InvestigationEvent,
  type InvestigationSnapshot,
  type PersistedInvestigationId,
} from './api/workflow';
import {
  clearWorkflowRecovery,
  loadWorkflowInvestigation,
  readWorkflowRecovery,
  recoveryContextFor,
  recoveryMatches,
  saveWorkflowRecovery,
  createPersistedWorkflowInvestigation,
  type WorkflowRecoveryContext,
  type WorkflowRecoveryStorage,
} from './workflowRecovery';

type BusyAction = 'recover' | 'create' | 'open' | 'refresh' | '';

function storage(): WorkflowRecoveryStorage | null {
  try { return window.localStorage; } catch { return null; }
}

function errorText(error: unknown): string {
  if (error instanceof WorkflowApiError) return `HTTP ${error.status}: ${error.message}`;
  if (error instanceof TypeError) return 'Could not reach the CausalTwin API. Check the connection and try again.';
  return error instanceof Error ? error.message : String(error);
}

function ContextSummary({ context }: { context: WorkflowRecoveryContext }) {
  return <div className="workflow-context-grid">
    <span>Persisted investigation <code>{context.investigation_id}</code></span>
    <span>Dataset <code>{context.dataset_id}</code></span>
    <span>Specification <code>{context.specification_id} · v{context.specification_version}</code></span>
  </div>;
}

export default function PersistedInvestigationWorkspace() {
  const [problem, setProblem] = useState('');
  const [datasetIdInput, setDatasetIdInput] = useState('');
  const [openIdInput, setOpenIdInput] = useState('');
  const [assumptions, setAssumptions] = useState('');
  const [investigation, setInvestigation] = useState<InvestigationSnapshot | null>(null);
  const [events, setEvents] = useState<InvestigationEvent[]>([]);
  const [context, setContext] = useState<WorkflowRecoveryContext | null>(null);
  const [recoveryMessage, setRecoveryMessage] = useState('');
  const [error, setError] = useState('');
  const [busy, setBusy] = useState<BusyAction>('');
  const recovered = useRef(false);

  const installLoaded = (record: InvestigationSnapshot, history: InvestigationEvent[]) => {
    setInvestigation(record);
    setEvents(history);
    setContext(recoveryContextFor(record));
    setOpenIdInput(record.investigation_id);
    setDatasetIdInput(record.dataset_id);
  };

  const saveContext = (record: InvestigationSnapshot) => {
    const next = recoveryContextFor(record);
    setContext(next);
    try {
      const target = storage();
      if (!target) throw new Error('Browser storage is unavailable.');
      saveWorkflowRecovery(target, next);
      setRecoveryMessage('The investigation ID and dataset/specification references are saved for refresh recovery. No telemetry or report payload is stored in the browser.');
    } catch {
      setRecoveryMessage('This investigation is open, but browser storage is unavailable. Copy its ID to reopen it after refresh.');
    }
  };

  const openAndLoad = async (id: PersistedInvestigationId, expected?: WorkflowRecoveryContext) => {
    setInvestigation(null);
    setEvents([]);
    setError('');
    const loaded = await loadWorkflowInvestigation(id);
    if (expected && !recoveryMatches(expected, loaded.investigation)) {
      throw new Error('Saved recovery details do not match the current investigation record. Nothing stale was displayed; reopen by ID or clear the saved context.');
    }
    installLoaded(loaded.investigation, loaded.events);
    saveContext(loaded.investigation);
  };

  useEffect(() => {
    if (recovered.current) return;
    recovered.current = true;
    let saved: WorkflowRecoveryStorage | null;
    try { saved = storage(); } catch { saved = null; }
    if (!saved) {
      setRecoveryMessage('Browser storage is unavailable. You can still open an investigation by ID, but it will not be restored automatically after refresh.');
      return;
    }
    const result = readWorkflowRecovery(saved);
    if (result.status === 'EMPTY') return;
    if (result.status === 'INVALID') {
      setRecoveryMessage(result.message);
      return;
    }
    setContext(result.context);
    setOpenIdInput(result.context.investigation_id);
    setDatasetIdInput(result.context.dataset_id);
    setBusy('recover');
    setError('');
    void openAndLoad(result.context.investigation_id, result.context)
      .catch(reason => {
        setInvestigation(null);
        setEvents([]);
        setError(`Could not restore ${result.context.investigation_id}: ${errorText(reason)}`);
        setRecoveryMessage('The saved reference remains available. Check the ID or API connection, then retry or open another investigation.');
      })
      .finally(() => setBusy(''));
  // Recovery is intentionally run once on initial application load.
  // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  const create = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy('create'); setError(''); setInvestigation(null); setEvents([]);
    try {
      const created = await createPersistedWorkflowInvestigation(storage(), {
        dataset_id: datasetIdInput.trim(),
        problem_statement: problem.trim(),
        assumptions: assumptions.split(/\r?\n/).map(value => value.trim()).filter(Boolean),
        actor: 'user',
      });
      const next = recoveryContextFor(created.investigation);
      setContext(next);
      setOpenIdInput(next.investigation_id);
      try {
        if (!created.recovery_saved) throw new Error('Browser storage is unavailable.');
        setRecoveryMessage('Investigation created. Its ID and dataset/specification references are saved for refresh recovery.');
      } catch {
        setRecoveryMessage('Investigation created, but browser storage is unavailable. Copy the persisted investigation ID to reopen it later.');
      }
      installLoaded(created.investigation, created.events);
    } catch (reason) {
      setError(`Could not create or load the investigation: ${errorText(reason)}`);
    } finally { setBusy(''); }
  };

  const openExisting = async (event: React.FormEvent) => {
    event.preventDefault();
    setBusy('open');
    try {
      const id = persistedInvestigationId(openIdInput.trim());
      await openAndLoad(id);
    } catch (reason) {
      setInvestigation(null); setEvents([]);
      setError(`Could not open persisted investigation: ${errorText(reason)}`);
    } finally { setBusy(''); }
  };

  const refresh = async () => {
    if (!context) return;
    setBusy('refresh');
    try { await openAndLoad(context.investigation_id, context); }
    catch (reason) { setInvestigation(null); setEvents([]); setError(`Could not refresh investigation: ${errorText(reason)}`); }
    finally { setBusy(''); }
  };

  const clearSavedContext = () => {
    try {
      const target = storage();
      if (!target) throw new Error('Browser storage is unavailable.');
      clearWorkflowRecovery(target);
      setContext(null); setInvestigation(null); setEvents([]); setRecoveryMessage('Saved recovery context cleared.'); setError('');
    } catch { setError('Could not clear saved recovery information from browser storage.'); }
  };

  return <div className="persisted-workspace">
    <div className="workflow-intro"><Database size={18}/><div><b>Persisted investigation workflow</b><p>Create and reopen a durable problem-solving record. This workspace does not replace the generic discovery report or its analysis controls.</p></div></div>

    {recoveryMessage && <div className="workflow-notice" role="status">{recoveryMessage}<button className="text-button" onClick={clearSavedContext}>Clear browser recovery data</button></div>}
    {error && <div className="workflow-error" role="alert"><AlertTriangle size={16}/><span>{error}</span><button className="text-button" onClick={() => setError('')}>Dismiss</button></div>}

    {context && <section className="card workflow-current">
      <div className="card-head"><div><span className="section-kicker">LAST OPENED RECORD</span><h2>Refresh recovery context</h2></div>
        <button className="outline" disabled={Boolean(busy)} onClick={() => void refresh()}><RefreshCw size={14}/>{busy === 'refresh' ? 'Refreshing…' : 'Reload record and history'}</button>
      </div>
      <ContextSummary context={context}/>
      <p className="muted">Only these identifiers are stored locally. The dataset itself, telemetry, and prediction reports are not written to browser storage.</p>
      <p className="workflow-unverified">Dataset availability is not independently checked here; the backend has no dataset metadata lookup route. Record and event history are loaded from persisted workflow APIs.</p>
      <button className="text-button" onClick={clearSavedContext}>Clear saved recovery context</button>
    </section>}

    <div className="workflow-forms">
      <section className="card">
        <div className="card-head"><div><span className="section-kicker">CREATE</span><h2>Start an investigation</h2></div><Save size={16}/></div>
        <p className="muted">Upload the dataset first in Generic datasets, then enter its registered dataset ID. The API resolves its specification and fingerprint.</p>
        <form className="workflow-form" onSubmit={create}>
          <label>Registered dataset ID<input required value={datasetIdInput} onChange={event => setDatasetIdInput(event.target.value)} placeholder="ds_…"/></label>
          <label>Operational problem statement<textarea required rows={3} value={problem} onChange={event => setProblem(event.target.value)} placeholder="Describe what is failing or changing."/></label>
          <label>Initial assumptions (optional, one per line)<textarea rows={2} value={assumptions} onChange={event => setAssumptions(event.target.value)} placeholder="Assumptions are recorded as supplied."/></label>
          <button className="primary" disabled={Boolean(busy) || !datasetIdInput.trim() || !problem.trim()}>{busy === 'create' ? <><LoaderCircle size={14} className="spin"/> Creating…</> : 'Create persisted investigation'}</button>
        </form>
      </section>

      <section className="card">
        <div className="card-head"><div><span className="section-kicker">OPEN</span><h2>Load an existing record</h2></div><Search size={16}/></div>
        <p className="muted">Use the persisted workflow investigation ID. A discovery report ID from the generic analysis flow is a different identifier.</p>
        <form className="workflow-form" onSubmit={openExisting}>
          <label>Persisted investigation ID<input required value={openIdInput} onChange={event => setOpenIdInput(event.target.value)} placeholder="inv_…"/></label>
          <button className="outline" disabled={Boolean(busy) || !openIdInput.trim()}>{busy === 'open' ? <><LoaderCircle size={14} className="spin"/> Loading…</> : 'Open record and event history'}</button>
        </form>
      </section>
    </div>

    {busy === 'recover' && <div className="workflow-loading" role="status"><LoaderCircle size={16} className="spin"/> Restoring the saved investigation and event history…</div>}

    {investigation && context && <>
      <section className="card workflow-record">
        <div className="card-head"><div><span className="section-kicker">PERSISTED INVESTIGATION · REVISION {investigation.revision}</span><h2>{investigation.problem_statement}</h2></div><span className="badge neutral">{investigation.status}</span></div>
        <ContextSummary context={context}/>
        <div className="workflow-record-grid">
          <div><small>Confirmed objective</small><b>{investigation.confirmed_objective ?? 'Not confirmed'}</b></div>
          <div><small>Confirmed outcome</small><b>{investigation.confirmed_outcome_variable ?? 'Not confirmed'}</b></div>
          <div><small>Selected graph</small><b>{investigation.selected_graph?.kind ?? 'None attached'}</b></div>
          <div><small>Last updated</small><b>{new Date(investigation.updated_at).toLocaleString()}</b></div>
        </div>
        <p className="muted">This page only creates and reloads workflow records. Objective/outcome confirmation, mapping, graph attachment, and prediction controls are not part of this UI step.</p>
        <details><summary>Investigation provenance and assumptions</summary><pre className="json">{JSON.stringify({ provenance: investigation.provenance, assumptions: investigation.assumptions, selected_graph: investigation.selected_graph }, null, 2)}</pre></details>
      </section>

      <section className="card workflow-history">
        <div className="card-head"><div><span className="section-kicker">APPEND-ONLY HISTORY</span><h2>Investigation events</h2></div><span className="badge neutral">{events.length} events</span></div>
        {events.length === 0 ? <p className="muted">No events were returned for this investigation.</p> : <ol>{events.map(item => <li key={item.event_id}>
          <div className="workflow-event-head"><b>{item.event_type.replace(/_/g, ' ')}</b><time dateTime={item.timestamp}>{new Date(item.timestamp).toLocaleString()}</time></div>
          <small>Revision {item.revision} · actor {item.actor} · source {item.source} · <code>{item.event_id}</code></small>
          <details><summary>Event payload and provenance</summary><pre className="json">{JSON.stringify({ payload: item.payload, provenance: item.provenance }, null, 2)}</pre></details>
        </li>)}</ol>}
      </section>
    </>}

    {!investigation && busy !== 'recover' && !error && <div className="workflow-empty"><Clock3 size={17}/><span>No persisted investigation is currently loaded. Create one or open it by ID.</span></div>}
  </div>;
}

