import { useEffect, useRef, useState } from 'react';
import { AlertTriangle, Clock3, Database, LoaderCircle, RefreshCw, Save, Search } from 'lucide-react';
import {
  persistedInvestigationId,
  type DiscoveryReportId,
  type EngineerGraphId,
  type GraphSnapshotId,
  suggestWorkflowObjective,
  suggestWorkflowOutcome,
  suggestWorkflowVariableMapping,
  WorkflowApiError,
  type InvestigationEvent,
  type InvestigationSnapshot,
  type AttachWorkflowGraphReferenceRequest,
  type EngineerGraphRegistrationResponse,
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
import {
  appendSuggestionEvent,
  confirmObjectiveSuggestion as confirmObjectiveEvent,
  confirmOutcomeSuggestion as confirmOutcomeEvent,
  confirmVariableMappingSuggestion as confirmVariableMappingEvent,
  createWorkflowSubmissionGate,
  pendingObjectiveSuggestions,
  pendingOutcomeSuggestions,
  pendingVariableMappingSuggestions,
} from './workflowSuggestions';
import { attachWorkflowGraphAndRefresh, registerEngineerGraphDeclaration } from './workflowGraphActions';

type BusyAction = 'recover' | 'create' | 'open' | 'refresh' | 'objective-suggest' | 'objective-confirm' | 'outcome-suggest' | 'outcome-confirm' | 'mapping-suggest' | 'mapping-confirm' | 'graph-register' | 'graph-attach' | '';

function storage(): WorkflowRecoveryStorage | null {
  try { return window.localStorage; } catch { return null; }
}

function errorText(error: unknown): string {
  if (error instanceof WorkflowApiError) {
    const details = error.details as { compatibility?: { issues?: Array<{ code?: string; message?: string; variable?: string | null }> } } | null;
    const issues = details?.compatibility?.issues?.map(issue =>
      `${issue.code ?? 'validation'}${issue.variable ? ` (${issue.variable})` : ''}: ${issue.message ?? 'incompatible declaration'}`,
    ) ?? [];
    return `HTTP ${error.status}: ${error.message}${issues.length ? ` Details: ${issues.join('; ')}` : ''}`;
  }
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
  const [actionNotice, setActionNotice] = useState('');
  const [objectiveDraft, setObjectiveDraft] = useState('');
  const [outcomeDraft, setOutcomeDraft] = useState('');
  const [mappingSourceDraft, setMappingSourceDraft] = useState('');
  const [mappingVariableDraft, setMappingVariableDraft] = useState('');
  const [observationalKind, setObservationalKind] = useState<'report' | 'snapshot'>('report');
  const [discoveryReportDraft, setDiscoveryReportDraft] = useState('');
  const [graphSnapshotDraft, setGraphSnapshotDraft] = useState('');
  const [engineerGraphIdDraft, setEngineerGraphIdDraft] = useState('');
  const [engineerGraphVersionDraft, setEngineerGraphVersionDraft] = useState('1');
  const [engineerVariablesDraft, setEngineerVariablesDraft] = useState('');
  const [engineerEdgesDraft, setEngineerEdgesDraft] = useState('');
  const [engineerAuthorDraft, setEngineerAuthorDraft] = useState('');
  const [engineerSourceDraft, setEngineerSourceDraft] = useState('');
  const [engineerDeclaredAtDraft, setEngineerDeclaredAtDraft] = useState(() => {
    const now = new Date();
    return new Date(now.getTime() - now.getTimezoneOffset() * 60_000).toISOString().slice(0, 16);
  });
  const [engineerAssumptionsDraft, setEngineerAssumptionsDraft] = useState('');
  const [registeredEngineerGraph, setRegisteredEngineerGraph] = useState<EngineerGraphRegistrationResponse | null>(null);
  const [engineerAttachNeedsRetry, setEngineerAttachNeedsRetry] = useState(false);
  const [error, setError] = useState('');
  const [busy, setBusy] = useState<BusyAction>('');
  const recovered = useRef(false);
  const actionGate = useRef<ReturnType<typeof createWorkflowSubmissionGate> | null>(null);
  if (!actionGate.current) actionGate.current = createWorkflowSubmissionGate();
  const objectiveSuggestionItems = pendingObjectiveSuggestions(events);
  const outcomeSuggestionItems = pendingOutcomeSuggestions(events);
  const mappingSuggestionItems = pendingVariableMappingSuggestions(events);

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

  const runSuggestionAction = async (action: BusyAction, operation: () => Promise<void>) => {
    if (!investigation) return;
    await actionGate.current!(async () => {
      setBusy(action); setError(''); setActionNotice('');
      try {
        await operation();
      } catch (reason) {
        const message = errorText(reason);
        setError(message);
        if (reason instanceof WorkflowApiError && reason.status === 404 && action !== 'graph-attach' && action !== 'graph-register') {
          setInvestigation(null); setEvents([]);
        } else if (reason instanceof WorkflowApiError && reason.status === 409) {
          // A consumed suggestion or stale revision may have changed server state.
          // Refresh so the visible pending suggestions match the current history.
          try {
            const loaded = await loadWorkflowInvestigation(investigation.investigation_id);
            installLoaded(loaded.investigation, loaded.events);
            setActionNotice('The server record was refreshed after the conflict. Review the current suggestion history before trying again.');
          } catch (refreshError) {
            setInvestigation(null); setEvents([]);
            setError(`${message} Current server state could not be reloaded: ${errorText(refreshError)}`);
          }
        }
      } finally {
        setBusy('');
      }
    });
  };

  const recordObjectiveSuggestion = () => runSuggestionAction('objective-suggest', async () => {
    const value = objectiveDraft.trim();
    if (!value) throw new Error('Enter an objective candidate to record as an unconfirmed suggestion.');
    const result = await suggestWorkflowObjective(investigation!.investigation_id, { objective: value, actor: 'user' });
    setEvents(current => appendSuggestionEvent(current, result.event));
    setObjectiveDraft('');
    setActionNotice('Objective recorded as a suggestion. It is not confirmed until you explicitly confirm this event.');
  });

  const confirmObjective = (suggestion: { event: InvestigationEvent; value: string }) => runSuggestionAction('objective-confirm', async () => {
    await confirmObjectiveEvent(investigation!.investigation_id, suggestion, new Date().toISOString(), async () => {
      setInvestigation(null); setEvents([]);
      const loaded = await loadWorkflowInvestigation(investigation!.investigation_id);
      installLoaded(loaded.investigation, loaded.events);
      setActionNotice(`Objective confirmed in revision ${loaded.investigation.revision}. Investigation and event history were refreshed.`);
    });
  });

  const recordOutcomeSuggestion = () => runSuggestionAction('outcome-suggest', async () => {
    const value = outcomeDraft.trim();
    if (!value) throw new Error('Enter a declared variable identifier to record as an outcome suggestion.');
    const result = await suggestWorkflowOutcome(investigation!.investigation_id, { outcome_variable: value, actor: 'user' });
    setEvents(current => appendSuggestionEvent(current, result.event));
    setOutcomeDraft('');
    setActionNotice('Outcome recorded as a suggestion. It is not confirmed until you explicitly confirm this event.');
  });

  const confirmOutcome = (suggestion: { event: InvestigationEvent; value: string }) => runSuggestionAction('outcome-confirm', async () => {
    await confirmOutcomeEvent(investigation!.investigation_id, suggestion, new Date().toISOString(), async () => {
      setInvestigation(null); setEvents([]);
      const loaded = await loadWorkflowInvestigation(investigation!.investigation_id);
      installLoaded(loaded.investigation, loaded.events);
      setActionNotice(`Outcome confirmed in revision ${loaded.investigation.revision}. Investigation and event history were refreshed.`);
    });
  });

  const recordVariableMappingSuggestion = () => runSuggestionAction('mapping-suggest', async () => {
    const sourceColumn = mappingSourceDraft.trim();
    const variableId = mappingVariableDraft.trim();
    if (!sourceColumn || !variableId) throw new Error('Enter both a registered source column and a declared variable identifier.');
    const result = await suggestWorkflowVariableMapping(investigation!.investigation_id, {
      source_column: sourceColumn,
      variable_id: variableId,
      actor: 'user',
    });
    setInvestigation(null); setEvents([]);
    const loaded = await loadWorkflowInvestigation(investigation!.investigation_id);
    installLoaded(loaded.investigation, loaded.events);
    setMappingSourceDraft(''); setMappingVariableDraft('');
    setActionNotice(result.suggestion_event
      ? 'Mapping recorded as an unconfirmed suggestion. Review its exact source, target, and event before confirming.'
      : 'Mapping suggestion was recorded and the record refreshed. The endpoint returned no suggestion event; inspect the loaded history before confirming.');
  });

  const confirmVariableMapping = (suggestion: (typeof mappingSuggestionItems)[number]) => runSuggestionAction('mapping-confirm', async () => {
    await confirmVariableMappingEvent(investigation!.investigation_id, suggestion, new Date().toISOString(), async () => {
      setInvestigation(null); setEvents([]);
      const loaded = await loadWorkflowInvestigation(investigation!.investigation_id);
      installLoaded(loaded.investigation, loaded.events);
      setActionNotice(`Mapping confirmed in revision ${loaded.investigation.revision}. Investigation and event history were refreshed.`);
    });
  });

  const refreshAfterGraphAttachment = async () => {
    setInvestigation(null); setEvents([]);
    const loaded = await loadWorkflowInvestigation(investigation!.investigation_id);
    installLoaded(loaded.investigation, loaded.events);
    setActionNotice(`Graph attached in revision ${loaded.investigation.revision}. Investigation and event history were refreshed. Graph attachment records a reference and lineage check; it does not establish causal truth or identification.`);
  };

  const attachObservationalGraph = () => runSuggestionAction('graph-attach', async () => {
    let reference: AttachWorkflowGraphReferenceRequest;
    if (observationalKind === 'report') {
      const reportId = discoveryReportDraft.trim();
      if (!reportId) throw new Error('Enter the existing discovery report ID.');
      reference = { kind: 'OBSERVATIONAL_DISCOVERY', report_id: reportId as DiscoveryReportId };
    } else {
      const snapshotId = graphSnapshotDraft.trim();
      if (!snapshotId) throw new Error('Enter the existing graph snapshot ID.');
      reference = { kind: 'OBSERVATIONAL_DISCOVERY', snapshot_id: snapshotId as GraphSnapshotId };
    }
    await attachWorkflowGraphAndRefresh(investigation!.investigation_id, { actor: 'user', reference }, refreshAfterGraphAttachment);
    setActionNotice('Observational discovery reference attached. Its graph remains distinct from any engineer-declared graph; attachment does not establish causal identification.');
  });

  const declareEngineerGraph = () => runSuggestionAction('graph-register', async () => {
    if (registeredEngineerGraph) throw new Error('A graph has already been registered in this session. Attach it or clear the registration result before declaring another graph.');
    const graphId = engineerGraphIdDraft.trim();
    const graphVersion = engineerGraphVersionDraft.trim();
    const variables = engineerVariablesDraft.split(/\r?\n/).map(value => value.trim()).filter(Boolean);
    const edgeLines = engineerEdgesDraft.split(/\r?\n/).map(value => value.trim()).filter(Boolean);
    const assumptions = engineerAssumptionsDraft.split(/\r?\n/).map(value => value.trim()).filter(Boolean);
    const author = engineerAuthorDraft.trim();
    const source = engineerSourceDraft.trim();
    if (!graphId || !graphVersion || !author || !source || !engineerDeclaredAtDraft || !variables.length || !assumptions.length) {
      throw new Error('Complete graph ID, version, variables, author, source, declaration time, and at least one explicit assumption.');
    }
    const edges = edgeLines.map((line, index) => {
      const match = line.match(/^([A-Za-z_][A-Za-z0-9_.-]*)\s*->\s*([A-Za-z_][A-Za-z0-9_.-]*)$/);
      if (!match) throw new Error(`Edge line ${index + 1} must use the form source -> target with variable identifiers.`);
      return { source: match[1], target: match[2] };
    });
    const declaredAt = new Date(engineerDeclaredAtDraft);
    if (!Number.isFinite(declaredAt.getTime())) throw new Error('Enter a valid declaration time.');
    const registered = await registerEngineerGraphDeclaration(investigation!.dataset_id, {
      graph_id: graphId as EngineerGraphId,
      graph_version: graphVersion,
      variable_ids: variables,
      edges,
      author,
      source,
      declared_at: declaredAt.toISOString(),
      assumptions,
    }, setRegisteredEngineerGraph);
    setEngineerGraphIdDraft(registered.declaration.graph_id);
    setActionNotice(`Engineer-declared graph ${registered.declaration.graph_id} was registered and compatibility-checked. These checks verify dataset/schema compatibility, not whether the declared edges are causally true.`);
  });

  const attachRegisteredEngineerGraph = () => runSuggestionAction('graph-attach', async () => {
    if (!registeredEngineerGraph) throw new Error('Register an engineer-declared graph before attaching it.');
    try {
      await attachWorkflowGraphAndRefresh(investigation!.investigation_id, {
        actor: 'user',
        reference: { kind: 'ENGINEER_DECLARED', graph_id: registeredEngineerGraph.declaration.graph_id },
      }, refreshAfterGraphAttachment);
      setEngineerAttachNeedsRetry(false);
    } catch (reason) {
      setEngineerAttachNeedsRetry(true);
      setActionNotice(`Graph ${registeredEngineerGraph.declaration.graph_id} remains registered. Retry the attachment below; registration will not be repeated.`);
      throw reason;
    }
  });

  const attachExistingEngineerGraphById = () => runSuggestionAction('graph-attach', async () => {
    const graphId = engineerGraphIdDraft.trim();
    if (!graphId) throw new Error('Enter the ID of an already registered engineer-declared graph.');
    await attachWorkflowGraphAndRefresh(investigation!.investigation_id, {
      actor: 'user', reference: { kind: 'ENGINEER_DECLARED', graph_id: graphId as EngineerGraphId },
    }, refreshAfterGraphAttachment);
    setActionNotice(`Stored engineer-declared graph ${graphId} attached after server-side lineage checks. Attachment does not validate causal truth or identification.`);
  });

  return <div className="persisted-workspace">
    <div className="workflow-intro"><Database size={18}/><div><b>Persisted investigation workflow</b><p>Create and reopen a durable problem-solving record. This workspace does not replace the generic discovery report or its analysis controls.</p></div></div>

    {recoveryMessage && <div className="workflow-notice" role="status">{recoveryMessage}<button className="text-button" onClick={clearSavedContext}>Clear browser recovery data</button></div>}
    {actionNotice && <div className="workflow-notice" role="status">{actionNotice}</div>}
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
        <p className="muted">This page records and confirms objective, outcome, and variable-mapping suggestions. Suggestions are user-entered candidates; this API does not generate an interpretation or infer a mapping automatically.</p>
        <details><summary>Investigation provenance and assumptions</summary><pre className="json">{JSON.stringify({ provenance: investigation.provenance, assumptions: investigation.assumptions, selected_graph: investigation.selected_graph }, null, 2)}</pre></details>
      </section>

      <section className="workflow-forms workflow-objective-outcome">
        <article className="card">
          <div className="card-head"><div><span className="section-kicker">OBJECTIVE</span><h2>Record an objective candidate</h2></div></div>
          <p className="muted">Enter a proposed objective for the problem statement. Submitting records it as an unconfirmed suggestion; it does not change confirmed investigation state.</p>
          <form className="workflow-form" onSubmit={event => { event.preventDefault(); void recordObjectiveSuggestion(); }}>
            <label>Objective suggestion<textarea rows={3} value={objectiveDraft} onChange={event => setObjectiveDraft(event.target.value)} placeholder="For example, reduce the frequency of the reported failure."/></label>
            <button className="outline" disabled={Boolean(busy) || !objectiveDraft.trim()}>{busy === 'objective-suggest' ? <><LoaderCircle size={14} className="spin"/> Recording suggestion…</> : 'Record objective suggestion'}</button>
          </form>
          {investigation.confirmed_objective && <div className="workflow-confirmed"><b>Confirmed objective</b><span>{investigation.confirmed_objective}</span></div>}
          {objectiveSuggestionItems.length === 0 ? <p className="muted">There are no unconfirmed objective suggestions.</p> : objectiveSuggestionItems.map(({ event, value }) => <div className="workflow-suggestion" key={event.event_id}>
            <div className="workflow-suggestion-label"><b>Unconfirmed objective suggestion</b><span>Not confirmed</span></div>
            <p>{value}</p>
            <small>Recorded in revision {event.revision} · {event.actor} · {new Date(event.timestamp).toLocaleString()} · <code>{event.event_id}</code></small>
            <p className="muted">The backend returned the submitted suggestion and event metadata; it returned no separate explanation or generated interpretation.</p>
            <details><summary>Returned suggestion event</summary><pre className="json">{JSON.stringify({ payload: event.payload, provenance: event.provenance }, null, 2)}</pre></details>
            <button className="primary" disabled={Boolean(busy)} onClick={() => void confirmObjective({ event, value })}>{busy === 'objective-confirm' ? <><LoaderCircle size={14} className="spin"/> Confirming…</> : 'Confirm this exact objective'}</button>
          </div>)}
        </article>

        <article className="card">
          <div className="card-head"><div><span className="section-kicker">OUTCOME VARIABLE</span><h2>Record an outcome candidate</h2></div></div>
          <p className="muted">Enter a declared variable identifier. The backend checks that it exists when suggesting and checks the declared observed-outcome role when confirming.</p>
          <form className="workflow-form" onSubmit={event => { event.preventDefault(); void recordOutcomeSuggestion(); }}>
            <label>Outcome variable identifier<input value={outcomeDraft} onChange={event => setOutcomeDraft(event.target.value)} placeholder="e.g. failure"/></label>
            <button className="outline" disabled={Boolean(busy) || !outcomeDraft.trim()}>{busy === 'outcome-suggest' ? <><LoaderCircle size={14} className="spin"/> Recording suggestion…</> : 'Record outcome suggestion'}</button>
          </form>
          {investigation.confirmed_outcome_variable && <div className="workflow-confirmed"><b>Confirmed outcome</b><span>{investigation.confirmed_outcome_variable}</span></div>}
          {outcomeSuggestionItems.length === 0 ? <p className="muted">There are no unconfirmed outcome suggestions.</p> : outcomeSuggestionItems.map(({ event, value }) => <div className="workflow-suggestion" key={event.event_id}>
            <div className="workflow-suggestion-label"><b>Unconfirmed outcome suggestion</b><span>Not confirmed</span></div>
            <p><code>{value}</code></p>
            <small>Recorded in revision {event.revision} · {event.actor} · {new Date(event.timestamp).toLocaleString()} · <code>{event.event_id}</code></small>
            <p className="muted">No separate explanation is returned by this endpoint. Confirmation is still subject to the DatasetSpec outcome-role check.</p>
            <details><summary>Returned suggestion event</summary><pre className="json">{JSON.stringify({ payload: event.payload, provenance: event.provenance }, null, 2)}</pre></details>
            <button className="primary" disabled={Boolean(busy)} onClick={() => void confirmOutcome({ event, value })}>{busy === 'outcome-confirm' ? <><LoaderCircle size={14} className="spin"/> Confirming…</> : 'Confirm this exact outcome'}</button>
          </div>)}
        </article>

        <article className="card">
          <div className="card-head"><div><span className="section-kicker">DATASET VARIABLE MAPPING</span><h2>Record a mapping suggestion</h2></div></div>
          <p className="muted">Enter the exact source-column name in the registered dataset and the target variable identifier declared in its DatasetSpec. The backend validates both; this form does not rename or transform measurement data.</p>
          <form className="workflow-form" onSubmit={event => { event.preventDefault(); void recordVariableMappingSuggestion(); }}>
            <label>Source column identifier<input value={mappingSourceDraft} onChange={event => setMappingSourceDraft(event.target.value)} placeholder="CSV column name"/></label>
            <label>Target variable identifier<input value={mappingVariableDraft} onChange={event => setMappingVariableDraft(event.target.value)} placeholder="DatasetSpec variable identifier"/></label>
            <button className="outline" disabled={Boolean(busy) || !mappingSourceDraft.trim() || !mappingVariableDraft.trim()}>{busy === 'mapping-suggest' ? <><LoaderCircle size={14} className="spin"/> Recording suggestion…</> : 'Record mapping suggestion'}</button>
          </form>
          {mappingSuggestionItems.length === 0 ? <p className="muted">There are no unconfirmed mapping suggestions.</p> : mappingSuggestionItems.map(suggestion => <div className="workflow-suggestion" key={suggestion.event.event_id}>
            <div className="workflow-suggestion-label"><b>Unconfirmed variable mapping</b><span>Not confirmed</span></div>
            <p><code>{suggestion.mapping.source_column}</code><span aria-hidden="true"> → </span><code>{suggestion.mapping.variable_id}</code></p>
            <small>Recorded in revision {suggestion.event.revision} · {suggestion.event.actor} · {new Date(suggestion.event.timestamp).toLocaleString()} · <code>{suggestion.event.event_id}</code></small>
            <details><summary>Returned mapping metadata</summary><pre className="json">{JSON.stringify({ mapping: suggestion.event.payload.mapping, provenance: suggestion.event.provenance }, null, 2)}</pre></details>
            <button className="primary" disabled={Boolean(busy)} onClick={() => void confirmVariableMapping(suggestion)}>{busy === 'mapping-confirm' ? <><LoaderCircle size={14} className="spin"/> Confirming…</> : 'Confirm this exact mapping'}</button>
          </div>)}
          <div className="workflow-confirmed-mappings">
            <b>Confirmed mappings</b>
            {investigation.variable_mappings.filter(mapping => mapping.status === 'CONFIRMED').length === 0
              ? <p className="muted">No variable mappings are confirmed.</p>
              : <ul>{investigation.variable_mappings.filter(mapping => mapping.status === 'CONFIRMED').map(mapping => <li key={`${mapping.source_column}:${mapping.variable_id}`}>
                <code>{mapping.source_column}</code><span aria-hidden="true"> → </span><code>{mapping.variable_id}</code>
                <small>Confirmed by {mapping.confirmed_by} · {mapping.confirmed_at ? new Date(mapping.confirmed_at).toLocaleString() : 'timestamp unavailable'}</small>
              </li>)}</ul>}
          </div>
        </article>
      </section>

      <section className="workflow-forms workflow-graph-tools">
        <article className="card">
          <div className="card-head"><div><span className="section-kicker">OBSERVATIONAL DISCOVERY</span><h2>Attach an existing discovery graph</h2></div></div>
          <p className="muted">Enter an existing discovery report ID or graph snapshot ID. The backend resolves it and checks dataset lineage. These identifiers remain distinct and are not engineer declarations.</p>
          <form className="workflow-form" onSubmit={event => { event.preventDefault(); void attachObservationalGraph(); }}>
            <label>Observational reference type<select value={observationalKind} onChange={event => setObservationalKind(event.target.value as 'report' | 'snapshot')}>
              <option value="report">Discovery report ID</option><option value="snapshot">Persisted graph snapshot ID</option>
            </select></label>
            {observationalKind === 'report'
              ? <label>Discovery report ID<input value={discoveryReportDraft} onChange={event => setDiscoveryReportDraft(event.target.value)} placeholder="Existing discovery report ID"/></label>
              : <label>Graph snapshot ID<input value={graphSnapshotDraft} onChange={event => setGraphSnapshotDraft(event.target.value)} placeholder="Existing persisted snapshot ID"/></label>}
            <button className="outline" disabled={Boolean(busy) || (observationalKind === 'report' ? !discoveryReportDraft.trim() : !graphSnapshotDraft.trim())}>
              {busy === 'graph-attach' ? <><LoaderCircle size={14} className="spin"/> Attaching reference…</> : 'Attach observational graph reference'}
            </button>
          </form>
        </article>

        <article className="card">
          <div className="card-head"><div><span className="section-kicker">ENGINEER-DECLARED DAG</span><h2>Declare and register a directed graph</h2></div></div>
          <p className="muted">Provide a graph as an explicit engineering assumption. Compatibility checks validate the registered data and schema; they do not establish that its edges are causally true or formally identified.</p>
          <form className="workflow-form" onSubmit={event => { event.preventDefault(); void declareEngineerGraph(); }}>
            <div className="workflow-form-split">
              <label>Graph ID<input value={engineerGraphIdDraft} onChange={event => setEngineerGraphIdDraft(event.target.value)} placeholder="engineer_graph_v1"/></label>
              <label>Graph version<input value={engineerGraphVersionDraft} onChange={event => setEngineerGraphVersionDraft(event.target.value)}/></label>
            </div>
            <label>Variable identifiers (one per line)<textarea rows={3} value={engineerVariablesDraft} onChange={event => setEngineerVariablesDraft(event.target.value)} placeholder={'temperature\nvibration\nfailure'}/></label>
            <label>Directed edges (one per line: source -&gt; target)<textarea rows={3} value={engineerEdgesDraft} onChange={event => setEngineerEdgesDraft(event.target.value)} placeholder={'variable_a -> variable_b\nvariable_b -> variable_c'}/></label>
            <div className="workflow-form-split">
              <label>Author<input value={engineerAuthorDraft} onChange={event => setEngineerAuthorDraft(event.target.value)} placeholder="Engineer or team label"/></label>
              <label>Source or reference<input value={engineerSourceDraft} onChange={event => setEngineerSourceDraft(event.target.value)} placeholder="Document or engineering reference"/></label>
            </div>
            <label>Declaration time (local; submitted with UTC timezone)<input type="datetime-local" value={engineerDeclaredAtDraft} onChange={event => setEngineerDeclaredAtDraft(event.target.value)}/></label>
            <label>Explicit assumptions (one per line)<textarea rows={3} value={engineerAssumptionsDraft} onChange={event => setEngineerAssumptionsDraft(event.target.value)} placeholder={'The declared variables cover the variables relevant to this analysis.\nThe listed directions are engineering assumptions.'}/></label>
            <button className="outline" disabled={Boolean(busy) || Boolean(registeredEngineerGraph)}>
              {busy === 'graph-register' ? <><LoaderCircle size={14} className="spin"/> Registering and checking compatibility…</> : registeredEngineerGraph ? 'Graph registered; attach it below' : 'Register engineer-declared graph'}
            </button>
          </form>
          {!registeredEngineerGraph && <button className="text-button" disabled={Boolean(busy) || !engineerGraphIdDraft.trim()} onClick={() => void attachExistingEngineerGraphById()}>
            {busy === 'graph-attach' ? 'Checking and attaching stored graph…' : 'Attach an already registered graph by ID'}
          </button>}
          {registeredEngineerGraph && <div className="workflow-registered-graph" role="status">
            <b>Registered graph: <code>{registeredEngineerGraph.declaration.graph_id}</code> · v{registeredEngineerGraph.declaration.version}</b>
            <p>Origin: ENGINEER_DECLARED · fingerprint <code>{registeredEngineerGraph.graph_fingerprint}</code></p>
            <p>Compatibility: {registeredEngineerGraph.compatibility.compatible ? 'compatible with the registered dataset and declared variable metadata' : 'incompatible'}. This is not a causal-truth test.</p>
            {registeredEngineerGraph.compatibility.issues.length > 0 && <ul>{registeredEngineerGraph.compatibility.issues.map((issue, index) => <li key={`${issue.code}-${index}`}>{issue.code}: {issue.message}{issue.variable ? ` (${issue.variable})` : ''}</li>)}</ul>}
            <details><summary>Registered declaration and provenance</summary><pre className="json">{JSON.stringify({ declaration: registeredEngineerGraph.declaration, compatibility: registeredEngineerGraph.compatibility, limitations: registeredEngineerGraph.limitations }, null, 2)}</pre></details>
            <button className="primary" disabled={Boolean(busy) || (investigation.selected_graph?.kind === 'ENGINEER_DECLARED' && investigation.selected_graph.graph_id === registeredEngineerGraph.declaration.graph_id)} onClick={() => void attachRegisteredEngineerGraph()}>
              {busy === 'graph-attach' ? <><LoaderCircle size={14} className="spin"/> Attaching registered graph…</> : investigation.selected_graph?.kind === 'ENGINEER_DECLARED' && investigation.selected_graph.graph_id === registeredEngineerGraph.declaration.graph_id ? 'This graph is attached' : engineerAttachNeedsRetry ? 'Retry attachment only' : 'Attach this registered graph'}
            </button>
            <button className="text-button" disabled={Boolean(busy)} onClick={() => setRegisteredEngineerGraph(null)}>Dismiss registration result (graph remains registered)</button>
          </div>}
        </article>
      </section>

      {investigation.selected_graph && <section className="card workflow-attached-graph">
        <div className="card-head"><div><span className="section-kicker">CURRENT GRAPH REFERENCE</span><h2>{investigation.selected_graph.kind === 'ENGINEER_DECLARED' ? 'Engineer-declared graph' : 'Observational discovery graph'}</h2></div><span className="badge neutral">{investigation.selected_graph.kind}</span></div>
        {investigation.selected_graph.kind === 'ENGINEER_DECLARED' ? <dl>
          <dt>Engineer graph ID / version</dt><dd><code>{investigation.selected_graph.graph_id}</code> · {investigation.selected_graph.graph_version}</dd>
          <dt>Graph fingerprint</dt><dd><code>{investigation.selected_graph.graph_fingerprint}</code></dd>
          <dt>Dataset lineage</dt><dd><code>{investigation.selected_graph.dataset_id}</code> · {investigation.selected_graph.dataset_fingerprint}</dd>
          <dt>Specification</dt><dd><code>{investigation.selected_graph.specification_id}</code> · v{investigation.selected_graph.specification_version}</dd>
        </dl> : <dl>
          <dt>Discovery report ID</dt><dd><code>{investigation.selected_graph.report_id}</code></dd>
          <dt>Graph snapshot ID</dt><dd><code>{investigation.selected_graph.snapshot_id ?? 'No snapshot reference'}</code></dd>
          <dt>Dataset lineage</dt><dd><code>{investigation.selected_graph.dataset_id}</code> · {investigation.selected_graph.dataset_fingerprint}</dd>
          <dt>Specification</dt><dd><code>{investigation.selected_graph.specification_id}</code> · v{investigation.selected_graph.specification_version}</dd>
        </dl>}
        <p className="workflow-unverified">The backend validated reference ownership and lineage during attachment. This does not establish causal identification, validate engineer-declared edges as true, or merge observational and engineer-declared evidence.</p>
      </section>}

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

