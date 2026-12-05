import { useRef, useState } from 'react';
import { AlertTriangle, GitBranch, Link2, LoaderCircle } from 'lucide-react';
import {
  attachWorkflowGraph,
  persistedInvestigationId,
  registerWorkflowEngineerGraph,
  WorkflowApiError,
  type EngineerGraphRegistrationResponse,
  type InvestigationSnapshot,
} from './api/workflow';
import {
  buildEngineerGraphRegistration,
  engineerGraphAttachment,
  observationalGraphAttachment,
  registerEngineerGraphThenAttach,
  retryRegisteredEngineerGraphAttachment,
} from './workflowGraphAttachment';
import { createWorkflowSubmissionGate } from './workflowSuggestions';

interface Props {
  investigation: InvestigationSnapshot;
  disabled?: boolean;
  refreshInvestigationHistory: () => Promise<void>;
}

type AttachmentAction = 'observational' | 'register' | 'attach' | '';

function describeError(error: unknown): string {
  if (error instanceof WorkflowApiError) return `HTTP ${error.status}: ${error.message}`;
  if (error instanceof TypeError) return 'The API could not be reached. Check the connection and retry.';
  return error instanceof Error ? error.message : String(error);
}

function localDateTimeNow(): string {
  const date = new Date();
  date.setMinutes(date.getMinutes() - date.getTimezoneOffset());
  return date.toISOString().slice(0, 16);
}

export default function WorkflowGraphAttachmentPanel({ investigation, disabled = false, refreshInvestigationHistory }: Props) {
  const [reportId, setReportId] = useState('');
  const [snapshotId, setSnapshotId] = useState('');
  const [graphId, setGraphId] = useState('');
  const [version, setVersion] = useState('1');
  const [variables, setVariables] = useState('');
  const [edges, setEdges] = useState('');
  const [author, setAuthor] = useState('');
  const [source, setSource] = useState('');
  const [declaredAt, setDeclaredAt] = useState(localDateTimeNow);
  const [assumptions, setAssumptions] = useState('');
  const [registered, setRegistered] = useState<EngineerGraphRegistrationResponse | null>(null);
  const [busy, setBusy] = useState<AttachmentAction>('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const actionGate = useRef<ReturnType<typeof createWorkflowSubmissionGate> | null>(null);
  if (!actionGate.current) actionGate.current = createWorkflowSubmissionGate();
  const locked = disabled || busy !== '';
  const investigationId = persistedInvestigationId(investigation.investigation_id);

  const finishAttachment = async (origin: string) => {
    setNotice(`${origin} graph attached. Refreshing the persisted investigation and event history.`);
    try {
      await refreshInvestigationHistory();
      setNotice(`${origin} graph attached. Investigation revision and event history are current.`);
    } catch (refreshError) {
      setNotice(`${origin} graph attachment succeeded, but the investigation refresh failed: ${describeError(refreshError)}. Use “Reload record and history” before continuing.`);
    }
  };

  const runExclusive = (action: Exclude<AttachmentAction, ''>, operation: () => Promise<void>) =>
    actionGate.current!(async () => {
      setBusy(action); setError(''); setNotice('');
      try { await operation(); }
      catch (reason) { setError(describeError(reason)); }
      finally { setBusy(''); }
    });

  const attachObservational = async (event: React.FormEvent) => {
    event.preventDefault();
    if (locked) return;
    await runExclusive('observational', async () => {
      const request = observationalGraphAttachment(reportId, snapshotId);
      await attachWorkflowGraph(investigationId, request);
      await finishAttachment('Observational');
    });
  };

  const attachRegisteredGraphId = async (registeredGraphId: string) => {
    await attachWorkflowGraph(investigationId, engineerGraphAttachment(registeredGraphId));
  };

  const registerAndAttach = async (event: React.FormEvent) => {
    event.preventDefault();
    if (locked) return;
    await runExclusive('register', async () => {
      setRegistered(null);
      const request = buildEngineerGraphRegistration({
        graphId, version, variableLines: variables, edgeLines: edges, author, source,
        declaredAtLocal: declaredAt, assumptionLines: assumptions,
      });
      const result = await registerEngineerGraphThenAttach(
        () => registerWorkflowEngineerGraph(investigation.dataset_id, request),
        attachRegisteredGraphId,
      );
      setRegistered(result.registration);
      if (!result.attached) {
        setError(`Graph ${result.registration.declaration.graph_id} was registered successfully, but attachment failed: ${describeError(result.error)}. The graph is saved; use the attachment-only retry below. Do not submit registration again with this graph ID.`);
        return;
      }
      await finishAttachment('Engineer-declared');
    });
  };

  const retryAttachment = async () => {
    if (!registered || locked) return;
    await runExclusive('attach', async () => {
      try {
      await retryRegisteredEngineerGraphAttachment(registered, attachRegisteredGraphId);
      await finishAttachment('Engineer-declared');
      } catch (reason) {
        throw new Error(`Attachment-only retry failed: ${describeError(reason)}. The registered graph remains available as ${registered.declaration.graph_id}; no new graph was registered.`);
      }
    });
  };

  const current = investigation.selected_graph;

  return <section className="card workflow-graph-attachment">
    <div className="card-head"><div><span className="section-kicker">GRAPH ATTACHMENT</span><h2>Choose the graph for this investigation</h2></div><GitBranch size={16}/></div>
    <p className="muted">Observational discovery references and engineer-declared graphs are separate evidence sources. Attach only a graph you have reviewed.</p>
    {error && <div className="workflow-error" role="alert"><AlertTriangle size={15}/><span>{error}</span></div>}
    {notice && <div className="workflow-notice" role="status">{notice}</div>}

    {current ? <div className="workflow-attached-graph">
      <div className="workflow-attached-heading"><b>Currently attached graph</b><span className="badge neutral">{current.kind}</span></div>
      {current.kind === 'OBSERVATIONAL_DISCOVERY' ? <div className="workflow-graph-provenance">
        <span>Discovery report ID<code>{current.report_id}</code></span>
        <span>Graph snapshot ID<code>{current.snapshot_id ?? 'Not attached'}</code></span>
        <span>Dataset lineage<code>{current.dataset_id} · {current.dataset_fingerprint}</code></span>
        <span>Specification<code>{current.specification_id} · v{current.specification_version}</code></span>
      </div> : <div className="workflow-graph-provenance">
        <span>Engineer graph ID<code>{current.graph_id}</code></span>
        <span>Graph version<code>{current.graph_version}</code></span>
        <span>Graph fingerprint<code>{current.graph_fingerprint}</code></span>
        <span>Dataset lineage<code>{current.dataset_id} · {current.dataset_fingerprint}</code></span>
        <span>Specification<code>{current.specification_id} · v{current.specification_version}</code></span>
      </div>}
    </div> : <p className="workflow-empty"><Link2 size={15}/> No graph is attached to this investigation.</p>}
    <div className="workflow-unverified"><b>Compatibility is not causal validation.</b> Backend compatibility checks confirm that the declaration matches registered dataset/specification constraints. They do not establish that declared edges are causally true or that an effect is formally identified.</div>

    <div className="workflow-graph-paths">
      <article className="workflow-graph-path">
        <div><span className="section-kicker">OBSERVATIONAL DISCOVERY</span><h3>Attach an existing report</h3></div>
        <p className="muted">Enter a discovery report ID, an optional graph snapshot ID, or both. These are different identifiers; a snapshot does not replace its report ID.</p>
        <form className="workflow-form" onSubmit={event => void attachObservational(event)}>
          <label>Discovery report ID<input value={reportId} onChange={event => setReportId(event.target.value)} placeholder="Discovery report identifier"/></label>
          <label>Graph snapshot ID (optional)<input value={snapshotId} onChange={event => setSnapshotId(event.target.value)} placeholder="Persisted snapshot identifier"/></label>
          <button className="outline" disabled={locked || (!reportId.trim() && !snapshotId.trim())}>{busy === 'observational' ? <><LoaderCircle size={14} className="spin"/> Attaching…</> : 'Attach observational reference'}</button>
        </form>
      </article>

      <article className="workflow-graph-path">
        <div><span className="section-kicker">ENGINEER-DECLARED</span><h3>Declare and register a directed graph</h3></div>
        <p className="muted">Provide the engineering assumption explicitly. Variables are one ID per line; edges use <code>source -&gt; target</code>. No edges are inferred by this form.</p>
        <form className="workflow-form" onSubmit={event => void registerAndAttach(event)}>
          <div className="workflow-graph-fields">
            <label>Graph ID<input required value={graphId} onChange={event => setGraphId(event.target.value)} placeholder="Stable graph ID"/></label>
            <label>Graph version<input required value={version} onChange={event => setVersion(event.target.value)} placeholder="1"/></label>
            <label>Author / engineering owner<input required value={author} onChange={event => setAuthor(event.target.value)} placeholder="Name or team"/></label>
            <label>Source / reference<input required value={source} onChange={event => setSource(event.target.value)} placeholder="Document, review, or source"/></label>
            <label>Declaration date and time<input required type="datetime-local" value={declaredAt} onChange={event => setDeclaredAt(event.target.value)}/></label>
          </div>
          <label>Declared variable IDs<textarea required rows={4} value={variables} onChange={event => setVariables(event.target.value)} placeholder="One declared variable ID per line"/></label>
          <label>Directed edges (one per line)<textarea rows={4} value={edges} onChange={event => setEdges(event.target.value)} placeholder="Use source -> target for each declared edge"/></label>
          <label>Explicit assumptions (one per line)<textarea required rows={3} value={assumptions} onChange={event => setAssumptions(event.target.value)} placeholder="State the assumptions behind this declared graph."/></label>
          <button className="outline" disabled={locked}>{busy === 'register' ? <><LoaderCircle size={14} className="spin"/> Registering and attaching…</> : 'Register graph and attach'}</button>
        </form>
        {registered && <div className="workflow-registration-result" role="status">
          <b>Registered engineer graph</b>
          <span>Graph ID <code>{registered.declaration.graph_id}</code> · version {registered.declaration.version}</span>
          <span>Fingerprint <code>{registered.graph_fingerprint}</code></span>
          <span>Compatibility: {registered.compatibility.compatible ? 'compatible with the registered dataset and specification' : 'not compatible'}</span>
          {registered.compatibility.issues.length > 0 && <ul>{registered.compatibility.issues.map((issue, index) => <li key={`${issue.code}-${index}`}>{issue.code}: {issue.message}</li>)}</ul>}
          {!current || current.kind !== 'ENGINEER_DECLARED' || current.graph_id !== registered.declaration.graph_id
            ? <button className="primary" disabled={locked} onClick={() => void retryAttachment()}>{busy === 'attach' ? <><LoaderCircle size={14} className="spin"/> Attaching…</> : 'Retry attachment only'}</button>
            : <p className="muted">This registered graph is attached. It is immutable; create a new graph ID for a changed declaration.</p>}
        </div>}
      </article>
    </div>
  </section>;
}
