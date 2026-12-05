import { useEffect, useMemo, useRef, useState } from 'react';
import { AlertTriangle, LoaderCircle, Play, RefreshCw, RotateCcw } from 'lucide-react';
import {
  createWorkflowPredictionRun,
  getWorkflowPredictionRun,
  listWorkflowPredictionRuns,
  reconcileWorkflowPredictionRun,
  persistedInvestigationId,
  WorkflowPartialFailureError,
  type InvestigationEvent,
  type InvestigationSnapshot,
  type PartialReconciliationResponse,
  type WorkflowPredictionRun,
} from './api/workflow';
import { createPredictionSubmissionGate, isNativeRunEnvelope, predictionErrorText, predictionHistoryState, predictionReadiness, runHasHistoryEvent, runKindLabel, runNativeStatus, runOutcomeSummary } from './workflowPrediction';
import { WorkflowPredictionReport } from './WorkflowPredictionReport';

type Props = {
  investigation: InvestigationSnapshot;
  events: InvestigationEvent[];
  disabled?: boolean;
  refreshInvestigationHistory: () => Promise<void>;
};

type Action = '' | 'running' | 'reconciling' | 'refreshing';

function graphReference(reference: InvestigationSnapshot['selected_graph']): string {
  if (!reference) return 'No graph attached';
  return reference.kind === 'OBSERVATIONAL_DISCOVERY'
    ? `Observational discovery · report ${reference.report_id}${reference.snapshot_id ? ` · snapshot ${reference.snapshot_id}` : ''}`
    : `Engineer-declared · graph ${reference.graph_id} · version ${reference.graph_version}`;
}

function runTreatment(item: WorkflowPredictionRun): string | null {
  return item.kind === 'OBSERVATIONAL_SIMULATION' ? item.run.report.treatment : item.run.treatment ?? item.run.report.treatment;
}

function runOutcome(item: WorkflowPredictionRun): string | null {
  return item.kind === 'OBSERVATIONAL_SIMULATION' ? item.run.report.outcome : item.run.outcome ?? item.run.report.outcome;
}

export default function WorkflowPredictionPanel({ investigation, events, disabled = false, refreshInvestigationHistory }: Props) {
  const id = investigation.investigation_id;
  const readiness = useMemo(() => predictionReadiness(investigation), [investigation]);
  const [treatment, setTreatment] = useState('');
  const [baseline, setBaseline] = useState('');
  const [target, setTarget] = useState('');
  const [singleRegimeConfirmed, setSingleRegimeConfirmed] = useState(false);
  const [temporalContinuityConfirmed, setTemporalContinuityConfirmed] = useState(false);
  const [runs, setRuns] = useState<WorkflowPredictionRun[]>([]);
  const [runsLoading, setRunsLoading] = useState(true);
  const [runsError, setRunsError] = useState('');
  const [selectedRun, setSelectedRun] = useState<WorkflowPredictionRun | null>(null);
  const [selectedRunId, setSelectedRunId] = useState('');
  const [detailLoading, setDetailLoading] = useState(false);
  const [detailError, setDetailError] = useState('');
  const [action, setAction] = useState<Action>('');
  const [error, setError] = useState('');
  const [notice, setNotice] = useState('');
  const [partial, setPartial] = useState<PartialReconciliationResponse | null>(null);
  const gate = useRef<ReturnType<typeof createPredictionSubmissionGate> | null>(null);
  if (!gate.current) gate.current = createPredictionSubmissionGate();

  const reloadRuns = async () => {
    const response = await listWorkflowPredictionRuns(id);
    if (response.investigation_id !== id || !Array.isArray(response.runs)
      || response.runs.some(item => !isNativeRunEnvelope(item, id))) {
      throw new Error('The prediction-run list returned malformed data or a run from another investigation.');
    }
    setRuns(response.runs);
    setRunsError('');
  };

  useEffect(() => {
    let active = true;
    setRuns([]); setSelectedRun(null); setSelectedRunId(''); setPartial(null);
    setTreatment(''); setBaseline(''); setTarget(''); setSingleRegimeConfirmed(false); setTemporalContinuityConfirmed(false);
    setRunsLoading(true); setRunsError(''); setDetailError('');
    void listWorkflowPredictionRuns(id).then(response => {
      if (!active) return;
      if (response.investigation_id !== id || !Array.isArray(response.runs)
        || response.runs.some(item => !isNativeRunEnvelope(item, id))) {
        throw new Error('The prediction-run list returned malformed data or a run from another investigation.');
      }
      setRuns(response.runs);
    }).catch(reason => {
      if (active) setRunsError(predictionErrorText(reason));
    }).finally(() => { if (active) setRunsLoading(false); });
    return () => { active = false; };
  }, [id]);

  useEffect(() => {
    if (!readiness.treatmentOptions.includes(treatment)) setTreatment(readiness.treatmentOptions[0] ?? '');
  }, [readiness.treatmentOptions.join('\u0000'), treatment]);

  const openRun = async (runId: string) => {
    setSelectedRunId(runId); setSelectedRun(null); setDetailError(''); setDetailLoading(true);
    try {
      const response = await getWorkflowPredictionRun(id, runId);
      if (!isNativeRunEnvelope(response, id) || response.run.run_id !== runId) {
        throw new Error('The run detail did not match this investigation and requested run ID.');
      }
      setSelectedRun(response);
    } catch (reason) {
      setDetailError(predictionErrorText(reason));
    } finally { setDetailLoading(false); }
  };

  const refreshHistory = async () => {
    setAction('refreshing'); setRunsError(''); setError('');
    try {
      await reloadRuns();
      await refreshInvestigationHistory();
      setNotice('Persisted run list and investigation event history were refreshed.');
    } catch (reason) { setRunsError(predictionErrorText(reason)); }
    finally { setAction(''); }
  };

  const runPrediction = async (event: React.FormEvent) => {
    event.preventDefault();
    if (!readiness.ready || !investigation.selected_graph) return;
    const baselineValue = Number(baseline);
    const targetValue = Number(target);
    if (!baseline.trim() || !target.trim() || !Number.isFinite(baselineValue) || !Number.isFinite(targetValue)) {
      setError('Enter finite numeric baseline and target values. The backend will validate declared bounds and support.');
      return;
    }
    await gate.current!(async () => {
      setAction('running'); setError(''); setNotice(''); setPartial(null);
      try {
        const response = await createWorkflowPredictionRun(persistedInvestigationId(id), {
          treatment,
          outcome: investigation.confirmed_outcome_variable!,
          baseline_value: baselineValue,
          target_value: targetValue,
          single_regime_confirmed: singleRegimeConfirmed,
          temporal_continuity_confirmed: temporalContinuityConfirmed,
        });
        const envelope: WorkflowPredictionRun = response.kind === 'OBSERVATIONAL_SIMULATION'
          ? { kind: response.kind, run: response.run }
          : { kind: response.kind, run: response.run };
        if (!isNativeRunEnvelope(envelope, id) || envelope.run.run_id !== response.run_id) {
          throw new Error('The prediction endpoint returned a malformed report or mismatched run identity.');
        }
        setSelectedRun(envelope); setSelectedRunId(response.run_id);
        try { await reloadRuns(); } catch (reason) { setRunsError(predictionErrorText(reason)); }
        try { await refreshInvestigationHistory(); } catch (reason) { setDetailError(`Run is persisted. Investigation history could not be refreshed: ${predictionErrorText(reason)}`); }
        setNotice(`Run ${response.run_id} was persisted. Its native status is ${response.report_status}; this is model output, not a measured outcome.`);
      } catch (reason) {
        if (reason instanceof WorkflowPartialFailureError) {
          if (reason.payload.investigation_id !== id) {
            setError('The partial-failure response named a different investigation. No run was displayed as belonging to this record.');
          } else {
            setPartial(reason.payload);
            setNotice(`Run ${reason.payload.run_id} was persisted, but its investigation event link is unresolved. Reconcile the existing run; do not rerun prediction.`);
            try { await reloadRuns(); } catch (listError) { setRunsError(predictionErrorText(listError)); }
            await openRun(reason.payload.run_id);
            try { await refreshInvestigationHistory(); } catch (historyError) { setDetailError(`Run is persisted. Event history could not be refreshed: ${predictionErrorText(historyError)}`); }
          }
        } else setError(predictionErrorText(reason));
      } finally { setAction(''); }
    });
  };

  const reconcile = async (runId: string) => {
    await gate.current!(async () => {
      setAction('reconciling'); setError(''); setNotice('');
      try {
        const response = await reconcileWorkflowPredictionRun(persistedInvestigationId(id), runId, { actor: 'user' });
        if (response.investigation_id !== id || response.run_id !== runId) {
          throw new Error('The reconciliation response did not match this investigation and run.');
        }
        setPartial(null);
        try { await reloadRuns(); } catch (refreshError) { setRunsError(predictionErrorText(refreshError)); }
        await openRun(runId);
        try { await refreshInvestigationHistory(); } catch (historyError) { setDetailError(`Run link was confirmed. Event history could not be refreshed: ${predictionErrorText(historyError)}`); }
        setNotice(`Run ${runId} is linked to the investigation history. No prediction was rerun. Native status: ${response.report_status}.`);
      } catch (reason) {
        if (reason instanceof WorkflowPartialFailureError) {
          if (reason.payload.investigation_id !== id) {
            setError('The reconciliation response named a different investigation. No run was marked as reconciled.');
          } else {
            setPartial(reason.payload);
            setNotice(`Run ${runId} remains persisted but not fully linked. Retry reconciliation when the event store is available.`);
          }
        } else setError(predictionErrorText(reason));
      } finally { setAction(''); }
    });
  };

  const visiblePartial = partial?.investigation_id === id ? partial : null;
  const historyState = predictionHistoryState(runsLoading, runsError, runs);

  return <section className="card workflow-predictions" aria-labelledby="workflow-predictions-title">
    <div className="card-head"><div><span className="section-kicker">MODEL-BASED ANALYSIS</span><h2 id="workflow-predictions-title">Conditional prediction</h2></div>
      <button className="outline" type="button" disabled={Boolean(action) || disabled} onClick={() => void refreshHistory()}><RefreshCw size={14}/>{action === 'refreshing' ? 'Refreshing…' : 'Refresh run history'}</button>
    </div>
    <p className="muted">Predictions use the graph already attached to this investigation. The client does not choose a provider. These results are not measurements, executed interventions, or guaranteed real-world effects.</p>
    <div className="workflow-current-graph"><small>Attached graph controls provider selection</small><b>{graphReference(investigation.selected_graph)}</b></div>
    {readiness.reasons.length > 0 && <div className="workflow-unverified"><b>Prediction unavailable until prerequisites are met</b><ul>{readiness.reasons.map(reason => <li key={reason}>{reason}</li>)}</ul></div>}
    {error && <div className="workflow-error" role="alert"><AlertTriangle size={15}/><span>{error}</span><button className="text-button" onClick={() => setError('')}>Dismiss</button></div>}
    {notice && <div className="workflow-notice" role="status">{notice}</div>}
    {visiblePartial && <div className="workflow-partial" role="alert">
      <b>Run persisted; investigation event link is unresolved</b>
      <span>Run ID <code>{visiblePartial.run_id}</code> · {visiblePartial.message ?? 'Retry event reconciliation.'}</span>
      <button className="outline" type="button" disabled={Boolean(action) || disabled} onClick={() => void reconcile(visiblePartial.run_id)}><RotateCcw size={14}/>{action === 'reconciling' ? 'Reconciling…' : 'Retry reconciliation only'}</button>
    </div>}

    <form className="workflow-form prediction-form" onSubmit={event => void runPrediction(event)}>
      <label>Treatment variable<select value={treatment} onChange={event => setTreatment(event.target.value)} disabled={!readiness.treatmentOptions.length || Boolean(action) || disabled}>
        {readiness.treatmentOptions.length === 0 ? <option value="">No confirmed treatment mapping</option> : readiness.treatmentOptions.map(variable => <option value={variable} key={variable}>{variable}</option>)}
      </select></label>
      <label>Confirmed outcome variable<input readOnly value={investigation.confirmed_outcome_variable ?? ''} placeholder="Confirm an outcome first"/></label>
      <label>Baseline value<input type="number" step="any" value={baseline} onChange={event => setBaseline(event.target.value)} disabled={Boolean(action) || disabled}/></label>
      <label>Target value<input type="number" step="any" value={target} onChange={event => setTarget(event.target.value)} disabled={Boolean(action) || disabled}/></label>
      <label className="workflow-checkbox"><input type="checkbox" checked={singleRegimeConfirmed} onChange={event => setSingleRegimeConfirmed(event.target.checked)} disabled={Boolean(action) || disabled}/> I confirm a single operating regime for this analysis</label>
      <label className="workflow-checkbox"><input type="checkbox" checked={temporalContinuityConfirmed} onChange={event => setTemporalContinuityConfirmed(event.target.checked)} disabled={Boolean(action) || disabled}/> I confirm temporal continuity where relevant</label>
      <button className="primary" type="submit" disabled={!readiness.ready || !treatment || !baseline.trim() || !target.trim() || Boolean(action) || disabled}>
        {action === 'running' ? <><LoaderCircle size={14} className="spin"/> Running prediction…</> : <><Play size={14}/> Run prediction</>}
      </button>
    </form>

    <div className="workflow-prediction-history">
      <div className="card-head"><div><span className="section-kicker">PERSISTED RUNS</span><h3>Prediction history</h3></div><span className="badge neutral">{runs.length}</span></div>
      {historyState === 'LOADING' && <p className="workflow-loading" role="status"><LoaderCircle size={15} className="spin"/> Loading persisted prediction runs…</p>}
      {historyState === 'ERROR' && <div className="workflow-error" role="alert">Run history could not be loaded: {runsError}<button className="outline" type="button" disabled={Boolean(action)} onClick={() => void refreshHistory()}>Retry</button></div>}
      {historyState === 'EMPTY' && <p className="muted">No persisted prediction runs are available for this investigation.</p>}
      {runs.length > 0 && <ol className="workflow-run-list">{runs.map(item => {
        const linked = runHasHistoryEvent(item, events);
        const isPending = visiblePartial?.run_id === item.run.run_id || !linked;
        const observational = item.kind === 'OBSERVATIONAL_SIMULATION';
        return <li key={item.run.run_id} className={isPending ? 'workflow-run-pending' : ''}>
          <div><b>{runNativeStatus(item)}</b><span>{runKindLabel(item)}</span><small>{new Date(item.run.created_at).toLocaleString()}</small></div>
          <div><code>{runTreatment(item) ?? 'Not returned'}</code><span aria-hidden="true"> → </span><code>{runOutcome(item) ?? 'Not returned'}</code></div>
          <small>Run <code>{item.run.run_id}</code> · Graph {observational ? item.run.discovery_report_id : item.run.graph_id}</small>
          <small>{runOutcomeSummary(item)}</small>
          {isPending && <span className="badge warn">History link not confirmed</span>}
          <div className="workflow-run-actions">
            <button className="text-button" type="button" disabled={Boolean(action) || disabled} onClick={() => void openRun(item.run.run_id)}>{detailLoading && selectedRunId === item.run.run_id ? 'Loading report…' : 'Open complete report'}</button>
            {isPending && <button className="text-button" type="button" disabled={Boolean(action) || disabled} onClick={() => void reconcile(item.run.run_id)}>{action === 'reconciling' && selectedRunId === item.run.run_id ? 'Reconciling…' : 'Reconcile event link'}</button>}
          </div>
        </li>;
      })}</ol>}
      {detailError && <div className="workflow-error" role="alert">Run detail: {detailError}</div>}
      {detailLoading && <p className="workflow-loading" role="status"><LoaderCircle size={15} className="spin"/> Loading complete report…</p>}
      {selectedRun && !detailLoading && <WorkflowPredictionReport item={selectedRun}/>}
    </div>
  </section>;
}

