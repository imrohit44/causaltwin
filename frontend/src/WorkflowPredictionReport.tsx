import type { WorkflowPredictionRun } from './api/workflow';
import { predictionReportView } from './workflowPrediction';

function JsonField({ label, value }: { label: string; value: unknown }) {
  return <div className="prediction-report-field">
    <b>{label}</b>
    {value === null || value === undefined
      ? <span className="muted">Unavailable; no value was returned.</span>
      : <pre className="json">{typeof value === 'string' ? value : JSON.stringify(value, null, 2)}</pre>}
  </div>;
}

function Lines({ label, values }: { label: string; values: string[] | undefined }) {
  return <div className="prediction-report-field"><b>{label}</b>
    {!values?.length ? <span className="muted">None returned.</span> : <ul>{values.map((value, index) => <li key={`${index}:${value}`}>{value}</li>)}</ul>}
  </div>;
}

export function WorkflowPredictionReport({ item }: { item: WorkflowPredictionRun }) {
  const run = item.run;
  const report = run.report;
  const observational = item.kind === 'OBSERVATIONAL_SIMULATION';
  const view = predictionReportView(item);
  const status = view.status;

  return <section className="workflow-prediction-detail" aria-label="Prediction run report">
    <div className="prediction-report-heading">
      <div><span className="section-kicker">{view.kindLabel}</span><h3>{status}</h3></div>
      <span className={`badge ${status === 'SIMULATED' || status === 'CONDITIONALLY_PREDICTED' ? 'neutral' : 'warn'}`}>{status}</span>
    </div>
    <p className="workflow-unverified">Model output based on the stored graph and observationally fitted mechanisms where applicable. This is not a measured outcome or an executed real-world intervention.</p>

    <div className="workflow-context-grid prediction-lineage">
      <span>Investigation <code>{run.investigation_id}</code></span>
      <span>Dataset <code>{run.dataset_id}</code><code>{run.dataset_fingerprint}</code></span>
      <span>Specification <code>{run.specification_id} · v{run.specification_version}</code></span>
      <span>Graph origin <code>{view.graphOrigin}</code></span>
      <span>Graph reference <code>{view.graphReference}</code></span>
      {observational && view.graphSnapshotId && <span>Snapshot ID <code>{view.graphSnapshotId}</code></span>}
      <span>Graph fingerprint <code>{view.graphFingerprintStatus === 'UNAVAILABLE_LEGACY' ? 'Unavailable for this legacy run' : view.graphFingerprint ?? 'Not returned'}</code></span>
      <span>Run ID <code>{run.run_id}</code></span>
      <span>Created <code>{new Date(run.created_at).toLocaleString()}</code></span>
    </div>

    <div className="workflow-record-grid prediction-outcomes">
      <div><small>Treatment</small><b>{view.treatment ?? 'Not returned'}</b></div>
      <div><small>Outcome</small><b>{view.outcome ?? 'Not returned'}</b></div>
      <div><small>Baseline model summary</small><b>{view.baseline === null ? 'Unavailable' : JSON.stringify(view.baseline)}</b></div>
      <div><small>Target model summary</small><b>{view.target === null ? 'Unavailable' : JSON.stringify(view.target)}</b></div>
      <div><small>Reported difference</small><b>{view.difference === null ? 'Unavailable' : view.difference}</b></div>
    </div>

    <div className="prediction-report-grid">
      <Lines label="Reasons" values={view.reasons}/>
      {view.diagnostics.map(field => <JsonField key={field.label} label={field.label} value={field.value}/>) }
      {view.assumptions.map(group => <Lines key={group.label} label={group.label} values={group.values}/>) }
      <Lines label="Limitations" values={view.limitations}/>
    </div>

    <details><summary>Complete native report payload</summary><pre className="json">{JSON.stringify(report, null, 2)}</pre></details>
  </section>;
}
