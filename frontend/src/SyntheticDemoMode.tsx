import { useMemo } from 'react';
import { ArrowRight, Info, ShieldCheck } from 'lucide-react';
import { CartesianGrid, Line, LineChart, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts';
import { DemoEdge, SYNTHETIC_DEMO_FIXTURE as demo } from './syntheticDemoFixture';

const number = (value: number, digits = 2) => value.toFixed(digits);
const percent = (value: number) => `${number(value * 100, 2)}%`;
const labels = Object.fromEntries(demo.dataset.variables.map(variable => [variable.id, variable.label]));
const layout: Record<string, { x: number; y: number }> = {
  machine_load_setpoint: { x: 105, y: 95 }, coolant_setpoint: { x: 105, y: 235 },
  machine_load: { x: 310, y: 95 }, coolant_flow: { x: 310, y: 235 },
  temperature: { x: 525, y: 70 }, vibration: { x: 525, y: 175 }, pressure: { x: 525, y: 280 },
  internal_stress: { x: 735, y: 190 }, failure: { x: 735, y: 325 },
};

function EvidenceLabel() { return <span className="synthetic-demo-evidence">{demo.evidenceLabel}</span>; }
function Section({ id, title, children }: { id: string; title: string; children: React.ReactNode }) {
  return <section className="card synthetic-demo-section" id={id}>
    <div className="card-head"><div><span className="section-kicker">SYNTHETIC FACTORY INVESTIGATION</span><h2>{title}</h2></div><EvidenceLabel/></div>
    {children}
  </section>;
}
function Stat({ label, value, detail }: { label: string; value: React.ReactNode; detail?: string }) {
  return <div className="synthetic-demo-stat"><span>{label}</span><b>{value}</b>{detail && <small>{detail}</small>}</div>;
}
function DemoGraph() {
  const edges = demo.graph.edges as readonly DemoEdge[];
  return <div className="synthetic-demo-graph-wrap">
    <div className="synthetic-demo-graph-scroll"><svg viewBox="0 0 850 390" role="img" aria-label="Predefined directed synthetic demonstration graph with observed and hidden variables">
      <defs><marker id="synthetic-demo-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto"><path d="M0 0L10 5L0 10z" fill="#668477"/></marker></defs>
      {edges.map((edge, index) => {
        const from = layout[edge.source], to = layout[edge.target];
        return <line key={`${edge.source}-${edge.target}-${index}`} x1={from.x + 60} y1={from.y} x2={to.x - 60} y2={to.y} markerEnd="url(#synthetic-demo-arrow)" className="synthetic-demo-edge"/>;
      })}
      {demo.dataset.variables.map(variable => {
        const point = layout[variable.id];
        const hidden = variable.visibility === 'Hidden in telemetry';
        return <g key={variable.id} transform={`translate(${point.x} ${point.y})`}>
          <rect x="-61" y="-24" width="122" height="48" rx="6" className={hidden ? 'synthetic-demo-node hidden' : 'synthetic-demo-node'}/>
          <text textAnchor="middle" y="-2" className="synthetic-demo-node-label">{variable.label}</text>
          <text textAnchor="middle" y="13" className="synthetic-demo-node-meta">{hidden ? 'HIDDEN' : variable.unit}</text>
        </g>;
      })}
    </svg></div>
    <div className="synthetic-demo-legend"><span><i className="observed"/> Observed in simulator telemetry</span><span><i className="hidden"/> Hidden simulator state</span><span><b>→</b> Predefined directed relationship</span></div>
    <ul className="synthetic-demo-edge-list">{edges.map((edge, index) => <li key={`${edge.source}-${edge.target}-${index}`}><code>{labels[edge.source]}</code><ArrowRight size={13}/><code>{labels[edge.target]}</code><span>{edge.relation}</span></li>)}</ul>
  </div>;
}

export default function SyntheticDemoMode() {
  const loadRuns = demo.interventions.filter(run => run.control === 'machine_load_setpoint');
  const coolantRuns = demo.interventions.filter(run => run.control === 'coolant_setpoint');
  const recommendation = useMemo(() => loadRuns.filter(run => run.interventionFailureRate <= demo.recommendation.maximumFailureRate)
    .sort((a, b) => Math.abs(a.value - runBaseline()) - Math.abs(b.value - runBaseline()))[0], [loadRuns]);
  function runBaseline() { return demo.dataset.baseline.machineLoadSetpoint; }

  return <div className="synthetic-demo-page">
    <div className="synthetic-demo-isolation"><ShieldCheck size={18}/><div><b>Isolated presentation mode</b><span>This page uses only the version {demo.version} fixture. It does not use your active uploaded dataset or claim that the causal engine generated these results.</span></div><EvidenceLabel/></div>
    <nav className="synthetic-demo-toc" aria-label="Synthetic demo sections">{[
      ['demo-dataset', 'Dataset'], ['demo-graph', 'Causal graph'], ['demo-investigation', 'Failure investigation'], ['demo-evidence', 'Correlation & intervention'], ['demo-what-if', 'What-if simulator'], ['demo-recommendation', 'Candidate selection'], ['demo-limitations', 'Limitations'], ['demo-regimes', 'Regime change'],
    ].map(([id, label]) => <a key={id} href={`#${id}`}>{label}</a>)}</nav>

    <Section id="demo-dataset" title="Demo dataset">
      <p className="synthetic-demo-lead">A fixed 10,000-step synthetic factory run. All values below come from the same seed-42 demo fixture.</p>
      <div className="synthetic-demo-stats">
        <Stat label="DATASET" value={demo.dataset.name}/><Stat label="SOURCE" value={demo.dataset.source}/>
        <Stat label="OBSERVATIONS" value={demo.dataset.observationCount.toLocaleString()}/>
        <Stat label="TIME RANGE" value={`${demo.dataset.timeRange.start.toLocaleString()}–${demo.dataset.timeRange.end.toLocaleString()}`} detail={demo.dataset.timeRange.unit}/>
        <Stat label="OVERALL FAILURE RATE" value={percent(demo.dataset.failureRate)} detail="Synthetic baseline run"/>
        <Stat label="OPERATING REGIMES" value={demo.dataset.regimes.length} detail={`${demo.dataset.regimes[0].name}: ${demo.dataset.regimes[0].start}–${demo.dataset.regimes[0].end}; ${demo.dataset.regimes[1].name}: ${demo.dataset.regimes[1].start}–${demo.dataset.regimes[1].end}`}/>
      </div>
      <div className="table-wrap"><table><thead><tr><th>VARIABLE</th><th>UNIT</th><th>VISIBILITY</th></tr></thead><tbody>{demo.dataset.variables.map(variable => <tr key={variable.id}><td><code>{variable.id}</code></td><td>{variable.unit}</td><td>{variable.visibility}</td></tr>)}</tbody></table></div>
    </Section>

    <Section id="demo-graph" title="Causal graph">
      <p className="muted">{demo.graph.disclaimer}</p><h3 className="synthetic-demo-subheading">{demo.graph.title}</h3><DemoGraph/>
    </Section>

    <Section id="demo-investigation" title="Failure investigation">
      <p className="synthetic-demo-lead">{demo.investigation.scenario}</p>
      <div className="synthetic-demo-stats">
        <Stat label="BASELINE LOAD SETPOINT" value={number(demo.dataset.baseline.machineLoadSetpoint, 3)}/>
        <Stat label="MEAN MACHINE LOAD" value={number(demo.dataset.baseline.machineLoad, 3)}/>
        <Stat label="MEAN COOLANT FLOW" value={demo.dataset.baseline.coolantFlow === null ? 'Not reported' : `${number(demo.dataset.baseline.coolantFlow, 2)} L/min`}/><Stat label="BASELINE COOLANT SETPOINT" value={`${number(demo.dataset.baseline.coolantSetpoint, 2)} L/min`} detail="Sweep baseline control value"/>
        <Stat label="MEAN TEMPERATURE" value={`${number(demo.dataset.baseline.temperature, 2)} °C`}/>
        <Stat label="MEAN VIBRATION" value={`${number(demo.dataset.baseline.vibration, 2)} mm/s`}/>
        <Stat label="MEAN PRESSURE" value={`${number(demo.dataset.baseline.pressure, 2)} bar`}/>
        <Stat label="FAILURE RATE" value={percent(demo.dataset.failureRate)} detail="Baseline simulator run"/>
      </div>
      <div className="synthetic-demo-note"><Info size={16}/><span>{demo.investigation.suspectedMechanism}</span></div>
    </Section>

    <Section id="demo-evidence" title="Correlation versus intervention">
      <div className="synthetic-demo-evidence-columns">
        <div><span className="synthetic-demo-kind">SYNTHETIC OBSERVATIONAL PATTERN</span><h3>{labels[demo.observationalAssociation.variables[0]]} and {labels[demo.observationalAssociation.variables[1]]}</h3><p>{demo.observationalAssociation.description}</p><p className="muted">{demo.observationalAssociation.limitation}</p><b className="synthetic-demo-no-stat">No numeric association statistic is included in this fixture.</b></div>
        <div><span className="synthetic-demo-kind">PRECOMPUTED SIMULATOR MEASUREMENTS</span><h3>Setpoint changes tested in the simulator</h3><p>The intervention table below records simulator outcomes after setting a control. That is a different evidence source from an association in observed synthetic telemetry.</p><p className="muted">These measurements describe this simulator and its configured scenario; they are not real-world outcomes.</p></div>
      </div>
    </Section>

    <Section id="demo-what-if" title="What-if simulator">
      <p className="muted">Precomputed synthetic simulator measurements · seed {demo.provenance.simulatorSeed} · {demo.dataset.observationCount.toLocaleString()} observations per comparison. Differences are intervention minus baseline and are percentage points.</p>
      {[{ key: 'machine_load_setpoint', title: 'Machine-load setpoint', data: loadRuns }, { key: 'coolant_setpoint', title: 'Coolant setpoint', data: coolantRuns }].map(group => <div className="synthetic-demo-dose" key={group.key}>
        <h3>{group.title}</h3><div className="chart shorter"><ResponsiveContainer width="100%" height="100%"><LineChart data={group.data.map(run => ({ ...run, deltaPp: run.failureRateDifference * 100 }))}><CartesianGrid strokeDasharray="3 3"/><XAxis dataKey="value"/><YAxis tickFormatter={(value: number) => `${value.toFixed(0)} pp`}/><Tooltip formatter={(value: number) => `${Number(value).toFixed(2)} pp`}/><Line type="monotone" dataKey="deltaPp" name="Failure-rate difference" stroke="#347968" dot={{ r: 4 }}/></LineChart></ResponsiveContainer></div>
        <div className="table-wrap"><table><thead><tr><th>TESTED SETTING</th><th>BASELINE RATE</th><th>INTERVENTION RATE</th><th>DIFFERENCE</th><th>MEAN TEMP.</th><th>MEAN VIBRATION</th><th>MEAN PRESSURE</th></tr></thead><tbody>{group.data.map(run => <tr key={run.value}><td>{run.value} {group.key === 'coolant_setpoint' ? 'L/min' : ''}</td><td>{percent(run.baselineFailureRate)}</td><td>{percent(run.interventionFailureRate)}</td><td>{number(run.failureRateDifference * 100, 2)} pp</td><td>{number(run.meanTemperature, 2)} °C</td><td>{number(run.meanVibration, 2)} mm/s</td><td>{number(run.meanPressure, 2)} bar</td></tr>)}</tbody></table></div>
        <p className="synthetic-demo-footnote">Mean machine load at this setting: {group.data.map(run => `${run.value} → ${number(run.meanMachineLoad, 3)}`).join(' · ')}</p>
      </div>)}
      <div className="synthetic-demo-note"><Info size={16}/><span>These are precomputed synthetic simulator measurements. They are not live runs, model predictions, or measured outcomes from a physical machine.</span></div>
    </Section>

    <Section id="demo-recommendation" title="Intervention candidate selection">
      {recommendation && <div className="synthetic-demo-recommendation"><span className="synthetic-demo-kind">SELECTED FROM TESTED FIXTURE CANDIDATES</span><h3>Machine-load setpoint → {recommendation.value}</h3><div className="synthetic-demo-stats"><Stat label="TESTED BASELINE" value={number(recommendation.baselineValue, 3)}/><Stat label="TESTED VALUE" value={number(recommendation.value, 2)}/><Stat label="BASELINE SIMULATOR FAILURE RATE" value={percent(recommendation.baselineFailureRate)}/><Stat label="INTERVENTION SIMULATOR FAILURE RATE" value={percent(recommendation.interventionFailureRate)}/><Stat label="ABSOLUTE CHANGE" value={`${number(Math.abs(recommendation.value - recommendation.baselineValue), 3)} setpoint units`}/></div><p>{demo.recommendation.rationale} The fixture’s displayed threshold is {percent(demo.recommendation.maximumFailureRate)}; this selected candidate’s simulator failure rate is {percent(recommendation.interventionFailureRate)}.</p><p className="muted">{demo.recommendation.limitation}</p><p className="muted">This is a simulator-measured candidate result. No observational model prediction is supplied.</p></div>}
    </Section>

    <Section id="demo-limitations" title="Confidence, provenance and limitations">
      <div className="synthetic-demo-note"><Info size={16}/><span>Evidence provenance is shown by type: synthetic observational telemetry pattern, predefined graph/scenario, and precomputed simulator measurements. These sources are not interchangeable.</span></div>
      <h3 className="synthetic-demo-subheading">Scenario assumptions</h3><ul>{demo.provenance.assumptions.map(item => <li key={item}>{item}</li>)}</ul>
      <h3 className="synthetic-demo-subheading">Limitations</h3><ul>{demo.provenance.limitations.map(item => <li key={item}>{item}</li>)}</ul>
      <p className="muted">No statistical confidence scores are shown. In particular, the result spread is not a confidence interval.</p>
    </Section>

    <Section id="demo-regimes" title="Dynamic regime demonstration">
      <p className="muted">A predefined simulated parameter change at timestep {demo.regimeChange.timestep.toLocaleString()} separates the two displayed regimes.</p>
      <div className="synthetic-demo-regime"><div><span>INITIAL · {demo.dataset.regimes[0].start}–{demo.dataset.regimes[0].end}</span><b>{demo.regimeChange.before}</b><small>Coolant coefficient in temperature equation</small></div><ArrowRight/><div><span>DEGRADED · {demo.dataset.regimes[1].start}–{demo.dataset.regimes[1].end}</span><b>{demo.regimeChange.after}</b><small>Coolant coefficient in temperature equation</small></div></div>
      <p>{demo.regimeChange.explanation}</p>
    </Section>
    <p className="synthetic-demo-footer"><EvidenceLabel/> Fixture version {demo.version}. Leave this page using the workspace navigation; the uploaded-data workspace remains separate.</p>
  </div>;
}
