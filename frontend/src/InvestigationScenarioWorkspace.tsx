import { useState } from 'react';
import { ArrowRight, Info, SlidersHorizontal } from 'lucide-react';
import {
  evaluateInvestigationScenario,
  INVESTIGATION_SCENARIO_MODEL as model,
  ScenarioInputs,
  ScenarioNode,
} from './investigationScenario';

const number = (value: number, digits = 1) => value.toFixed(digits);
const pct = (value: number) => `${number(value * 100, 1)}%`;
const signed = (value: number, suffix: string) => `${value > 0 ? '+' : ''}${number(value, 1)}${suffix}`;
const nodes = model.nodes as readonly ScenarioNode[];
const byId = new Map(nodes.map(node => [node.id, node]));

function ProposedGraph() {
  return <div className="scenario-graph-wrap">
    <div className="scenario-graph-scroll"><svg viewBox="0 0 1040 340" role="img" aria-label="Proposed directed causal model with observed and latent variables">
      <defs><marker id="scenario-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0 0L10 5L0 10z" fill="#5f8472"/></marker></defs>
      {model.edges.map(edge => {
        const from = byId.get(edge.source)!, to = byId.get(edge.target)!;
        const dx = to.x - from.x, dy = to.y - from.y, distance = Math.hypot(dx, dy);
        const ux = dx / distance, uy = dy / distance, clip = 70;
        return <line key={`${edge.source}-${edge.target}`} x1={from.x + ux * clip} y1={from.y + uy * 27} x2={to.x - ux * clip} y2={to.y - uy * 27} markerEnd="url(#scenario-arrow)" className="scenario-edge"/>;
      })}
      {nodes.map(node => <g key={node.id} transform={`translate(${node.x} ${node.y})`}>
        <rect x="-68" y="-28" width="136" height="56" rx="7" className={`scenario-node ${node.kind}`}/>
        <text textAnchor="middle" y="-3" className="scenario-node-label">{node.label}</text>
        <text textAnchor="middle" y="15" className="scenario-node-meta">{node.role ?? node.unit}</text>
      </g>)}
    </svg></div>
    <div className="scenario-graph-legend"><span><i className="observed"/> Observed variable</span><span><i className="latent"/> Latent variable, not directly observed</span><span><b>→</b> Proposed direction</span></div>
    <ul className="scenario-relationships">{model.edges.map(edge => <li key={`${edge.source}-${edge.target}`}><code>{byId.get(edge.source)?.label}</code><ArrowRight size={13}/><code>{byId.get(edge.target)?.label}</code></li>)}</ul>
  </div>;
}

function Outcome({ label, value, unit }: { label: string; value: string; unit?: string }) {
  return <div className="scenario-outcome"><span>{label}</span><b>{value}{unit ? ` ${unit}` : ''}</b></div>;
}

export default function InvestigationScenarioWorkspace() {
  const [inputs, setInputs] = useState<ScenarioInputs>({ ...model.baseline });
  const evaluation = evaluateInvestigationScenario(inputs);
  const change = (key: 'machineLoad' | 'coolantSetpoint', value: number) => {
    if (Number.isFinite(value)) setInputs(current => ({ ...current, [key]: value }));
  };
  const loadControl = model.controls.machineLoad;
  const coolantControl = model.controls.coolantSetpoint;

  return <div className="investigation-scenario">
    <div className="scenario-status"><Info size={17}/><div><b>Proposed model · not discovered from your dataset</b><span>The relationships and calculations on this page are a transparent scenario model. They are not a result from the causal engine, a validated causal effect, or a measured outcome.</span></div><span className="badge warn">HYPOTHETICAL</span></div>

    <section className="card scenario-section">
      <div className="card-head"><div><span className="section-kicker">GRAPH STRUCTURE</span><h2>{model.title}</h2></div><span className="badge neutral">Proposed relationships</span></div>
      <p className="muted">This model sketches one possible factory pathway. Arrows are hypotheses for exploration; they do not describe edges discovered or verified by this investigation.</p>
      <ProposedGraph/>
    </section>

    <section className="card scenario-section">
      <div className="card-head"><div><span className="section-kicker">THREE DIFFERENT IDEAS</span><h2>Correlation, causality and intervention</h2></div></div>
      <div className="scenario-concepts">
        <article><span>01 · OBSERVATION</span><h3>Observational association</h3><p>Temperature and failure can move together in the recorded data. That pattern alone does not tell us that temperature causes failure.</p></article>
        <article><span>02 · MECHANISM</span><h3>Proposed causal relationship</h3><p>A causal explanation proposes a mechanism. Here, the hypothetical graph connects temperature to latent internal stress, then to failure.</p></article>
        <article><span>03 · WHAT-IF</span><h3>Intervention</h3><p>An intervention deliberately sets a variable in a model and evaluates the downstream scenario. These calculations are illustrative and are not executed on equipment.</p></article>
      </div>
    </section>

    <section className="card scenario-section">
      <div className="card-head"><div><span className="section-kicker">INTERVENTION ANALYSIS</span><h2>What-if controls</h2></div><SlidersHorizontal size={17} className="scenario-icon"/></div>
      <p className="muted">Adjust the proposed operating inputs to recalculate the scenario. Values below are assumptions entered into this frontend model, not observations from the uploaded dataset.</p>
      <div className="scenario-controls">
        <label><span>Machine Load <b>{number(inputs.machineLoad, 2)}</b></span><input type="range" min={loadControl.minimum} max={loadControl.maximum} step={loadControl.step} value={inputs.machineLoad} onChange={event => change('machineLoad', Number(event.target.value))}/><small>{loadControl.unit}</small></label>
        <label><span>Coolant Setpoint <b>{number(inputs.coolantSetpoint, 1)} L/min</b></span><input type="range" min={coolantControl.minimum} max={coolantControl.maximum} step={coolantControl.step} value={inputs.coolantSetpoint} onChange={event => change('coolantSetpoint', Number(event.target.value))}/><small>{coolantControl.unit}</small></label>
        <label className="scenario-regime-control">Operating conditions<select value={inputs.regime} onChange={event => setInputs(current => ({ ...current, regime: event.target.value as ScenarioInputs['regime'] }))}><option value="initial">Initial conditions</option><option value="changed">Changed conditions</option></select><small>Assumption set used by the scenario calculation</small></label>
      </div>
      <div className="scenario-baseline-row"><div><span>BASELINE OPERATING CONDITIONS</span><b>Machine Load {number(evaluation.baseline.machineLoad, 2)} · Coolant Setpoint {number(evaluation.baseline.coolantSetpoint, 1)} L/min</b></div><div><span>SELECTED SCENARIO</span><b>Machine Load {number(evaluation.selected.machineLoad, 2)} · Coolant Setpoint {number(evaluation.selected.coolantSetpoint, 1)} L/min</b></div></div>
      <h3 className="scenario-subheading">Predicted Outcomes</h3>
      <div className="scenario-outcomes">
        <Outcome label="Downstream temperature" value={number(evaluation.selected.temperature)} unit="°C"/>
        <Outcome label="Downstream vibration" value={number(evaluation.selected.vibration, 2)} unit="mm/s RMS"/>
        <Outcome label="Failure-risk estimate" value={pct(evaluation.selected.failureRisk)}/>
        <Outcome label="Risk difference from baseline" value={signed(evaluation.selectedRiskDifferencePp, ' pp')}/>
      </div>
      <p className="scenario-disclaimer">Scenario estimates only · calculated from the assumptions shown in this interface · not causal-engine predictions, statistical estimates, or real-world measurements.</p>
      <details className="scenario-assumptions"><summary>Scenario calculation assumptions and limitations</summary><ul>{model.calculationNotes.map(item => <li key={item}>{item}</li>)}{model.limitations.map(item => <li key={item}>{item}</li>)}</ul></details>
    </section>

    <section className="card scenario-section">
      <div className="card-head"><div><span className="section-kicker">SCENARIO-BASED SUGGESTION</span><h2>Recommended Intervention</h2></div></div>
      <div className="scenario-recommendation"><h3>{evaluation.recommendationTitle}</h3><p>{evaluation.recommendationRationale}</p><div className="scenario-outcomes">
        <Outcome label="Baseline parameter · Machine Load" value={number(evaluation.selected.machineLoad, 2)}/>
        <Outcome label="Recommended parameter · Machine Load" value={number(evaluation.recommended.machineLoad, 2)}/>
        <Outcome label="Predicted temperature change" value={signed(evaluation.recommendationTemperatureDifference, ' °C')}/>
        <Outcome label="Predicted failure-risk change" value={signed(evaluation.recommendationRiskDifferencePp, ' pp')}/>
      </div><small>This suggestion follows only the frontend scenario rules above. It is not a backend recommendation, an operational command, or evidence of a verified intervention.</small></div>
    </section>

    <section className="card scenario-section">
      <div className="card-head"><div><span className="section-kicker">DYNAMIC SYSTEM REPRESENTATION</span><h2>Before and after operating-condition change</h2></div></div>
      <p className="muted">The same selected controls are evaluated under two explicit scenario assumption sets. The proposed graph structure is unchanged; the assumed coolant-to-temperature response differs.</p>
      <div className="scenario-regime-grid">{[
        { label: model.regimes.initial.label, result: evaluation.initialRegime },
        { label: model.regimes.changed.label, result: evaluation.changedRegime },
      ].map(item => <article key={item.label}><span>{item.label}</span><Outcome label="Temperature" value={number(item.result.temperature)} unit="°C"/><Outcome label="Vibration" value={number(item.result.vibration, 2)} unit="mm/s RMS"/><Outcome label="Failure-risk estimate" value={pct(item.result.failureRisk)}/></article>)}</div>
      <p className="scenario-regime-difference">Across these scenario assumptions, changed-minus-initial temperature is {signed(evaluation.regimeTemperatureDifference, ' °C')} and failure-risk difference is {signed(evaluation.regimeRiskDifferencePp, ' pp')}. These are calculated scenario differences, not detected or measured regime effects.</p>
    </section>
  </div>;
}
