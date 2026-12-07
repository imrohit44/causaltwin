import { useState } from 'react';
import { ArrowRight, SlidersHorizontal } from 'lucide-react';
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
        if (edge.source === 'machine_load' && edge.target === 'temperature') {
          return <path key={`${edge.source}-${edge.target}`} d={`M ${from.x + 68} ${from.y} C ${from.x + 150} 10 ${to.x - 150} 10 ${to.x - 68} ${to.y}`} markerEnd="url(#scenario-arrow)" className="scenario-edge" fill="none"/>;
        }
        if (edge.source === 'machine_load' && edge.target === 'internal_stress') {
          return <path key={`${edge.source}-${edge.target}`} d={`M ${from.x + 65} ${from.y + 8} C 280 135 560 190 ${to.x - 70} ${to.y + 5}`} markerEnd="url(#scenario-arrow)" className="scenario-edge" fill="none"/>;
        }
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

export default function InvestigationScenarioWorkspace({ onOpenTest }: { onOpenTest: () => void }) {
  const [inputs, setInputs] = useState<ScenarioInputs>({ ...model.baseline });
  const evaluation = evaluateInvestigationScenario(inputs);
  const change = (key: 'machineLoad' | 'coolantSetpoint', value: number) => {
    if (Number.isFinite(value)) setInputs(current => ({ ...current, [key]: value }));
  };
  const loadControl = model.controls.machineLoad;
  const coolantControl = model.controls.coolantSetpoint;

  return <div className="investigation-scenario">
    <nav className="scenario-flow" aria-label="Investigation workflow">
      <span className="active"><b>01</b> Investigate</span><span><b>02</b> Predict</span><span><b>03</b> Recommend</span>
      <button type="button" onClick={onOpenTest}><b>04–05</b> Test &amp; verify <ArrowRight size={14}/></button>
    </nav>
    <section className="card scenario-section">
      <div className="card-head"><div><span className="section-kicker">01 · INVESTIGATE</span><h2>{model.title}</h2></div><span className="badge neutral">Proposed relationships</span></div>
      <p className="muted">This proposed model treats Machine Load as an upstream operating condition. It can affect Temperature, Vibration, Pressure and latent Internal Stress. Coolant Setpoint acts through Coolant Flow to change Temperature. Temperature is an observable indicator here, not a direct cause of Failure.</p>
      <ProposedGraph/>
    </section>

    <section className="card scenario-section">
      <div className="card-head"><div><span className="section-kicker">THREE DIFFERENT IDEAS</span><h2>Correlation, causality and intervention</h2></div></div>
      <div className="scenario-concepts">
        <article><span>OBSERVATION</span><h3>Temperature and Failure can co-vary</h3><p>Machine Load can raise both Temperature and the modeled failure pathways. Their association alone does not show that Temperature causes Failure.</p></article>
        <article><span>PROPOSED PATHWAYS</span><h3>Follow the mechanism</h3><p>Machine Load and Vibration feed latent Internal Stress, which contributes to Failure. Pressure also contributes to Failure in this scenario model.</p></article>
        <article><span>INTERVENTION</span><h3>Change a cause candidate</h3><p>Raising coolant can lower Temperature without changing modeled Failure Risk. Lowering Machine Load affects the stress and pressure pathways.</p></article>
      </div>
    </section>

    <section className="card scenario-section">
      <div className="card-head"><div><span className="section-kicker">02 · PREDICT</span><h2>Predict a change</h2></div><SlidersHorizontal size={17} className="scenario-icon"/></div>
      <p className="muted">Adjust Machine Load or Coolant Setpoint. The scenario model recalculates downstream values; these are not results from the uploaded dataset or causal-engine predictions.</p>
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
      <div className="card-head"><div><span className="section-kicker">03 · RECOMMEND</span><h2>Recommended Intervention</h2></div></div>
      <div className="scenario-recommendation"><h3>{evaluation.recommendationTitle}</h3><p>{evaluation.recommendationRationale}</p><div className="scenario-outcomes">
        <Outcome label="Baseline Machine Load" value={number(evaluation.baseline.machineLoad, 2)}/>
        <Outcome label="Recommended parameter · Machine Load" value={number(evaluation.recommended.machineLoad, 2)}/>
        <Outcome label="Predicted temperature change" value={signed(evaluation.recommendationTemperatureDifference, ' °C')}/>
        <Outcome label="Predicted failure-risk change" value={signed(evaluation.recommendationRiskDifferencePp, ' pp')}/>
      </div><p>Changing coolant alone is not selected: it lowers the modeled temperature but does not change this model’s failure-risk calculation. Lower Machine Load reduces the modeled stress and pressure pathways.</p><button type="button" className="outline" onClick={onOpenTest}>Test this recommendation in the simulator <ArrowRight size={14}/></button><small>This scenario recommendation is not an operational command. Simulator outcomes are reported separately after a test is run.</small></div>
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
