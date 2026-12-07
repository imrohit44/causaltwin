import { ArrowRight, FlaskConical } from 'lucide-react';
import {
  evaluateInvestigationScenario,
  INVESTIGATION_SCENARIO_MODEL as model,
  ScenarioInputs,
} from './investigationScenario';

type Simulation = {
  simulation_id: string;
  scenario_id: string;
  control_variable: string;
  baseline_control_value: number;
  intervention_value: number;
  baseline_metrics: Record<string, number>;
  intervention_metrics: Record<string, number>;
  metric_deltas: Record<string, { absolute_change: number | null }>;
  seed: number;
  n_observations: number;
  comparison_method: string;
  limitations: string[];
};

type Props = {
  dataset: { source: string } | null;
  simulations: Simulation[];
  busy: boolean;
  control: string;
  dose: number;
  onControlChange: (value: string) => void;
  onDoseChange: (value: number) => void;
  onSimulate: (value: number, control: string) => void;
  onLoadFactory: () => void;
};

const fmt = (value: number, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : '—';
const pct = (value: number) => `${fmt(value * 100, 2)}%`;
const pp = (value: number) => `${value > 0 ? '+' : ''}${fmt(value, 2)} pp`;
const machineControl = model.controls.machineLoad.apiVariable;
const coolantControl = model.controls.coolantSetpoint.apiVariable;

function scenarioFor(control: string, value: number) {
  const inputs: ScenarioInputs = {
    ...model.baseline,
    machineLoad: control === machineControl ? value : model.baseline.machineLoad,
    coolantSetpoint: control === coolantControl ? value : model.baseline.coolantSetpoint,
  };
  return evaluateInvestigationScenario(inputs);
}

function Metric({ label, baseline, intervention, delta, unit = '', percent = false }: {
  label: string; baseline: number; intervention: number; delta: number | null; unit?: string; percent?: boolean;
}) {
  const show = (value: number) => `${percent ? fmt(value * 100, 2) : fmt(value)}${percent ? '%' : unit ? ` ${unit}` : ''}`;
  return <div className="sim-metric"><b>{label}</b><span>Baseline <strong>{show(baseline)}</strong></span><span>Test <strong>{show(intervention)}</strong></span><span>Change <strong>{delta === null ? '—' : percent ? pp(delta * 100) : `${delta > 0 ? '+' : ''}${fmt(delta)}${unit ? ` ${unit}` : ''}`}</strong></span></div>;
}

function PredictionCard({ control, value, heading = 'Predicted Outcomes' }: { control: string; value: number; heading?: string }) {
  const result = scenarioFor(control, value);
  return <div className="scenario-outcomes">
    <div className="scenario-outcome"><span>Baseline Machine Load</span><b>{fmt(result.baseline.machineLoad)}</b></div>
    <div className="scenario-outcome"><span>Baseline Coolant Setpoint</span><b>{fmt(result.baseline.coolantSetpoint, 1)} L/min</b></div>
    <div className="scenario-outcome"><span>Test Machine Load</span><b>{fmt(result.selected.machineLoad)}</b></div>
    <div className="scenario-outcome"><span>Test Coolant Setpoint</span><b>{fmt(result.selected.coolantSetpoint, 1)} L/min</b></div>
    <div className="scenario-outcome"><span>Scenario Baseline Temperature</span><b>{fmt(result.baseline.temperature, 1)} °C</b></div>
    <div className="scenario-outcome"><span>Scenario Baseline Vibration</span><b>{fmt(result.baseline.vibration)} mm/s RMS</b></div>
    <div className="scenario-outcome"><span>Scenario Baseline Failure Risk</span><b>{pct(result.baseline.failureRisk)}</b></div>
    <div className="scenario-outcome"><span>Predicted Temperature</span><b>{fmt(result.selected.temperature, 1)} °C</b></div>
    <div className="scenario-outcome"><span>Predicted Vibration</span><b>{fmt(result.selected.vibration)} mm/s RMS</b></div>
    <div className="scenario-outcome"><span>Predicted Failure Risk</span><b>{pct(result.selected.failureRisk)}</b></div>
    <div className="scenario-outcome"><span>Risk change from scenario baseline</span><b>{pp(result.selectedRiskDifferencePp)}</b></div>
    <span className="sim-sr-only">{heading}</span>
  </div>;
}

export default function SimulatorWorkflow({ dataset, simulations, busy, control, dose, onControlChange, onDoseChange, onSimulate, onLoadFactory }: Props) {
  const selectedControl = control === machineControl ? machineControl : coolantControl;
  const limits = selectedControl === machineControl ? model.controls.machineLoad : model.controls.coolantSetpoint;
  const prediction = scenarioFor(selectedControl, dose);
  const recommendation = evaluateInvestigationScenario({ ...model.baseline });
  const recommendedLoad = recommendation.recommended.machineLoad;
  const canMeasure = dataset?.source === 'builtin_demo';
  const measuredRecommendation = simulations.find(item => item.control_variable === machineControl
    && Math.abs(item.intervention_value - recommendedLoad) < 0.001);

  return <div className="simulator-workflow">
    <div className="scenario-flow" aria-label="Investigation workflow">
      <span><b>01</b> Investigate</span><span><b>02</b> Predict</span><span className="active"><b>03</b> Recommend</span><span className="active"><b>04–05</b> Test &amp; verify</span>
    </div>

    <section className="card sim-workflow-card">
      <div className="card-head"><div><span className="section-kicker">02 · PREDICT</span><h2>Scenario estimate before testing</h2></div><FlaskConical size={17} className="scenario-icon"/></div>
      <div className="form-grid sim-controls">
        <label>CONTROL TO TEST<select value={selectedControl} onChange={event => { const next = event.target.value; onControlChange(next); onDoseChange(next === coolantControl ? model.controls.coolantSetpoint.maximum : recommendedLoad); }}><option value={machineControl}>Machine Load</option><option value={coolantControl}>Coolant Setpoint</option></select></label>
        <label>INTERVENTION VALUE<input type="number" min={limits.minimum} max={limits.maximum} step={limits.step} value={dose} onChange={event => onDoseChange(Number(event.target.value))}/><small>Allowed scenario range: {limits.minimum}–{limits.maximum} {limits.unit}</small></label>
        <button className="primary" disabled={!canMeasure || busy || !Number.isFinite(dose) || dose < limits.minimum || dose > limits.maximum} onClick={() => onSimulate(dose, selectedControl)}>Run simulator test</button>
        <button className="outline" disabled={!canMeasure || busy} onClick={() => selectedControl === machineControl ? onSimulate(model.controls.coolantSetpoint.maximum, coolantControl) : onSimulate(recommendedLoad, machineControl)}>Test {selectedControl === machineControl ? `Coolant Setpoint at ${fmt(model.controls.coolantSetpoint.maximum, 1)}` : `recommended Machine Load at ${fmt(recommendedLoad)}`}</button>
      </div>
      {!canMeasure && <p className="sim-data-required">{dataset ? 'Simulator measurements are unavailable for uploaded datasets; the scenario estimate above is not an uploaded-data result.' : 'The scenario estimate is available without a dataset. Load the factory dataset to run and view simulator measurements.'}</p>}
      <h3 className="scenario-subheading">Predicted Outcomes · frontend scenario model</h3>
      <PredictionCard control={selectedControl} value={dose}/>
      <p className="scenario-disclaimer">These estimates are calculated by the proposed frontend scenario model. They are not output from the causal engine or measurements from the uploaded dataset.</p>
    </section>

    <section className="card sim-workflow-card">
      <div className="card-head"><div><span className="section-kicker">03 · RECOMMEND</span><h2>Recommended Intervention</h2></div></div>
      <div className="scenario-recommendation">
        <h3>{recommendation.recommendationTitle}</h3>
        <p>{recommendation.recommendationRationale}</p>
        <div className="scenario-outcomes">
          <div className="scenario-outcome"><span>Baseline Machine Load</span><b>{fmt(recommendation.baseline.machineLoad)}</b></div>
          <div className="scenario-outcome"><span>Proposed Machine Load</span><b>{fmt(recommendedLoad)}</b></div>
          <div className="scenario-outcome"><span>Predicted Temperature Change</span><b>{recommendation.recommendationTemperatureDifference > 0 ? '+' : ''}{fmt(recommendation.recommendationTemperatureDifference, 1)} °C</b></div>
          <div className="scenario-outcome"><span>Predicted Failure-risk Change</span><b>{pp(recommendation.recommendationRiskDifferencePp)}</b></div>
        </div>
        <p>Temperature alone is not the effective intervention in this scenario. Coolant can lower Temperature while leaving the modeled load, stress and pressure paths unchanged.</p>
        {measuredRecommendation ? <div className="sim-recommendation-evidence"><b>Simulator measurement for this setting</b><span>Failure rate: {pct(measuredRecommendation.baseline_metrics.failure_rate)} → {pct(measuredRecommendation.intervention_metrics.failure_rate)} ({pp((measuredRecommendation.metric_deltas.failure_rate?.absolute_change ?? 0) * 100)})</span><small>Synthetic simulator outcomes, seed {measuredRecommendation.seed}; not measurements from uploaded telemetry.</small></div> : <button className="outline" disabled={!canMeasure || busy} onClick={() => onSimulate(recommendedLoad, machineControl)}>{canMeasure ? 'Measure this recommended setting' : 'Load factory data to measure this setting'}{canMeasure && <ArrowRight size={14}/>}</button>}
        <small>The recommendation is selected from this scenario model; it is not a verified operational recommendation.</small>
      </div>
    </section>

    <section className="card sim-workflow-card">
      <div className="card-head"><div><span className="section-kicker">04–05 · TEST &amp; VERIFY</span><h2>Simulator measurements</h2></div><span className="badge synthetic">SIMULATOR-MEASURED</span></div>
      <p className="muted">Each explicit test runs paired baseline and intervention worlds in the factory simulator with the same seed. These are simulator measurements, separate from the scenario estimates and uploaded dataset.</p>
      {simulations.length === 0 && <div className="sim-empty"><p>{canMeasure ? 'Run a simulator test above to see measured outcomes beside the scenario estimate.' : 'No simulator measurement is available. Scenario estimates above are still visible; measurements require the built-in factory simulator and are never inferred from uploaded data.'}</p>{!dataset && <button className="outline" disabled={busy} onClick={onLoadFactory}>Load factory dataset</button>}</div>}
      {simulations.map(result => {
        const resultPrediction = scenarioFor(result.control_variable, result.intervention_value);
        const predictedRisk = resultPrediction.selected.failureRisk;
        const measuredRisk = result.intervention_metrics.failure_rate;
        const outcomeGap = (measuredRisk - predictedRisk) * 100;
        return <article className="sim-result" key={result.simulation_id}>
          <h3>{result.control_variable === 'machine_load_setpoint' ? 'Machine Load' : 'Coolant Setpoint'}: {fmt(result.intervention_value)}</h3>
          <p className="muted">Seed {result.seed} · {result.n_observations.toLocaleString()} simulator observations · {result.comparison_method.replace(/_/g, ' ')}</p>
          <div className="sim-evidence-grid">
            <div><span>SCENARIO ESTIMATE</span><b>Failure Risk {pct(predictedRisk)}</b><small>Temperature {fmt(resultPrediction.selected.temperature, 1)} °C · Vibration {fmt(resultPrediction.selected.vibration)} mm/s RMS</small></div>
            <div><span>SIMULATOR MEASUREMENT</span><b>Failure Rate {pct(measuredRisk)}</b><small>Temperature {fmt(result.intervention_metrics.mean_temperature, 1)} °C · Vibration {fmt(result.intervention_metrics.mean_vibration)} mm/s RMS</small></div>
            <div><span>MEASURED − SCENARIO ESTIMATE</span><b>{pp(outcomeGap)}</b><small>Descriptive difference only; the scenario model is not calibrated to this simulator run.</small></div>
          </div>
          <div className="metric-comparisons"><Metric label={result.control_variable === machineControl ? 'Machine Load setpoint' : 'Coolant Setpoint'} baseline={result.baseline_control_value} intervention={result.intervention_value} delta={result.intervention_value - result.baseline_control_value} unit={result.control_variable === machineControl ? '' : 'L/min'} percent={false}/>{[
            ['Failure rate', 'failure_rate', '%', true],
            ['Temperature', 'mean_temperature', '°C', false],
            ['Vibration', 'mean_vibration', 'mm/s RMS', false],
            ['Pressure', 'mean_pressure', 'bar', false],
            ['Mean machine load', 'mean_machine_load', '', false],
          ].map(([label, key, unit, percent]: any) => <Metric key={key} label={label} baseline={result.baseline_metrics[key]} intervention={result.intervention_metrics[key]} delta={result.metric_deltas[key]?.absolute_change ?? null} unit={unit} percent={percent}/>)}</div>
          <details><summary>Simulator provenance and limitations</summary><pre className="json">{JSON.stringify({ simulation_id: result.simulation_id, scenario_id: result.scenario_id, control_variable: result.control_variable, baseline_control_value: result.baseline_control_value, intervention_value: result.intervention_value, seed: result.seed, n_observations: result.n_observations, limitations: result.limitations }, null, 2)}</pre></details>
        </article>;
      })}
    </section>
  </div>;
}
