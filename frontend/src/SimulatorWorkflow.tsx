import { ArrowRight, FlaskConical } from 'lucide-react';
import {
  evaluateInvestigationScenario,
  INVESTIGATION_SCENARIO_MODEL as model,
  ScenarioInputs,
} from './investigationScenario';
import { FACTORY_SIMULATOR_EVIDENCE, findFactorySimulatorEvidence } from './factorySimulatorEvidence';

type Props = {
  control: string;
  dose: number;
  onControlChange: (value: string) => void;
  onDoseChange: (value: number) => void;
};

const fmt = (value: number, digits = 2) => Number.isFinite(value) ? value.toFixed(digits) : '—';
const pct = (value: number) => `${fmt(value * 100, 2)}%`;
const pp = (value: number) => `${value > 0 ? '+' : ''}${fmt(value, 2)} pp`;
const machineControl = model.controls.machineLoad.apiVariable;
const coolantControl = model.controls.coolantSetpoint.apiVariable;
const seed = FACTORY_SIMULATOR_EVIDENCE.sweep_configuration.simulator_config.random_seed;
const sampleCount = FACTORY_SIMULATOR_EVIDENCE.sweep_configuration.n_observations;
const comparisonMetrics = [
  { label: 'Failure rate', key: 'failure_rate', unit: '%', percent: true },
  { label: 'Temperature', key: 'mean_temperature', unit: '°C', percent: false },
  { label: 'Vibration', key: 'mean_vibration', unit: 'mm/s RMS', percent: false },
  { label: 'Pressure', key: 'mean_pressure', unit: 'bar', percent: false },
  { label: 'Mean machine load', key: 'mean_machine_load', unit: '', percent: false },
] as const;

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

export default function SimulatorWorkflow({ control, dose, onControlChange, onDoseChange }: Props) {
  const selectedControl = control === machineControl ? machineControl : coolantControl;
  const candidates = FACTORY_SIMULATOR_EVIDENCE.sweep_results.filter(result => result.control_name === selectedControl);
  const limits = selectedControl === machineControl ? model.controls.machineLoad : model.controls.coolantSetpoint;
  const prediction = scenarioFor(selectedControl, dose);
  const recommendation = evaluateInvestigationScenario({ ...model.baseline });
  const recommendedLoad = recommendation.recommended.machineLoad;
  const measured = findFactorySimulatorEvidence(selectedControl, dose);
  const measuredRecommendation = findFactorySimulatorEvidence(machineControl, recommendedLoad);
  const evidenceGap = measured ? (measured.intervention_metrics.failure_rate - prediction.selected.failureRisk) * 100 : null;

  return <div className="simulator-workflow">
    <div className="scenario-flow" aria-label="Investigation workflow">
      <span><b>01</b> Investigate</span><span><b>02</b> Predict</span><span className="active"><b>03</b> Recommend</span><span className="active"><b>04–05</b> Test &amp; verify</span>
    </div>

    <section className="card sim-workflow-card">
      <div className="card-head"><div><span className="section-kicker">02 · PREDICT</span><h2>What-if scenario</h2></div><FlaskConical size={17} className="scenario-icon"/></div>
      <div className="form-grid sim-controls">
        <label>CONTROL TO TEST<select value={selectedControl} onChange={event => {
          const next = event.target.value;
          const nextCandidates = FACTORY_SIMULATOR_EVIDENCE.sweep_results.filter(result => result.control_name === next);
          onControlChange(next);
          onDoseChange(next === machineControl ? recommendedLoad : nextCandidates[nextCandidates.length - 1].setpoint_value);
        }}><option value={machineControl}>Machine Load</option><option value={coolantControl}>Coolant Setpoint</option></select></label>
        <label>TEST VALUE<select value={dose} onChange={event => onDoseChange(Number(event.target.value))}>{candidates.map(candidate => <option key={candidate.setpoint_value} value={candidate.setpoint_value}>{candidate.setpoint_value}</option>)}</select><small>Recorded simulator settings</small></label>
      </div>
      <h3 className="scenario-subheading">Predicted Outcomes · frontend scenario model</h3>
      <div className="scenario-outcomes">
        <div className="scenario-outcome"><span>Baseline Machine Load</span><b>{fmt(prediction.baseline.machineLoad)}</b></div>
        <div className="scenario-outcome"><span>Test Machine Load</span><b>{fmt(prediction.selected.machineLoad)}</b></div>
        <div className="scenario-outcome"><span>Baseline Coolant Setpoint</span><b>{fmt(prediction.baseline.coolantSetpoint, 1)} L/min</b></div>
        <div className="scenario-outcome"><span>Test Coolant Setpoint</span><b>{fmt(prediction.selected.coolantSetpoint, 1)} L/min</b></div>
        <div className="scenario-outcome"><span>Baseline Temperature</span><b>{fmt(prediction.baseline.temperature, 1)} °C</b></div>
        <div className="scenario-outcome"><span>Predicted Temperature</span><b>{fmt(prediction.selected.temperature, 1)} °C</b></div>
        <div className="scenario-outcome"><span>Predicted Vibration</span><b>{fmt(prediction.selected.vibration)} mm/s RMS</b></div>
        <div className="scenario-outcome"><span>Baseline Failure Risk</span><b>{pct(prediction.baseline.failureRisk)}</b></div>
        <div className="scenario-outcome"><span>Predicted Failure Risk</span><b>{pct(prediction.selected.failureRisk)}</b></div>
        <div className="scenario-outcome"><span>Risk change from baseline</span><b>{pp(prediction.selectedRiskDifferencePp)}</b></div>
      </div>
      <p className="scenario-disclaimer">Scenario estimates are calculated from the shared frontend model. They are separate from simulator measurements and uploaded CSV contents.</p>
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
        {measuredRecommendation && <div className="sim-recommendation-evidence"><b>Recorded simulator measurement at this setting</b><span>Failure rate: {pct(measuredRecommendation.baseline_metrics.failure_rate)} → {pct(measuredRecommendation.intervention_metrics.failure_rate)} ({pp((measuredRecommendation.metric_deltas.failure_rate?.absolute_change ?? 0) * 100)})</span><small>Seed {measuredRecommendation.seed}; {measuredRecommendation.n_observations.toLocaleString()} simulator observations.</small></div>}
        <small>The recommendation follows the displayed scenario rules; it is not an operational command or a verified real-world recommendation.</small>
      </div>
    </section>

    <section className="card sim-workflow-card">
      <div className="card-head"><div><span className="section-kicker">04–05 · TEST &amp; VERIFY</span><h2>Recorded simulator comparison</h2></div><span className="badge synthetic">SIMULATOR MEASUREMENT</span></div>
      <p className="muted">These paired outcomes were measured in the included synthetic factory simulator using seed {seed} and {sampleCount.toLocaleString()} observations. They are distinct from the frontend estimates and from any uploaded CSV.</p>
      {measured ? <article className="sim-result">
        <h3>{selectedControl === machineControl ? 'Machine Load' : 'Coolant Setpoint'}: {fmt(measured.setpoint_value)}</h3>
        <div className="sim-evidence-grid">
          <div><span>FRONTEND SCENARIO ESTIMATE</span><b>Failure Risk {pct(prediction.selected.failureRisk)}</b><small>Temperature {fmt(prediction.selected.temperature, 1)} °C · Vibration {fmt(prediction.selected.vibration)} mm/s RMS</small></div>
          <div><span>SIMULATOR MEASUREMENT</span><b>Failure Rate {pct(measured.intervention_metrics.failure_rate)}</b><small>Temperature {fmt(measured.intervention_metrics.mean_temperature, 1)} °C · Vibration {fmt(measured.intervention_metrics.mean_vibration)} mm/s RMS</small></div>
          <div><span>MEASURED − SCENARIO ESTIMATE</span><b>{pp(evidenceGap!)}</b><small>Descriptive difference; the scenario model is not calibrated to this simulator run.</small></div>
        </div>
        <div className="metric-comparisons"><Metric label={selectedControl === machineControl ? 'Machine Load setpoint' : 'Coolant Setpoint'} baseline={measured.baseline_control_value} intervention={measured.intervention_control_value} delta={measured.intervention_control_value - measured.baseline_control_value} unit={selectedControl === machineControl ? '' : ' L/min'}/>{comparisonMetrics.map(({label, key, unit, percent}) => <Metric key={key} label={label} baseline={measured.baseline_metrics[key]} intervention={measured.intervention_metrics[key]} delta={measured.metric_deltas[key]?.absolute_change ?? null} unit={unit} percent={percent}/>)}</div>
        <details><summary>Simulator provenance and limitations</summary><pre className="json">{JSON.stringify({ simulation_id: measured.simulation_id, scenario_id: measured.scenario_id, control: measured.control_name, baseline_control_value: measured.baseline_control_value, intervention_value: measured.intervention_control_value, seed: measured.seed, n_observations: measured.n_observations, comparison_method: measured.comparison_method, limitations: measured.limitations }, null, 2)}</pre></details>
      </article> : <p className="sim-empty">No recorded measurement exists for this exact setting. Select one of the listed settings to view an existing simulator comparison.</p>}
    </section>
  </div>;
}
