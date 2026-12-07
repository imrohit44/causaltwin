import { FACTORY_SIMULATOR_EVIDENCE, findFactorySimulatorEvidence } from './factorySimulatorEvidence';

export type ScenarioRegime = 'initial' | 'changed';
export type ScenarioInputs = { machineLoad: number; coolantSetpoint: number; regime: ScenarioRegime };
export type ScenarioNode = {
  id: string; label: string; kind: 'observed' | 'latent'; unit: string;
  x: number; y: number; role?: string;
};
export type ScenarioEdge = { source: string; target: string };
export type ScenarioResult = {
  machineLoad: number; coolantSetpoint: number; coolantFlow: number;
  temperature: number; vibration: number; pressure: number;
  internalStress: number; failureRisk: number;
};

/**
 * A transparent frontend scenario model for interface exploration. Its values
 * are assumptions for this screen, not measurements or causal-engine output.
 */
const loadBaselineEvidence = findFactorySimulatorEvidence('machine_load_setpoint', 0.25)!;
const coolantBaselineEvidence = findFactorySimulatorEvidence('coolant_setpoint', 25)!;
const simulatorLimits = FACTORY_SIMULATOR_EVIDENCE.sweep_configuration.simulator_config.operating_limits;

export const INVESTIGATION_SCENARIO_MODEL = {
  version: 2,
  title: 'Proposed Causal Model',
  evidenceLabel: 'Proposed scenario model · not a discovered graph',
  baseline: { machineLoad: loadBaselineEvidence.baseline_control_value, coolantSetpoint: coolantBaselineEvidence.baseline_control_value, regime: 'initial' as const },
  controls: {
    machineLoad: { apiVariable: 'machine_load_setpoint', minimum: simulatorLimits.load_min, maximum: simulatorLimits.load_max, step: 0.01, unit: 'fraction' },
    coolantSetpoint: { apiVariable: 'coolant_setpoint', minimum: simulatorLimits.coolant_flow_min, maximum: simulatorLimits.coolant_flow_max, step: 0.5, unit: 'L/min' },
  },
  nodes: [
    { id: 'machine_load', label: 'Machine Load', kind: 'observed', unit: 'fraction', x: 100, y: 80 },
    { id: 'coolant_setpoint', label: 'Coolant Setpoint', kind: 'observed', unit: 'L/min', x: 100, y: 250 },
    { id: 'coolant_flow', label: 'Coolant Flow', kind: 'observed', unit: 'L/min', x: 320, y: 250 },
    { id: 'temperature', label: 'Temperature', kind: 'observed', unit: '°C', x: 530, y: 80 },
    { id: 'vibration', label: 'Vibration', kind: 'observed', unit: 'mm/s RMS', x: 320, y: 80 },
    { id: 'pressure', label: 'Pressure', kind: 'observed', unit: 'bar', x: 530, y: 250 },
    { id: 'internal_stress', label: 'Internal Stress', kind: 'latent', unit: 'scenario index', x: 735, y: 150, role: 'Latent variable' },
    { id: 'failure', label: 'Failure', kind: 'observed', unit: 'risk estimate', x: 930, y: 150, role: 'Outcome' },
  ] satisfies ScenarioNode[],
  edges: [
    { source: 'machine_load', target: 'temperature' },
    { source: 'machine_load', target: 'vibration' },
    { source: 'machine_load', target: 'pressure' },
    { source: 'coolant_setpoint', target: 'coolant_flow' },
    { source: 'coolant_flow', target: 'temperature' },
    { source: 'vibration', target: 'internal_stress' },
    { source: 'machine_load', target: 'internal_stress' },
    { source: 'internal_stress', target: 'failure' },
    { source: 'pressure', target: 'failure' },
  ] satisfies ScenarioEdge[],
  regimes: {
    initial: { label: 'Initial operating conditions', coolingResponse: 17 },
    changed: { label: 'Changed operating conditions', coolingResponse: 9 },
  },
  equations: {
    temperatureBase: 40,
    temperatureLoadEffect: 32,
    vibrationBase: 0.4,
    vibrationLoadEffect: 5.2,
    pressureBase: 30,
    pressureLoadEffect: 110,
    stressLoadWeight: 0.5,
    stressVibrationWeight: 0.28,
    failureRiskIntercept: -4.5,
    failureStressWeight: 3,
    failurePressureWeight: 1.2,
  },
  normalization: { temperatureMaximum: 115, vibrationMaximum: 8.5, pressureMaximum: 180 },
  recommendation: {
    machineLoadTarget: loadBaselineEvidence.setpoint_value,
    title: 'Reduce machine load to lower the modeled failure risk.',
    rationale: 'In this scenario, machine load contributes to vibration, latent internal stress, and pressure. Those pathways affect the failure-risk estimate. Coolant changes temperature, but temperature is not a cause of failure in this proposed graph.',
  },
  calculationNotes: [
    'Temperature is calculated from a base value, normalized machine load, coolant setting, and the selected operating-condition assumption.',
    'Vibration and pressure are calculated from normalized machine load.',
    'The latent internal-stress scenario combines normalized load and vibration. Temperature is an observable indicator associated with operating conditions; it does not feed the failure calculation.',
    'The failure-risk estimate combines latent internal stress and pressure. Pressure is included because the scenario calculation models a load-to-pressure relationship and a pressure-to-failure relationship.',
  ],
  limitations: [
    'This is an illustrative frontend scenario calculation, not an output from causal discovery or the backend simulation provider.',
    'The scenario parameters have not been calibrated or validated against this uploaded dataset or a physical machine.',
    'Risk values are not statistical estimates and include no confidence interval or quantified uncertainty.',
    'The proposed graph is hypothetical and does not establish that these relationships hold in the real system.',
  ],
} as const;

function clamp(value: number, minimum: number, maximum: number): number {
  return Math.min(maximum, Math.max(minimum, value));
}

export function calculateScenario(inputs: ScenarioInputs): ScenarioResult {
  const model = INVESTIGATION_SCENARIO_MODEL;
  const loadRange = model.controls.machineLoad.maximum - model.controls.machineLoad.minimum;
  const coolantRange = model.controls.coolantSetpoint.maximum - model.controls.coolantSetpoint.minimum;
  const load = clamp(inputs.machineLoad, model.controls.machineLoad.minimum, model.controls.machineLoad.maximum);
  const coolant = clamp(inputs.coolantSetpoint, model.controls.coolantSetpoint.minimum, model.controls.coolantSetpoint.maximum);
  const loadNormalized = (load - model.controls.machineLoad.minimum) / loadRange;
  const coolantFlow = coolant;
  const coolantFlowNormalized = (coolantFlow - model.controls.coolantSetpoint.minimum) / coolantRange;
  const temperature = clamp(
    model.equations.temperatureBase + model.equations.temperatureLoadEffect * loadNormalized
      - model.regimes[inputs.regime].coolingResponse * coolantFlowNormalized,
    20,
    model.normalization.temperatureMaximum,
  );
  const vibration = clamp(
    model.equations.vibrationBase + model.equations.vibrationLoadEffect * loadNormalized,
    0.1,
    model.normalization.vibrationMaximum,
  );
  const pressure = clamp(
    model.equations.pressureBase + model.equations.pressureLoadEffect * loadNormalized,
    10,
    model.normalization.pressureMaximum,
  );
  const internalStress = model.equations.stressLoadWeight * loadNormalized
    + model.equations.stressVibrationWeight * vibration / model.normalization.vibrationMaximum;
  const riskLogit = model.equations.failureRiskIntercept
    + model.equations.failureStressWeight * internalStress
    + model.equations.failurePressureWeight * pressure / model.normalization.pressureMaximum;
  return {
    machineLoad: load,
    coolantSetpoint: coolant,
    coolantFlow,
    temperature,
    vibration,
    pressure,
    internalStress,
    failureRisk: 1 / (1 + Math.exp(-riskLogit)),
  };
}

export function evaluateInvestigationScenario(inputs: ScenarioInputs) {
  const model = INVESTIGATION_SCENARIO_MODEL;
  const baselineInputs: ScenarioInputs = { ...INVESTIGATION_SCENARIO_MODEL.baseline, regime: inputs.regime };
  const baseline = calculateScenario(baselineInputs);
  const selected = calculateScenario(inputs);
  const recommendedInputs: ScenarioInputs = {
    ...baselineInputs,
    machineLoad: Math.max(
      INVESTIGATION_SCENARIO_MODEL.controls.machineLoad.minimum,
      Math.min(INVESTIGATION_SCENARIO_MODEL.controls.machineLoad.maximum, INVESTIGATION_SCENARIO_MODEL.recommendation.machineLoadTarget),
    ),
  };
  const recommendationCanReduceLoad = recommendedInputs.machineLoad < baselineInputs.machineLoad;
  const recommended = calculateScenario(recommendedInputs);
  const initialRegime = calculateScenario({ ...inputs, regime: 'initial' });
  const changedRegime = calculateScenario({ ...inputs, regime: 'changed' });
  return {
    baseline,
    selected,
    recommended,
    initialRegime,
    changedRegime,
    selectedRiskDifferencePp: (selected.failureRisk - baseline.failureRisk) * 100,
    recommendationTemperatureDifference: recommended.temperature - baseline.temperature,
    recommendationRiskDifferencePp: (recommended.failureRisk - baseline.failureRisk) * 100,
    recommendationTitle: recommendationCanReduceLoad
      ? model.recommendation.title
      : 'Machine load is already at the lowest scenario setting.',
    recommendationRationale: recommendationCanReduceLoad
      ? model.recommendation.rationale
      : 'The current scenario is at the lower bound; this model does not propose a further reduction.',
    regimeTemperatureDifference: changedRegime.temperature - initialRegime.temperature,
    regimeRiskDifferencePp: (changedRegime.failureRisk - initialRegime.failureRisk) * 100,
  };
}
