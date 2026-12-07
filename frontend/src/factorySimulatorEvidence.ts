import sweep from './data/factory-simulator-evidence.json';

export const FACTORY_SIMULATOR_EVIDENCE = sweep;
export type FactorySimulatorEvidenceRecord = typeof sweep.sweep_results[number];

export function findFactorySimulatorEvidence(control: string, value: number): FactorySimulatorEvidenceRecord | undefined {
  return sweep.sweep_results.find(result => result.control_name === control && Math.abs(result.setpoint_value - value) < 1e-9);
}
