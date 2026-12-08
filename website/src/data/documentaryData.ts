export type MachineStage = {
  id: string;
  step: string;
  label: string;
  temp: string;
  vibration: string;
  status: string;
  tone: 'normal' | 'rising' | 'warning' | 'failure';
  caption: string;
};

export const MACHINE_SEQUENCE: MachineStage[] = [
  {
    id: 'normal',
    step: '01',
    label: 'Normal Operation',
    temp: '54.2 °C',
    vibration: '2.3 mm/s',
    status: 'NOMINAL',
    tone: 'normal',
    caption: 'Baseline telemetry looks steady across sensors.',
  },
  {
    id: 'temp-rising',
    step: '02',
    label: 'Temperature Rising',
    temp: '66.8 °C',
    vibration: '3.1 mm/s',
    status: 'TEMP DRIFT',
    tone: 'rising',
    caption: 'Operating temperature climbs; cooling looks like an obvious suspect.',
  },
  {
    id: 'vib-increasing',
    step: '03',
    label: 'Vibration Increasing',
    temp: '69.7 °C',
    vibration: '3.9 mm/s',
    status: 'ANOMALY',
    tone: 'warning',
    caption: 'Multiple sensors move together as mechanical load increases.',
  },
  {
    id: 'failure-alert',
    step: '04',
    label: 'Failure Warning Appearing',
    temp: '72.4 °C',
    vibration: '4.4 mm/s',
    status: 'FAILURE ALERT (14.01%)',
    tone: 'failure',
    caption: 'Monitoring catches the failure—but cannot tell which variable caused it.',
  },
];

export type CausalNodeInfo = {
  id: 'load' | 'stress' | 'failure' | 'cooling' | 'temperature';
  label: string;
  role: string;
  summary: string;
  effectNote: string;
};

export const CAUSAL_NODES: CausalNodeInfo[] = [
  {
    id: 'load',
    label: 'Machine Load',
    role: 'Root Driver',
    summary:
      'Machine load drives both mechanical stress (via load, vibration, and pressure) and operating temperature.',
    effectNote: 'Reducing machine_load_setpoint to 0.30 cuts simulated failure rate from 14.01% to 0.15%.',
  },
  {
    id: 'stress',
    label: 'Internal Stress (Hidden)',
    role: 'Unmeasured Latent State',
    summary:
      'Internal stress is a hidden simulator variable caused by machine load, vibration, and pressure. Runtime discovery never sees it directly.',
    effectNote: 'Directly determines failure probability through a logistic threshold.',
  },
  {
    id: 'failure',
    label: 'Failure',
    role: 'Outcome',
    summary:
      'Binary failure events are sampled from hidden internal stress—not from temperature.',
    effectNote: 'Co-varies with temperature because both share Machine Load as a common cause.',
  },
  {
    id: 'cooling',
    label: 'Cooling (Coolant)',
    role: 'Symptom Control',
    summary:
      'Coolant flow lowers machine temperature directly, but has no causal path into internal stress or failure.',
    effectNote: 'Raising coolant_setpoint to 35 L/min drops temperature to 61.17°C while failure stays 14.01%.',
  },
  {
    id: 'temperature',
    label: 'Temperature',
    role: 'Correlated Symptom',
    summary:
      'Temperature rises whenever machine load rises, so it correlates strongly with failures without causing them.',
    effectNote: 'Fixing temperature alone treats the symptom and leaves the failure mechanism intact.',
  },
];

export const MONITORING_COMPARISON = [
  ['Detects unusual behaviour', 'Investigates causal relationships'],
  ['Shows correlated variables', 'Tests potential interventions'],
  ['Reports an anomaly', 'Evaluates what changes under intervention'],
  ['Alerts the operator', 'Presents evidence and limitations'],
] as const;

export const WORKFLOW_STAGES = [
  {
    id: 'observe',
    num: '01',
    title: 'OBSERVE',
    summary: 'Collect and prepare operational time-series data.',
    detail:
      'Validates column schemas, missing or non-finite values, operating bounds, and explicit window comparisons for regime shifts before any causal claim is made.',
  },
  {
    id: 'discover',
    num: '02',
    title: 'DISCOVER',
    summary: 'Investigate potential causal relationships and represent them in causal graphs.',
    detail:
      'Applies FCI and KCI conditional independence tests to observable columns only, outputting a Partial Ancestral Graph (PAG) that preserves unresolved ambiguity.',
  },
  {
    id: 'experiment',
    num: '03',
    title: 'EXPERIMENT',
    summary: 'Simulate interventions and evaluate their downstream effects.',
    detail:
      'Checks PAG-GAC identifiability, estimates total causal contrasts via standardized g-computation, or runs paired synthetic simulator interventions.',
  },
  {
    id: 'recommend',
    num: '04',
    title: 'RECOMMEND',
    summary: 'Compare candidate interventions and explain the available evidence, uncertainty and limitations.',
    detail:
      'Reports moving-block bootstrap confidence intervals alongside dataset provenance, and explicitly abstains when identification or support checks fail.',
  },
] as const;

export const MCP_LAYERS = [
  {
    id: 'ai-client',
    title: 'AI CLIENT',
    subtitle: 'Cursor / Claude Desktop / Other compatible clients',
    kind: 'client',
    explanation:
      'The user asks a natural-language question here. The AI host decides which MCP tools or resources to invoke without touching raw Python internals directly.',
  },
  {
    id: 'mcp-client',
    title: 'MCP CLIENT',
    subtitle: 'Protocol Host Layer (stdin / stdout JSON-RPC)',
    kind: 'client',
    explanation:
      'Maintains the standardized MCP transport connection to the server, discovers registered tool schemas, and forwards structured tool calls.',
  },
  {
    id: 'mcp-server',
    title: 'CAUSALTWIN MCP SERVER',
    subtitle: 'causaltwin-mcp (causaltwin.mcp.server:main)',
    kind: 'server',
    explanation:
      'Receives structured MCP requests, routes discovery stdout to stderr so stdio protocol frames stay clean, and manages session-scoped artifact handles in SessionRegistry.',
  },
  {
    id: 'mcp-capabilities',
    title: 'EXPOSED MCP CAPABILITIES',
    subtitle: '9 Tools · 1 Graph Resource · 1 Investigation Prompt',
    kind: 'server',
    explanation:
      'Exposes strict Pydantic-validated tools (load_telemetry through investigate_failure), the causaltwin_graph resource template, and the investigate_industrial_failure prompt.',
  },
  {
    id: 'causal-engine',
    title: 'CAUSAL INTELLIGENCE ENGINE',
    subtitle: 'Monitoring · FCI/KCI Discovery · PartialSCM · PAG-GAC · G-Computation',
    kind: 'engine',
    explanation:
      'Performs all statistical testing, graph orientation, identifiability verification, and causal effect estimation in pure Python—MCP never performs causal reasoning itself.',
  },
  {
    id: 'data-sim',
    title: 'DATA + CAUSAL GRAPHS + INTERVENTION SIMULATOR',
    subtitle: 'SessionRegistry Artifacts & Observable Simulator Boundary',
    kind: 'data',
    explanation:
      'Stores exact in-memory DataFrames, DiscoveryReports, PartialSCMs, and IdentificationResults, while keeping hidden ground-truth state isolated from runtime discovery.',
  },
] as const;

export const MCP_QUERY_FLOW = [
  '1. The AI client sends a tool request through MCP.',
  '2. CausalTwin receives the structured request.',
  '3. The relevant investigation tool executes.',
  '4. The causal engine processes the request.',
  '5. CausalTwin returns structured results through MCP.',
  '6. The AI client presents the findings to the user.',
] as const;

export type McpToolDoc = {
  name: string;
  stage: string;
  plain: string;
  inputs: string;
  returns: string;
  exampleRequest: string;
  exampleResponse: string;
};

export const MCP_TOOLS: McpToolDoc[] = [
  {
    name: 'load_telemetry',
    stage: '01 · Observe',
    plain: 'Registers observable telemetry from a local CSV file or the built-in synthetic factory simulator.',
    inputs: 'source ("csv" | "simulator"), optional path, n_samples, seed',
    returns: 'dataset_id, column names, row count, and dataset_fingerprint (never raw rows)',
    exampleRequest: `{
  "source": "simulator",
  "n_samples": 5000,
  "seed": 42
}`,
    exampleResponse: `{
  "dataset_id": "ds_8f3a19c204b1",
  "n_rows": 5000,
  "columns": ["machine_load_setpoint", "machine_load", "coolant_setpoint", "coolant_flow", "temperature", "vibration", "pressure", "failure"],
  "dataset_fingerprint": "a49e10c7..."
}`,
  },
  {
    name: 'assess_data_quality',
    stage: '01 · Observe',
    plain: 'Checks a registered dataset for missing values, non-finite numbers, operating bounds, and stale sensors without modifying it.',
    inputs: 'dataset_id',
    returns: 'DataQualityReport (status, n_rows, n_issues, issues)',
    exampleRequest: `{
  "dataset_id": "ds_8f3a19c204b1"
}`,
    exampleResponse: `{
  "status": "PASS",
  "n_rows": 5000,
  "n_issues": 0,
  "issues": []
}`,
  },
  {
    name: 'assess_regime_shift',
    stage: '01 · Observe',
    plain: 'Compares two caller-specified row windows [start, end) to detect univariate distribution or correlation shifts.',
    inputs: 'dataset_id, reference_start, reference_end, current_start, current_end',
    returns: 'RegimeReport (status, distribution_changes, relationship_changes, affected_variables)',
    exampleRequest: `{
  "dataset_id": "ds_8f3a19c204b1",
  "reference_start": 0,
  "reference_end": 2500,
  "current_start": 2500,
  "current_end": 5000
}`,
    exampleResponse: `{
  "status": "CHANGE_DETECTED",
  "affected_variables": ["coolant_flow", "coolant_setpoint"],
  "relationship_changes": []
}`,
  },
  {
    name: 'discover_causal_graph',
    stage: '02 · Discover',
    plain: 'Runs FCI/KCI (or PC/Fisher-Z) on registered observable telemetry and returns a Partial Ancestral Graph.',
    inputs: 'dataset_id, algorithm ("fci" | "pc"), ci_test ("kci" | "fisherz"), optional start_row/end_row, max_samples, enforce_setpoint_tiers',
    returns: 'report_id and DiscoveryReport (status, edges with PAG endpoints, assumptions, limitations)',
    exampleRequest: `{
  "dataset_id": "ds_8f3a19c204b1",
  "algorithm": "fci",
  "ci_test": "kci",
  "max_samples": 400
}`,
    exampleResponse: `{
  "report_id": "rep_4b12d0e9a712",
  "status": "SUCCESS",
  "algorithm": "fci",
  "ci_test": "kci",
  "n_rows_used": 400,
  "edges": ["machine_load_setpoint --> machine_load", "..."]
}`,
  },
  {
    name: 'build_partial_scm',
    stage: '02 · Discover',
    plain: 'Builds a conservative PartialSCM bound to the dataset fingerprint and discovery metadata without inventing equations.',
    inputs: 'dataset_id, report_id, optional dataset_version, assumed_exogenous_roots',
    returns: 'model_id and PartialSCM summary (status, variable_models, provenance)',
    exampleRequest: `{
  "dataset_id": "ds_8f3a19c204b1",
  "report_id": "rep_4b12d0e9a712"
}`,
    exampleResponse: `{
  "model_id": "f4a21c908b31e02d",
  "status": "ANCESTRAL_ONLY",
  "variables": 8
}`,
  },
  {
    name: 'identify_intervention',
    stage: '03 · Experiment',
    plain: 'Evaluates formal PAG Generalized Adjustment Criterion (GAC) identifiability for a treatment-outcome pair.',
    inputs: 'model_id, report_id, treatment, outcome, effect_type ("total")',
    returns: 'identification_id, status ("IDENTIFIED" | "UNSUPPORTED" | "INSUFFICIENT_INFORMATION"), rigour, adjustment_set',
    exampleRequest: `{
  "model_id": "f4a21c908b31e02d",
  "report_id": "rep_4b12d0e9a712",
  "treatment": "machine_load_setpoint",
  "outcome": "failure"
}`,
    exampleResponse: `{
  "identification_id": "id_91c4e7203a5b",
  "status": "IDENTIFIED",
  "rigour": "FORMAL",
  "adjustment_set": []
}`,
  },
  {
    name: 'estimate_causal_effect',
    stage: '04 · Recommend',
    plain: 'Estimates a total causal contrast via g-computation only when formal identification, support, and stationarity gates pass.',
    inputs: 'dataset_id, identification_id, model_id, target_value, optional baseline_value, single_regime_confirmed, temporal_continuity_confirmed',
    returns: 'CausalEffectEstimate (status, estimated_effect, ci_lower, ci_upper, bootstrap_method, reasoning)',
    exampleRequest: `{
  "dataset_id": "ds_8f3a19c204b1",
  "identification_id": "id_91c4e7203a5b",
  "model_id": "f4a21c908b31e02d",
  "target_value": 0.30,
  "single_regime_confirmed": true
}`,
    exampleResponse: `{
  "status": "ESTIMATED",
  "estimator_name": "logistic_g_computation",
  "estimated_effect": -0.138,
  "bootstrap_method": "moving_block_bootstrap"
}`,
  },
  {
    name: 'investigate_failure',
    stage: 'Orchestrator',
    plain: 'Runs the session-scoped quality, optional regime check, discovery, SCM, identification, and gated estimation workflow.',
    inputs: 'treatment, outcome, optional dataset_id, row bounds, target_value, single_regime_confirmed, simulator_interventions',
    returns: 'Structured multi-stage investigation report with explicit abstentions if prerequisites fail',
    exampleRequest: `{
  "treatment": "machine_load_setpoint",
  "outcome": "failure",
  "target_value": 0.30,
  "single_regime_confirmed": true
}`,
    exampleResponse: `{
  "status": "COMPLETED",
  "stages": {
    "data_quality": "PASS",
    "discovery": "SUCCESS",
    "identification": "IDENTIFIED",
    "estimation": "ESTIMATED"
  }
}`,
  },
  {
    name: 'simulate_intervention',
    stage: 'Synthetic Oracle',
    plain: 'Compares paired baseline and intervention runs in a registered synthetic simulator scenario; does not control real equipment.',
    inputs: 'dataset_id, interventions (mapping of control to numeric value), optional n_repeats, seed',
    returns: 'Measured synthetic temperature and failure-rate deltas across paired simulator runs',
    exampleRequest: `{
  "dataset_id": "ds_8f3a19c204b1",
  "interventions": { "machine_load_setpoint": 0.30 },
  "n_repeats": 5
}`,
    exampleResponse: `{
  "source": "synthetic_simulator",
  "delta_temperature_mean": -19.43,
  "delta_failure_rate": -0.1386
}`,
  },
];

export const ENGINE_PIPELINE_STAGES = [
  {
    id: 'operational-data',
    label: 'Operational Data',
    term: 'Observable Telemetry Only',
    plain: 'Receives the 8 measurable industrial columns. Hidden simulator state (internal_stress) is strictly excluded.',
  },
  {
    id: 'data-prep',
    label: 'Data Preparation',
    term: 'Quality & Regime Checks',
    plain: 'Detects missing/non-finite entries, constant sensors, out-of-range readings, and caller-specified window shifts.',
  },
  {
    id: 'causal-discovery',
    label: 'Causal Discovery (FCI / KCI)',
    term: 'FCI & KCI',
    plain: 'FCI is a causal discovery method that accounts for possible hidden confounding; KCI is a kernel statistical test for conditional independence.',
  },
  {
    id: 'causal-graph',
    label: 'Causal Graph (PAG)',
    term: 'Partial Ancestral Graph',
    plain: 'PAG is a graph representation that preserves uncertainty about causal structure using marks like -->, o->, o-o, and <->.',
  },
  {
    id: 'identification',
    label: 'Identification Checks',
    term: 'PAG-GAC Identification',
    plain: 'Checks whether a causal effect can be estimated from the available assumptions and graph. Abstains when no valid adjustment set exists.',
  },
  {
    id: 'scm',
    label: 'Structural Causal Model',
    term: 'Partial SCM',
    plain: 'A mathematical model record binding discovered ancestry to exact dataset fingerprints and discovery metadata.',
  },
  {
    id: 'estimation',
    label: 'Intervention Estimation',
    term: 'Standardized G-Computation',
    plain: 'Estimates total causal contrasts (OLS for continuous outcomes, L2-regularized logistic IRLS for binary failure) with support checks.',
  },
  {
    id: 'recommendation',
    label: 'Evidence and Recommendation',
    term: 'Abstention-Safe Output',
    plain: 'Returns estimates with moving-block bootstrap intervals, or explicitly abstains (UNSUPPORTED / INSUFFICIENT_DATA) when checks fail.',
  },
] as const;

export const EVIDENCE_ITEMS = [
  {
    id: 'discovery-eval',
    title: 'Causal discovery results (FCI/KCI)',
    summary: 'Evaluated separately against the 9-edge latent-projected ground-truth graph.',
    detail:
      'The discovery benchmark scores skeleton precision/recall, PAG endpoint compatibility, and false definite ancestral claims across 400-row uniform subsamples within pre-shift and post-shift windows.',
  },
  {
    id: 'id-checks',
    title: 'Identification checks (PAG-GAC)',
    summary: 'Formal total-effect check before any numeric estimator is allowed to run.',
    detail:
      'Verifies amenability, visible directed edges, forbidden-set exclusion, and definite-status non-causal path blocking. Direct-effect requests and non-amenable graphs return UNSUPPORTED.',
  },
  {
    id: 'estimator-val',
    title: 'Estimator validation vs. discovery evaluation',
    summary: 'Constructed-graph estimator validation is kept strictly separate from end-to-end discovery.',
    detail:
      'Validating standardized g-computation against a known graph tests the estimator math and support checks—it does not prove that observational causal discovery recovers the true graph in every regime.',
  },
  {
    id: 'sim-results',
    title: 'Intervention simulation results',
    summary: 'Paired common-random-number simulator runs measure synthetic system response.',
    detail:
      'In the 10,000-row simulator (seed 42), cooling (35 L/min) lowers temperature 69.74°C → 61.17°C with 14.01% failure unchanged, while load = 0.30 cuts failure 14.01% → 0.15%.',
  },
  {
    id: 'abstentions',
    title: 'Abstentions and their reasons',
    summary: 'CausalTwin refuses to guess when evidence or support is missing.',
    detail:
      'Abstentions trigger when no possibly directed path exists in the discovered PAG, when a target extrapolates beyond observed support (e.g., coolant_setpoint = 38 outside 10–35 L/min), or when binary event counts or stationarity confirmation are insufficient.',
  },
] as const;

export const TECH_ARCHITECTURE_GROUPS = [
  {
    group: 'Causal engine',
    role: 'Discovery, PAG-GAC identification & g-computation',
    items: ['Python', 'FCI', 'KCI', 'PAG', 'Structural Causal Models'],
  },
  {
    group: 'Data',
    role: 'Numerical computation & telemetry validation',
    items: ['NumPy', 'Pandas'],
  },
  {
    group: 'Backend',
    role: 'HTTP workflow API & artifact persistence',
    items: ['FastAPI', 'SQLite'],
  },
  {
    group: 'Frontend',
    role: 'Interactive investigation & documentary UI',
    items: ['React', 'TypeScript'],
  },
  {
    group: 'Integration',
    role: 'Standardized AI client connectivity',
    items: ['Model Context Protocol (MCP)'],
  },
] as const;
