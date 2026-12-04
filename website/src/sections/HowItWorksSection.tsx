import { ArrowDown, ArrowRight, Database, Network, ShieldCheck } from 'lucide-react';
import { InfoCallout, SectionHeader, WorkflowStage, type WorkflowStageData } from '../components/Documentation';

const stages: WorkflowStageData[] = [
  {
    id: 'workflow-measurements', role: 'DATA INPUT', title: 'Ingest measurement data',
    inputs: <>A CSV and explicit <code>DatasetSpec</code> for generic datasets, or the existing factory-demo/factory-shaped upload route.</>,
    does: <>Validates declared columns and values, parses declared measurement timestamps, preserves extra columns, and registers a dataset for the current process.</>,
    produces: <>A dataset ID, its measurements, schema metadata, validation result, and provenance fingerprint.</>,
    necessity: <>Later analysis needs stable variable meanings, types, and row identity. Generic eligibility is declared; it is not inferred from names.</>,
    usedBy: <>Generic discovery and the downstream effect, simulation, recommendation, and snapshot routes use the registered dataset. The factory workflow uses its own ingestion path.</>,
  },
  {
    id: 'workflow-events', role: 'SEPARATE INPUT', title: 'Ingest and align event records',
    inputs: <>A second CSV plus an event schema declaring timestamp, event type, timezone, and any optional fields.</>,
    does: <>Validates and retains event rows separately. The alignment endpoint groups timestamps into explicitly configured fixed-duration UTC windows, anchored to the chosen measurement window start; it reports events outside that range.</>,
    produces: <>An event-stream ID and fingerprint, original event records/source rows, then an alignment summary with counts by event type and window.</>,
    necessity: <>Events describe occurrences; they are not measurement values. Keeping them separate avoids silently turning labels or event names into causal variables.</>,
    usedBy: <>The current alignment display and audit trail use the summary. Event-derived features are not currently fed into causal discovery, and alignment does not establish causality.</>,
  },
  {
    id: 'workflow-quality-regime', role: 'DATA CHECKS', title: 'Check data quality and operating windows',
    inputs: <>Measurement schema, values, timestamp/order metadata, and—where supplied—explicit row-window boundaries.</>,
    does: <>The factory investigation orchestration runs data-quality checks and can compare explicitly supplied windows for regime changes. Generic ingestion validates its declared schema and values; generic analysis also enforces its selected window and downstream regime/temporal confirmation safeguards.</>,
    produces: <>Validation findings and, where the relevant factory monitoring path is used, data-quality and regime-assessment reports. A regime signal is an observed distribution change, not evidence that a causal mechanism changed.</>,
    necessity: <>Missing, invalid, or mixed-condition data can make discovery and estimation misleading. A monitor does not itself certify a homogeneous regime.</>,
    usedBy: <>Discovery uses validated selected rows. Effect estimation and model-based simulation apply their own support and explicit confirmation checks.</>,
  },
  {
    id: 'workflow-discovery', role: 'OBSERVATIONAL ANALYSIS', title: 'Discover possible causal structure',
    inputs: <>Selected eligible numeric variables, a dataset/window, a method, significance level, sample cap, and seed.</>,
    does: <>The generic route maps <code>fci_kci</code> to FCI with KCI, or <code>pc_fisherz</code> to PC with Fisher’s Z. The default generic sample cap is 400. Categorical and integer/count variables are rejected from these numeric discovery tracks rather than silently encoded.</>,
    produces: <>An investigation report: selected variables, method/configuration, assumptions, warnings, limitations, and a graph with endpoint marks.</>,
    necessity: <>Conditional-independence patterns constrain which graph structures are compatible with the observations under each algorithm’s assumptions.</>,
    usedBy: <>The graph is available for interpretation, PAG-GAC total-effect identification, supported estimation/simulation requests, and graph snapshots. A graph is not causal proof.</>,
  },
  {
    id: 'workflow-graph', role: 'GRAPH REPRESENTATION', title: 'Preserve uncertainty in graph endpoints',
    inputs: <>The graph returned by discovery: a FCI PAG or PC CPDAG representation.</>,
    does: <>Serializes tail, arrow, and circle endpoints without completing unknown directions. For example, <code>o-o</code> keeps two circles; <code>---</code> remains undirected; <code>--&gt;</code> retains its tail-to-arrow marks. Rule-based orientation provenance is reported separately when available.</>,
    produces: <>Graph nodes and edges with original endpoints and notation.</>,
    necessity: <>An unresolved or undirected edge represents remaining uncertainty. Drawing it as an arrow would add a claim the algorithm did not return.</>,
    usedBy: <>Identification and model-based simulation inspect the actual graph state; the UI renders the same marks and exposes an accessible edge list.</>,
  },
  {
    id: 'workflow-estimation', role: 'OBSERVATIONAL EFFECT', title: 'Identify first, estimate second',
    inputs: <>An investigation ID, explicitly selected actionable treatment and declared outcome, requested contrast, and confirmation/window fields supported by the API.</>,
    does: <>The backend checks total-effect identification using PAG-GAC before calling the conservative estimator. It then applies support, positivity, variable-type, regime, and other estimator safeguards. Unsupported or insufficient cases can skip or abstain.</>,
    produces: <>Separate identification and estimation statuses, adjustment-set information, diagnostics, assumptions, and an estimate/uncertainty only when actually returned.</>,
    necessity: <>Identification asks whether the effect is determined under the graph and assumptions. Estimation asks for its magnitude from the available observations. Passing one does not imply passing the other.</>,
    usedBy: <>The investigation report presents the result as observational analysis. Generic what-if simulation performs additional graph and mechanism checks; it does not simply reuse an observational estimate as an experiment.</>,
  },
  {
    id: 'workflow-simulation', role: 'MODEL-BASED WHAT-IF', title: 'Simulate a supported treatment change',
    inputs: <>The generic path receives an investigation, eligible treatment/outcome, baseline and target values, and required regime/continuity confirmations. The factory path receives a registered simulator scenario and explicit simulator control value.</>,
    does: <>The generic provider requires a supported fully directed acyclic graph and fits supported mechanisms from the selected observations before propagating a do-setting through the model. The factory endpoint instead runs the synthetic simulator itself.</>,
    produces: <>For generic data, a model-based predicted comparison or structured unsupported/abstained result. For factory data, measured synthetic simulator outcomes under the specified run.</>,
    necessity: <>A graph alone does not supply numerical mechanisms. These evidence paths must remain distinct: fitted observational mechanisms are not an executed experiment, and simulator measurements are not real-world predictions.</>,
    usedBy: <>The UI displays either the fitted-model what-if result or the factory simulator measurement with its evidence source and limitations.</>,
  },
  {
    id: 'workflow-recommendation', role: 'CONSTRAINED SEARCH', title: 'Rank only supplied intervention candidates',
    inputs: <>A baseline, explicit candidate values, treatment/outcome, an at-most or at-least goal, a threshold, and required safeguards.</>,
    does: <>The recommendation provider simulates each candidate against the same baseline, checks feasibility against the outcome goal, then ranks feasible values by absolute distance from baseline. Ties use a deterministic ordering.</>,
    produces: <>All candidate outcomes, feasibility/rejection reasons, distance costs, and either the lowest-cost feasible supplied candidate, no feasible candidate, or abstention.</>,
    necessity: <>An explicit candidate set and objective bound the search. Distance is a simple numeric cost, not a financial or operational cost.</>,
    usedBy: <>The report highlights a candidate only if recommended. It is not an operational command, real-system guarantee, or proof of global optimality.</>,
  },
  {
    id: 'workflow-snapshots', role: 'WINDOW HISTORY', title: 'Store and compare graph snapshots',
    inputs: <>An ordered list of explicit row windows and one discovery method/configuration for the current registered dataset.</>,
    does: <>Runs discovery independently for each window and stores successful or failed-window records as immutable local SQLite snapshots. Comparison classifies persistent, appeared, disappeared, or endpoint-changed adjacencies only when provenance and settings are compatible.</>,
    produces: <>Chronologically retrievable snapshots, including graph endpoints, report reference, dataset/specification provenance, and comparison metrics.</>,
    necessity: <>Window-specific results need provenance and should not be silently merged into a synthetic graph. A changed endpoint is a change in discovered representation, not proof of a changing causal mechanism.</>,
    usedBy: <>The graph history page displays each snapshot and compares two selected records without orienting or inferring missing edges.</>,
  },
];

export default function HowItWorksSection() {
  return <section id="how-it-works" className="content-section documentation-section workflow-documentation" aria-labelledby="how-title">
    <SectionHeader number="02 — WORKFLOW" title="Each stage adds a different kind of evidence." intro="A dataset can move through several analysis steps, but each answers a different question. CausalTwin keeps observations, identification, model-based predictions, and simulator experiments separate in its reports." />
    <nav className="workflow-toc" aria-label="How it works table of contents"><b>ON THIS PAGE</b>{stages.map((stage, index) => <a key={stage.id} href={`#${stage.id}`}><span>{String(index + 1).padStart(2, '0')}</span>{stage.title}</a>)}</nav>
    <div className="workflow-sequence" aria-label="Data and analysis workflow"><span><Database size={15}/> Measurements</span><ArrowRight size={14}/><span><Network size={15}/> Discovery graph</span><ArrowRight size={14}/><span><ShieldCheck size={15}/> Supported next step</span><ArrowDown className="sequence-down" size={14}/><span className="sequence-parallel">Events remain a separate timestamped stream</span></div>
    <InfoCallout label="One API boundary, distinct data path" >
      <p>Factory-specific monitoring and simulator interventions remain distinct from generic dataset analysis. Generic event alignment does not add event features to the discovery matrix.</p>
    </InfoCallout>
    <div className="workflow-stages">{stages.map((stage, index) => <WorkflowStage key={stage.id} stage={stage} index={index} />)}</div>
  </section>;
}
