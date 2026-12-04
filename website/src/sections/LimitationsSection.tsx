import { CircleAlert, Database, GitBranch, ShieldCheck, Timer } from 'lucide-react';
import { SectionHeader } from '../components/Documentation';

type Limitation = { title: string; why: string; effect: string; handling: string; user: string };

function LimitationRow({ item }: { item: Limitation }) {
  return <article className="limitation-row">
    <h4>{item.title}</h4>
    <dl>
      <div><dt>Constraint</dt><dd>{item.why}</dd></div>
      <div><dt>Possible effect</dt><dd>{item.effect}</dd></div>
      <div><dt>Current handling</dt><dd>{item.handling}</dd></div>
      <div><dt>Responsible use</dt><dd>{item.user}</dd></div>
    </dl>
  </article>;
}

const limitations: Limitation[] = [
  {
    title: 'Observed data can be incomplete or misleading',
    why: 'Measurements can contain missing, invalid, noisy, delayed, or miscalibrated values. Sampling can miss short events or produce few examples of a rare outcome. A structurally valid file does not establish representative sampling or correct measurement.',
    effect: 'Discovery and estimates can reflect recording artifacts, selection, or measurement error. Unobserved common causes can also create or mask associations.',
    handling: 'Ingestion validates declared schema and values; the quality monitor reports configured data issues. Generic discovery rejects missing and non-finite values in selected variables. It does not repair data or establish that the sample represents the process.',
    user: 'Verify sensor definitions, units, calibration, collection process, missingness, and event coverage. Treat validation as a format and data check, not evidence of causal validity.',
  },
  {
    title: 'Timestamps and event alignment do not establish causality',
    why: 'Measurements and events may use different clocks, timezones, cadence, or recording delays. Alignment groups records into explicit time windows; it does not prove that an event caused a later measurement.',
    effect: 'Incorrect clock interpretation or coarse windows can misplace events. Temporal precedence alone can still be confounded or coincidental.',
    handling: 'Event records remain separate from measurements. Alignment requires declared timestamp/timezone information and configured fixed-duration windows, reports records outside the measurement range, and does not create discovery variables or causal edges.',
    user: 'Confirm clock/timezone semantics and window size against source-system documentation. Do not treat aligned event counts as causes without a defensible design and assumptions.',
  },
  {
    title: 'Discovery depends on assumptions and finite data',
    why: 'FCI and PC infer graph structures from conditional-independence tests. Their results depend on the data-generating assumptions, test calibration, sample size, variable selection, and the chosen significance level. Observational data cannot guarantee recovery of the true graph.',
    effect: 'A graph can omit real relationships, include spurious ones, or leave direction unresolved. The default factory discovery cap is 400 rows; generic discovery also uses a configured sample cap, so a run may analyze fewer rows than the dataset contains.',
    handling: 'FCI/KCI returns PAG endpoint marks and can represent latent-confounding uncertainty; it does not remove the need for adequate data or correct assumptions. PC/Fisher-Z assumes causal sufficiency. Fisher-Z is intended for continuous variables and linear-Gaussian CI tests. KCI uses a numeric path; declared binary variables are encoded as 0/1 and calibration may be limited, especially for rare classes. Generic categorical and integer/count variables are not passed into these discovery paths.',
    user: 'Read the report’s method, variables, sample count, warnings, and limitations. Use domain knowledge as separately labeled background knowledge, and do not read an unresolved endpoint as a directed cause.',
  },
  {
    title: 'A PAG or CPDAG is not a single fully known causal graph',
    why: 'Several causal graphs can be compatible with the observed conditional-independence information. FCI can express endpoint uncertainty in a PAG; PC represents a CPDAG under its assumptions. Background constraints can also affect orientations.',
    effect: 'Some effects may not be identifiable from the returned graph. An unresolved edge is not a confirmed direction, and a rule-oriented edge is not an orientation learned from observations alone.',
    handling: 'CausalTwin preserves endpoint marks, applies PAG-GAC identification before effect estimation, and records background-knowledge provenance where available. It does not fill in unresolved arrows to make a graph look complete.',
    user: 'Inspect edge semantics and provenance. Interpret `UNSUPPORTED` or `INSUFFICIENT_INFORMATION` as limits of the graph or method, not proof that an effect is absent.',
  },
  {
    title: 'Identification and estimation are separate gates',
    why: 'PAG-GAC can identify a total effect only when graph conditions and an adjustment strategy support it. Even an identified effect may fail estimation checks because of support, positivity, regime, data, or estimator limitations.',
    effect: 'A case may be identified but not estimated. Abstention or a skipped estimator is not a zero effect and does not show that no effect exists.',
    handling: 'The estimator checks provenance, selected window, treatment/outcome support, positivity diagnostics, event counts for binary outcomes, and explicit regime/temporal confirmations where required. The current g-computation paths use additive outcome models; model misspecification remains possible, and linear conditional support does not prove nonlinear positivity.',
    user: 'Report identification and estimation statuses separately. Review adjustment sets, diagnostics, assumptions, and reasons before interpreting any observational estimate.',
  },
  {
    title: 'Model-based simulation inherits model error',
    why: 'The generic simulator fits mechanisms from observational rows and propagates values through a graph. A directed acyclic graph with supported endpoints and supported continuous/binary mechanisms is required; unresolved circles, undirected or bidirected edges, cycles, and unsupported types are not silently oriented or coerced.',
    effect: 'Incorrect graph structure, omitted variables, or misspecified mechanisms can produce misleading predictions even when fitting succeeds. Current simulation does not estimate graph or mechanism-parameter uncertainty.',
    handling: 'The provider checks graph structure, uses existing identification and estimator support/regime gates, fits mechanisms for the required graph variables, and abstains when checks or fitting fail. Reported paired simulation spread is not a confidence interval.',
    user: 'Treat output as a conditional model-based what-if, not an executed experiment or guaranteed real-world result. Seek experimental or operational validation before relying on predictions.',
  },
  {
    title: 'Recommendations are limited to supplied candidates',
    why: 'The recommender evaluates only the candidate values supplied by the user, using the same model-based simulation path. Its default cost is absolute numeric distance from baseline, not financial, operational, or safety cost.',
    effect: 'A recommended value is only the lowest-cost feasible supplied candidate under the requested threshold and model. It is not globally optimal, safe, feasible on equipment, or proven effective in a real facility.',
    handling: 'Invalid candidates are rejected; unsupported model simulations abstain; no feasible candidate is reported when none of the successfully evaluated candidates meets the goal. The report states its assumptions and limitations.',
    user: 'Choose candidates and thresholds with qualified domain owners. Treat the ranking as investigation guidance, never as a control instruction.',
  },
  {
    title: 'Regime monitoring is not automatic adaptation',
    why: 'The regime monitor compares explicit windows using configured distributional and correlation diagnostics. A change in monitored statistics does not prove the causal mechanism changed, while no detected change does not prove stationarity.',
    effect: 'Pooling different operating regimes can obscure or distort relationships. A selected row window alone does not establish within-window stability; future regimes may differ from observed ones.',
    handling: 'Discovery records windows and can report supplied boundary information, but does not automatically detect, split, or learn separate causal mechanisms for every regime. Estimation requires explicit confirmations where its safeguards require them.',
    user: 'Choose windows using operational context, compare reports cautiously, and do not extrapolate a relationship to an unobserved future regime.',
  },
  {
    title: 'Generic dataset support is explicit, not universal',
    why: 'The generic workflow relies on a user-declared DatasetSpec. Roles, types, units, discovery eligibility, outcome designation, and intervention eligibility are not inferred from column names.',
    effect: 'A dataset can pass ingestion but still lack suitable variables or evidence for discovery, estimation, or simulation. Current generic discovery supports only specified numeric type/method combinations; event data is not automatically transformed into causal variables.',
    handling: 'Capability assessment distinguishes structural support from causal evidence. Incompatible types, roles, schemas, or graph structures are reported or excluded with reasons; ingestion does not assert identifiability or model accuracy.',
    user: 'Declare semantics from source documentation, preserve units, and use capability results only as a starting structural check.',
  },
  {
    title: 'Persistence is limited to graph snapshots',
    why: 'Graph snapshots are append-only records in local SQLite and retain graph/provenance information. Registered datasets, event streams, reports, models, and investigation state live in the running API process memory.',
    effect: 'After an API restart, stored snapshots remain retrievable, but a new snapshot requires the current dataset and investigation again. Earlier in-memory IDs are not a durable project archive.',
    handling: 'The snapshot store creates its database under the platform’s local application-data directory by default (configurable); immutable records include provenance and failed-window results. The application has no cloud-hosted state service.',
    user: 'Back up the configured SQLite snapshot database if its history matters. Preserve source datasets and specifications separately and retain reproducibility metadata.',
  },
  {
    title: 'Local tools do not control real equipment',
    why: 'FastAPI and the MCP server expose analysis and synthetic simulation operations. The MCP process uses local stdio; there is no hosted CausalTwin MCP endpoint or equipment-control integration.',
    effect: 'A tool call can analyze a registered dataset or run the built-in synthetic simulator, but it cannot carry out a real facility intervention. A client’s own tool confirmation UI is client-specific, not a CausalTwin approval guarantee.',
    handling: 'Simulator-only execution is explicit in the tool and API boundaries. No CausalTwin application-level human-approval workflow is implemented; users must review actions in their client and follow their organization’s operational authorization process.',
    user: 'Never connect these outputs directly to industrial control. Require qualified human review, a validated control system, and site-specific safety procedures for any real-world action.',
  },
];

export default function LimitationsSection() {
  return <section id="limitations" className="documentation-section limitations-documentation" aria-labelledby="limitations-title">
    <SectionHeader number="REFERENCE" title="Limitations and Known Constraints" intro="CausalTwin is a local research prototype for structured investigation. Its checks can identify some unsupported cases, but passing a check does not establish that a causal conclusion is correct or applicable to a real facility." />
    <nav className="workflow-toc limitations-toc" aria-label="Limitations section contents"><b>ON THIS PAGE</b>{[['lim-data','Data and discovery'],['lim-estimation','Identification and estimation'],['lim-models','Simulation and recommendations'],['lim-time','Time and regimes'],['lim-operations','Data scope and operations'],['lim-claims','Claims to avoid']].map(([id,label],i)=><a href={`#${id}`} key={id}><span>{String(i+1).padStart(2,'0')}</span>{label}</a>)}</nav>
    <div className="limitations-crosslinks"><a href="#core-concepts">Core Concepts</a><a href="#architecture">Architecture</a><a href="#factory-demonstration">Factory Demonstration</a><a href="#generic-dataset-workflow">Generic Dataset Workflow</a><a href="#mcp-integration">MCP Integration</a></div>

    <section id="lim-data" className="limitation-group"><div className="limitation-group-heading"><Database size={15}/><h3>Data and causal discovery</h3></div>{limitations.slice(0,4).map(item=><LimitationRow key={item.title} item={item}/>)}</section>
    <section id="lim-estimation" className="limitation-group"><div className="limitation-group-heading"><GitBranch size={15}/><h3>Identification and estimation</h3></div>{limitations.slice(4,5).map(item=><LimitationRow key={item.title} item={item}/>)}</section>
    <section id="lim-models" className="limitation-group"><div className="limitation-group-heading"><ShieldCheck size={15}/><h3>Simulation and recommendations</h3></div>{limitations.slice(5,7).map(item=><LimitationRow key={item.title} item={item}/>)}</section>
    <section id="lim-time" className="limitation-group"><div className="limitation-group-heading"><Timer size={15}/><h3>Time and changing conditions</h3></div>{limitations.slice(7,8).map(item=><LimitationRow key={item.title} item={item}/>)}</section>
    <section id="lim-operations" className="limitation-group"><div className="limitation-group-heading"><CircleAlert size={15}/><h3>Dataset scope and operations</h3></div>{limitations.slice(8).map(item=><LimitationRow key={item.title} item={item}/>)}</section>

    <aside id="lim-claims" className="limitations-do-not-claim"><b>What CausalTwin should not be used to claim</b><ul><li>That an observational association proves a cause or that the discovered graph is the true physical system.</li><li>That an identified effect has necessarily been estimated, or that an abstention means the effect is zero.</li><li>That model-based predictions or candidate rankings establish safe, globally optimal, or real-world intervention outcomes.</li><li>That synthetic factory results demonstrate industrial accuracy, or that the software controls or authorizes real equipment.</li></ul></aside>
  </section>;
}
