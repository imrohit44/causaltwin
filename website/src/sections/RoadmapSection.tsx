import { ArrowRight, Compass, Layers3, Wrench } from 'lucide-react';
import { SectionHeader } from '../components/Documentation';

type Item = { title: string; summary: string; why: string; links?: [string, string][] };

const current: Item[] = [
  { title: 'Declared datasets and separate event streams', summary: 'Specification-driven measurement CSV ingestion, variable roles and eligibility, schema/type validation, separate event ingestion, and explicit timestamp-window alignment.', why: 'Schema checks establish structural suitability only; they do not establish that the data supports causal conclusions.', links: [['Generic Dataset Workflow', '#generic-dataset-workflow']] },
  { title: 'Two constrained discovery paths', summary: 'FCI/KCI and PC/Fisher-Z discovery with explicit compatible configurations, row windows, sample limits, and reported assumptions.', why: 'The output depends on data support and algorithm assumptions; it is not a guarantee of the true causal graph.', links: [['How It Works', '#how-it-works'], ['Core Concepts', '#core-concepts']] },
  { title: 'Uncertainty-preserving graphs', summary: 'PAG/CPDAG endpoint marks are retained for inspection; background knowledge is configured separately from observational orientation.', why: 'Undirected and unresolved endpoints remain unresolved rather than being converted to arrows.', links: [['Core Concepts', '#core-concepts']] },
  { title: 'Guarded observational effect analysis', summary: 'PAG-GAC total-effect identification precedes conservative estimation. Reports separate identification, estimation, diagnostics, and abstention.', why: 'An identified effect may still fail later estimation gates; abstention is preserved as an outcome.', links: [['How It Works', '#how-it-works']] },
  { title: 'Generic what-if simulation and constrained candidates', summary: 'For supported graphs and mechanisms, a fitted-DAG provider compares model-based outcomes. A recommender evaluates user-supplied candidates under a stated outcome goal and numeric-distance cost.', why: 'These are observationally fitted model results, not executed interventions, operational costs, uncertainty intervals, or real-world guarantees.', links: [['Generic Dataset Workflow', '#generic-dataset-workflow'], ['Limitations', '#limitations']] },
  { title: 'Factory demonstration and local interfaces', summary: 'A seeded synthetic factory simulator, four-page interactive application, FastAPI endpoints, and a separate stdio MCP server with nine tools, one graph resource template, and one prompt.', why: 'The simulator illustrates the workflow; it does not validate industrial performance. The generic dataset APIs and MCP tool surface are distinct.', links: [['Factory Demonstration', '#factory-demonstration'], ['MCP Integration', '#mcp-integration']] },
  { title: 'Append-only graph history', summary: 'Explicit-window graph snapshots and failed-window records are stored in local SQLite with provenance and comparison support.', why: 'Snapshots persist across restarts; active datasets and investigation artifacts remain process-local and must be registered again to create new snapshots.', links: [['Architecture', '#architecture'], ['Limitations', '#limitations']] },
];

const proposed: Item[] = [
  { title: 'Broader uncertainty diagnostics', summary: 'Evaluate clearer reporting of discovery stability, model sensitivity, and uncertainty around effects and predictions.', why: 'Current simulation does not estimate graph or mechanism-parameter uncertainty, and a single discovered graph can conceal sampling sensitivity.', links: [['Core Concepts', '#core-concepts']] },
  { title: 'Stronger data and temporal diagnostics', summary: 'Improve diagnostics for timestamp quality, gaps, measurement reliability, and within-window regime consistency.', why: 'Validation currently catches defined structural/value problems, while event alignment and regime comparison cannot establish correct clocks or stable causal mechanisms.', links: [['Generic Dataset Workflow', '#generic-dataset-workflow']] },
  { title: 'More durable investigation provenance', summary: 'Consider persistence for dataset registrations and linked investigation artifacts, with explicit retention and privacy controls.', why: 'Only graph snapshots are durable today; other registered state is cleared when its API or MCP process stops.', links: [['Architecture', '#architecture']] },
  { title: 'Richer snapshot review and reproducibility', summary: 'Improve investigation history, snapshot comparison diagnostics, and reproducible export of configuration and provenance.', why: 'Comparisons describe graph-representation changes; they do not establish that a causal mechanism changed.', links: [['How It Works', '#how-it-works']] },
  { title: 'More representative examples and regression evidence', summary: 'Add documented example specifications and targeted tests for validation boundaries, unsupported paths, and evidence interpretation.', why: 'Examples and reproducible tests can make constraints visible without implying that synthetic fixture success proves real-world validity.', links: [['Generic Dataset Workflow', '#generic-dataset-workflow']] },
];

const exploratory: Item[] = [
  { title: 'Temporal causal methods', summary: 'Evaluate methods that explicitly model temporal dependence and changing relationships.', why: 'Current discovery runs on selected rows with a uniform subsampling option; temporal ordering alone is not used to establish directions.' },
  { title: 'Additional identification approaches', summary: 'Assess whether other formal identification methods are justified for well-defined use cases.', why: 'Current effect identification uses PAG-GAC for supported total effects; broader methods would require separate assumptions and validation.' },
  { title: 'External dataset evaluation', summary: 'Evaluate carefully documented datasets with defensible variable semantics and permitted access.', why: 'External telemetry may lack intervention evidence, causal ground truth, or variables compatible with current methods; mappings must not be fabricated.' },
  { title: 'Human-authorized operational integration', summary: 'Consider only after independent engineering, security, safety, and site-specific review.', why: 'CausalTwin currently analyzes local data and runs simulations; it has no equipment-control interface or application-level approval workflow.' },
];

function Status({ kind }: { kind: 'Implemented' | 'Planned' | 'Exploratory' }) {
  return <span className={`roadmap-status roadmap-${kind.toLowerCase()}`}>{kind}</span>;
}

function CapabilityList({ items, status }: { items: Item[]; status: 'Implemented' | 'Planned' | 'Exploratory' }) {
  return <div className="roadmap-list">{items.map(item => <article className="roadmap-item" key={item.title}>
    <div className="roadmap-item-heading"><h4>{item.title}</h4><Status kind={status}/></div>
    <p>{item.summary}</p><p className="roadmap-why"><b>Why it matters</b>{item.why}</p>
    {item.links && <nav className="roadmap-links" aria-label={`${item.title} documentation`}>{item.links.map(([label,href])=><a key={href} href={href}>{label}<ArrowRight size={11}/></a>)}</nav>}
  </article>)}</div>;
}

export default function RoadmapSection() {
  return <section id="roadmap" className="documentation-section roadmap-documentation" aria-labelledby="roadmap-title">
    <SectionHeader number="REFERENCE" title="Roadmap" intro="A capability-based view of what is implemented and what could be improved. Proposed and exploratory items are directions for evaluation, not delivery commitments or scheduled work." />
    <nav className="workflow-toc roadmap-toc" aria-label="Roadmap section contents"><b>ON THIS PAGE</b>{[['roadmap-current','Implemented capabilities'],['roadmap-planned','Proposed improvements'],['roadmap-exploratory','Exploratory directions'],['roadmap-dependencies','Priorities and dependencies']].map(([id,label],i)=><a href={`#${id}`} key={id}><span>{String(i+1).padStart(2,'0')}</span>{label}</a>)}</nav>

    <section id="roadmap-current" className="roadmap-group"><div className="roadmap-group-heading"><Layers3 size={15}/><div><span>AVAILABLE IN THE CURRENT PROJECT</span><h3>Implemented capabilities</h3></div></div><p className="roadmap-group-intro">These capabilities are integrated in the current code paths. Their limits and prerequisites still apply.</p><CapabilityList items={current} status="Implemented"/></section>
    <section id="roadmap-planned" className="roadmap-group"><div className="roadmap-group-heading"><Wrench size={15}/><div><span>PROPOSED WORK</span><h3>Near-term improvements</h3></div></div><p className="roadmap-group-intro">Candidates suggested by current constraints. They are not represented as completed or scheduled features.</p><CapabilityList items={proposed} status="Planned"/></section>
    <section id="roadmap-exploratory" className="roadmap-group"><div className="roadmap-group-heading"><Compass size={15}/><div><span>SUBJECT TO RESEARCH AND REVIEW</span><h3>Longer-term directions</h3></div></div><p className="roadmap-group-intro">These directions require evidence that the methods, data, and safeguards are suitable before implementation is considered.</p><CapabilityList items={exploratory} status="Exploratory"/></section>

    <section id="roadmap-dependencies" className="roadmap-dependencies"><h3>Why improvements have dependencies</h3><ol><li><b>Data quality and semantics first.</b> Stronger validation and representative datasets make downstream discovery and model checks more meaningful.</li><li><b>Then expose uncertainty and sensitivity.</b> Users need to see where graphs and estimates depend on sampling, assumptions, or support before relying on predictions.</li><li><b>Then improve continuity and provenance.</b> Persistent linked investigations and clearer temporal comparisons depend on stable data identity and reproducible inputs.</li><li><b>Operational integrations require a separate safety case.</b> Simulator-only evidence cannot justify control access; any such direction would need site-specific validation, authorization, monitoring, and independent safety review.</li></ol></section>
    <aside className="roadmap-note"><b>Scope principle</b><p>New methods should be evaluated against explicit assumptions and reproducible evidence. More directed edges, more successful estimates, or more candidate recommendations are not quality goals by themselves.</p></aside>
  </section>;
}
