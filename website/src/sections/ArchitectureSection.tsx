import { ArrowDown, ArrowRight, Database, FileCode2, Globe2, HardDrive, Network, Terminal } from 'lucide-react';
import { InfoCallout, SectionHeader } from '../components/Documentation';

const components = [
  { name: 'Product web app', detail: 'React + TypeScript in frontend/; browser UI for the factory and generic dataset workflows.', icon: Globe2 },
  { name: 'FastAPI application', detail: 'api/server.py exposes HTTP routes, validates requests, invokes Python components, and serializes reports.', icon: Network },
  { name: 'Causal engine', detail: 'src/causaltwin contains ingestion, monitoring, discovery, graph, identification, estimation, and simulation modules.', icon: FileCode2 },
  { name: 'Local snapshot store', detail: 'SQLite stores immutable graph snapshots and failed-window records; datasets and most reports remain process-local.', icon: HardDrive },
];

function ArchitectureMap() {
  return <figure className="system-figure">
    <figcaption><span>RUNTIME BOUNDARIES</span><a href="#how-it-works">See workflow details <ArrowRight size={13} /></a></figcaption>
    <div className="system-map" aria-label="The product web app sends HTTP requests to FastAPI. FastAPI calls Python causal and simulation components and stores graph snapshots in SQLite. MCP clients launch a separate local stdio server process that uses the Python investigation components and its own session registry.">
      <div className="system-lane">
        <div className="system-node user-node"><small>USER</small><b>Browser</b><span>Local interface</span></div>
        <ArrowRight className="system-arrow" aria-hidden="true" />
        <div className="system-node"><small>PRODUCT UI · frontend/</small><b>React + TypeScript</b><span>Built with Vite; API calls over HTTP</span></div>
        <ArrowRight className="system-arrow" aria-hidden="true" />
        <div className="system-node api-system-node"><small>HTTP BOUNDARY · api/</small><b>FastAPI</b><span>Validation, route orchestration, JSON reports</span></div>
        <ArrowRight className="system-arrow" aria-hidden="true" />
        <div className="system-node engine-system-node"><small>PYTHON PACKAGE · src/causaltwin/</small><b>Investigation components</b><span>Discovery · PAG-GAC · estimation · providers</span></div>
      </div>
      <div className="system-branches">
        <div className="system-branch"><ArrowDown aria-hidden="true" /><div className="system-node"><small>PERSISTENT LOCAL DATA</small><b><Database size={14} /> SQLite snapshots</b><span>Graph history survives process restart</span></div></div>
        <div className="system-branch"><ArrowDown aria-hidden="true" /><div className="system-node"><small>FACTORY-SPECIFIC PATH</small><b>Synthetic simulator</b><span>Runs controlled simulator scenarios and reports measured outputs</span></div></div>
      </div>
      <div className="mcp-lane">
        <div className="mcp-client"><Terminal size={15} /><span><small>SEPARATE LOCAL PROCESS</small><b>MCP client → stdio server</b></span></div>
        <ArrowRight className="system-arrow" aria-hidden="true" />
        <div className="system-node mcp-system-node"><small>src/causaltwin/mcp/server.py</small><b>FastMCP server</b><span>Tool calls use Python components; each server has a session registry</span></div>
        <span className="mcp-boundary-note">No HTTP hop through FastAPI is required.</span>
      </div>
      <div className="site-boundary"><b>This documentation website is separate.</b> <code>website/</code> builds to <code>website/dist</code> and has no backend connection.</div>
    </div>
    <p className="figure-caption">The arrows show code/process boundaries, not causal relationships between telemetry variables.</p>
  </figure>;
}

function DataFlow() {
  return <figure className="system-figure dataflow-figure">
    <figcaption><span>DATA AND REPORT FLOW</span><a href="#core-concepts">Review graph and effect concepts <ArrowRight size={13} /></a></figcaption>
    <div className="dataflow-map" aria-label="Measurements are validated and registered, then selected rows and declared variables go through discovery and a graph report. Effect analysis identifies before estimating. Generic model-based simulation requires a supported directed acyclic graph. Event records remain separate and can be aligned by timestamp. Graph snapshots are stored in SQLite.">
      <div className="flow-inputs">
        <div className="flow-source"><b>Measurements</b><span>CSV + explicit DatasetSpec, or factory demo</span></div>
        <div className="flow-source event-source"><b>Events</b><span>Separate CSV + event schema</span></div>
      </div>
      <div className="flow-middle">
        <div className="flow-track"><ArrowRight aria-hidden="true" /><div><b>Validate and register</b><span>Schema, values, dataset fingerprint; selected analysis window</span></div><ArrowRight aria-hidden="true" /><div><b>Discover graph</b><span>FCI/KCI → PAG, or PC/Fisher-Z → CPDAG; endpoint marks retained</span></div><ArrowRight aria-hidden="true" /><div><b>Investigation report</b><span>Variables, method, assumptions, warnings, provenance, graph</span></div></div>
        <div className="flow-track downstream-track"><ArrowRight aria-hidden="true" /><div><b>Identify → estimate</b><span>PAG-GAC first; estimator only when eligible</span></div><ArrowRight aria-hidden="true" /><div><b>Generic what-if</b><span>Supported fitted-DAG provider only; may abstain</span></div><ArrowRight aria-hidden="true" /><div><b>Recommend</b><span>Ranks only user-supplied candidates and stated goal</span></div></div>
      </div>
      <div className="flow-side-branches">
        <div><ArrowDown aria-hidden="true" /><span><b>Event alignment</b>Timestamp windows and event counts; does not add causal edges or discovery variables.</span></div>
        <div><ArrowDown aria-hidden="true" /><span><b>Graph snapshots</b>Immutable reports and failures stored in local SQLite; comparisons require compatible provenance.</span></div>
        <div><ArrowDown aria-hidden="true" /><span><b>Factory intervention</b>Separate simulator execution reports measured synthetic outcomes, not real-world effects.</span></div>
      </div>
    </div>
    <p className="figure-caption">Events, observational estimates, fitted-model predictions, and simulator measurements remain distinct evidence paths.</p>
  </figure>;
}

export default function ArchitectureSection() {
  return <section id="architecture" className="content-section documentation-section architecture-documentation" aria-labelledby="architecture-title">
    <SectionHeader number="04 — SYSTEM ARCHITECTURE" title="One local project, two client interfaces." intro="The product browser app and MCP server are separate entry points into Python functionality. FastAPI is the browser app's HTTP boundary; the local MCP client launches a stdio process. Neither path turns graph discovery into an executed intervention." />
    <nav className="workflow-toc architecture-toc" aria-label="Architecture page contents"><b>ON THIS PAGE</b><a href="#architecture-boundaries"><span>01</span>Components and boundaries</a><a href="#architecture-data-flow"><span>02</span>Data flow</a><a href="#architecture-runtime"><span>03</span>Runtime and persistence</a></nav>
    <div id="architecture-boundaries" className="architecture-component-grid">
      {components.map(({ name, detail, icon: Icon }) => <article key={name}><Icon size={16} aria-hidden="true" /><h3>{name}</h3><p>{detail}</p></article>)}
    </div>
    <ArchitectureMap />
    <div id="architecture-data-flow"><DataFlow /></div>
    <div id="architecture-runtime" className="architecture-runtime-grid">
      <article><h3>Responsibilities and interfaces</h3><ul>
        <li><b>Frontend:</b> presents workflows and sends requests to the documented <code>/api/…</code> routes. Vite serves development assets; the product's production build is <code>frontend/dist</code>.</li>
        <li><b>FastAPI:</b> validates HTTP payloads and upload limits, accesses the process-local session registry, invokes analysis/providers, and returns structured JSON. The routes are implemented in <code>api/server.py</code>.</li>
        <li><b>Python package:</b> holds shared discovery, graph, identification, estimation, monitoring, ingestion, and provider code under <code>src/causaltwin</code>.</li>
        <li><b>MCP:</b> is launched by an MCP client as another process using stdio. Its server owns a session registry and calls Python functionality directly; it does not proxy through the FastAPI HTTP app.</li>
      </ul></article>
      <article><h3>What persists—and what does not</h3><p>Registered datasets, event streams, investigation artifacts, and most session lineage are held in process memory. Graph snapshot records are the exception: an append-only SQLite store retains their graph data and provenance across API restarts. A new snapshot still needs a currently registered dataset and investigation.</p><p>The website in <code>website/</code> is a third, independent build. It is documentation only and does not call the API.</p></article>
    </div>
    <InfoCallout label="Implementation boundary" tone="caution"><p>The generic model-based provider fits supported mechanisms from observational rows and requires a fully directed acyclic graph for its modeled variables. The factory simulator instead executes its own synthetic equations. These are separate providers and evidence sources; neither is a general-purpose simulator for arbitrary uploaded domains.</p></InfoCallout>
    <p className="architecture-crosslink">For the ordered workflow, see <a href="#how-it-works">How It Works</a>. For PAGs, CPDAGs, SCMs, and identification, see <a href="#core-concepts">Core Concepts</a>.</p>
  </section>;
}
