import { useState } from 'react';
import {
  Activity,
  ArrowDownRight,
  ArrowRight,
  BookOpen,
  Boxes,
  Check,
  CircleDot,
  Database,
  GitBranch,
  Menu,
  Network,
  ShieldCheck,
  Waypoints,
  X,
} from 'lucide-react';

const sections = [
  ['overview', 'Overview'],
  ['problem', 'Problem'],
  ['how-it-works', 'How It Works'],
  ['core-concepts', 'Core Concepts'],
  ['architecture', 'Architecture'],
  ['technology-choices', 'Technology Choices'],
  ['factory-demonstration', 'Factory Demonstration'],
  ['generic-dataset-workflow', 'Generic Dataset Workflow'],
  ['mcp-integration', 'MCP Integration'],
  ['limitations', 'Limitations'],
  ['roadmap', 'Roadmap'],
  ['getting-started', 'Getting Started'],
] as const;

const workflow = [
  { icon: Database, title: 'Ingest', text: 'Load telemetry measurements and, when specified, separate timestamped event records.' },
  { icon: Network, title: 'Discover', text: 'Run a supported discovery method and preserve directed, undirected, and unresolved graph marks.' },
  { icon: ShieldCheck, title: 'Identify and estimate', text: 'Check whether the graph supports an effect query before attempting a guarded observational estimate.' },
  { icon: Activity, title: 'Simulate', text: 'Compare supported model-based what-if scenarios or execute the factory simulator’s measured interventions.' },
  { icon: Check, title: 'Constrain recommendations', text: 'Rank explicitly supplied candidates against an outcome goal under a stated numeric distance cost.' },
];

function Brand() {
  return <a className="brand" href="#overview" aria-label="CausalTwin project guide home">
    <span className="brand-mark" aria-hidden="true"><GitBranch size={18} strokeWidth={1.8} /></span>
    <span>Causal<span className="brand-accent">Twin</span><small>PROJECT GUIDE</small></span>
  </a>;
}

function PlaceholderSection({ id, title }: { id: string; title: string }) {
  return <section id={id} className="future-section" aria-labelledby={`${id}-title`}>
    <div className="section-heading"><span className="section-number">REFERENCE</span><h2 id={`${id}-title`}>{title}</h2></div>
  </section>;
}

export default function App() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const closeMenu = () => setMobileOpen(false);

  return <div className="site-shell">
    <header className="topbar">
      <Brand />
      <span className="topbar-note">Local-first causal investigation</span>
      <button className="menu-toggle" type="button" aria-label={mobileOpen ? 'Close navigation' : 'Open navigation'} aria-expanded={mobileOpen} onClick={() => setMobileOpen(value => !value)}>
        {mobileOpen ? <X size={19} /> : <Menu size={19} />}
      </button>
    </header>

    <div className="page-grid">
      <aside className={`sidebar ${mobileOpen ? 'sidebar-open' : ''}`} aria-label="Project guide sections">
        <div className="sidebar-heading"><BookOpen size={15} /><span>IN THIS GUIDE</span></div>
        <nav>
          {sections.map(([id, title], index) => <a key={id} href={`#${id}`} className={index === 0 ? 'current' : ''} onClick={closeMenu}>
            <span className="nav-index">{String(index + 1).padStart(2, '0')}</span>{title}
          </a>)}
        </nav>
        <div className="sidebar-foot"><span className="status-dot" /> Independent project website</div>
      </aside>

      <main id="overview" className="main-content">
        <div className="breadcrumbs"><span>CAUSALTWIN</span><ArrowRight size={13} /><span>PROJECT GUIDE</span></div>
        <section className="hero" aria-labelledby="hero-title">
          <div className="eyebrow"><span className="eyebrow-rule" /> ENGINEERING PROJECT OVERVIEW</div>
          <h1 id="hero-title">Investigate failure<br /><em>with causal evidence.</em></h1>
          <div className="hero-copy">
            <p>CausalTwin is a local-first tool for examining industrial telemetry, discovering possible causal structure, and testing what-if questions without confusing observed patterns with intervention evidence.</p>
            <p className="hero-caveat">A research prototype. Not validated on real industrial equipment.</p>
          </div>
          <a className="text-link" href="#how-it-works">Explore the workflow <ArrowDownRight size={15} /></a>
          <div className="hero-index" aria-hidden="true"><span>CT</span><span>01 / GUIDE</span></div>
        </section>

        <section id="problem" className="content-section problem-section" aria-labelledby="problem-title">
          <div className="section-heading"><span className="section-number">01 — CONTEXT</span><h2 id="problem-title">A pattern is a starting point, not an explanation.</h2></div>
          <div className="problem-grid">
            <p className="lead">Industrial sensors often move together. When operating conditions change, a familiar relationship can shift—and unmeasured factors may influence both readings.</p>
            <div className="distinction">
              <div className="distinction-row"><span className="distinction-mark correlation"><CircleDot size={16} /></span><div><b>Observed association</b><p>Variables move together in the recorded data. That alone does not establish which variable caused a failure.</p></div></div>
              <div className="distinction-divider"><span>KEEP EVIDENCE SEPARATE</span></div>
              <div className="distinction-row"><span className="distinction-mark intervention"><Waypoints size={16} /></span><div><b>Intervention evidence</b><p>A controlled simulator change measures an outcome under that simulator. It is distinct from observational discovery and is not a real-world guarantee.</p></div></div>
            </div>
          </div>
        </section>

        <section id="how-it-works" className="content-section workflow-section" aria-labelledby="workflow-title">
          <div className="section-heading"><span className="section-number">02 — WORKFLOW</span><h2 id="workflow-title">From telemetry to a bounded what-if.</h2></div>
          <p className="section-intro">The application keeps each step explicit. Later stages depend on what the earlier evidence can support.</p>
          <ol className="workflow-list">{workflow.map(({ icon: Icon, title, text }, index) => <li key={title}>
            <span className="workflow-index">0{index + 1}</span><span className="workflow-icon"><Icon size={17} strokeWidth={1.7} /></span>
            <div><h3>{title}</h3><p>{text}</p></div><ArrowRight className="workflow-arrow" size={16} />
          </li>)}</ol>
        </section>

        <section id="architecture" className="content-section architecture-section" aria-labelledby="architecture-title">
          <div className="section-heading"><span className="section-number">03 — SYSTEM MAP</span><h2 id="architecture-title">A local stack with distinct evidence paths.</h2></div>
          <p className="section-intro">The web application, HTTP API, causal engine, simulator, and MCP server are separate interfaces around a local Python project.</p>
          <div className="architecture-map" role="img" aria-label="Architecture overview: React web application and MCP stdio client connect to FastAPI and MCP server interfaces; the Python engine provides monitoring, discovery, identification and estimation; the synthetic factory simulator provides measured interventions.">
            <div className="arch-column">
              <div className="arch-node interface-node"><span>01 / INTERFACE</span><b>React + TypeScript</b><small>Local browser application</small></div>
              <div className="arch-node interface-node"><span>02 / TOOLING</span><b>MCP over stdio</b><small>Local client process</small></div>
            </div>
            <div className="arch-connectors"><span /><span /></div>
            <div className="arch-column">
              <div className="arch-node api-node"><span>03 / API</span><b>FastAPI</b><small>HTTP routes and reports</small></div>
              <div className="arch-node api-node"><span>04 / SERVICE</span><b>MCP server</b><small>Tools, resource, prompt</small></div>
            </div>
            <div className="arch-connectors"><span /><span /></div>
            <div className="arch-column">
              <div className="arch-node engine-node"><span>05 / ENGINE</span><b>Python causal components</b><small>Monitoring · discovery · identification · estimation</small></div>
              <div className="arch-node simulator-node"><span>06 / SYNTHETIC EVIDENCE</span><b>Factory simulator</b><small>Measured simulator outcomes</small></div>
            </div>
          </div>
          <div className="architecture-note"><Boxes size={16} /><p>Generic dataset routes support schema-driven ingestion, graph discovery, guarded observational effect analysis, model-based simulation/recommendation, event alignment, and graph snapshot history. Event records remain separate from discovery variables.</p></div>
        </section>

        <section id="core-concepts" className="future-section" aria-labelledby="core-concepts-title"><div className="section-heading"><span className="section-number">REFERENCE</span><h2 id="core-concepts-title">Core Concepts</h2></div></section>
        {sections.slice(5).map(([id, title]) => <PlaceholderSection key={id} id={id} title={title} />)}

        <footer className="site-footer"><Brand /><p>Technical guide for an evidence-led research prototype.</p><a href="#overview">Back to top ↑</a></footer>
      </main>
    </div>
  </div>;
}
