import { useState } from 'react';
import {
  ArrowDownRight,
  ArrowRight,
  BookOpen,
  Boxes,
  GitBranch,
  Menu,
  X,
} from 'lucide-react';
import ProblemSection from './sections/ProblemSection';
import HowItWorksSection from './sections/HowItWorksSection';
import CoreConceptsSection from './sections/CoreConceptsSection';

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

        <ProblemSection />
        <HowItWorksSection />

        <section id="architecture" className="content-section architecture-section" aria-labelledby="architecture-title">
          <div className="section-heading"><span className="section-number">04 — SYSTEM MAP</span><h2 id="architecture-title">A local stack with distinct evidence paths.</h2></div>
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

        <CoreConceptsSection />
        {sections.slice(5).map(([id, title]) => <PlaceholderSection key={id} id={id} title={title} />)}

        <footer className="site-footer"><Brand /><p>Technical guide for an evidence-led research prototype.</p><a href="#overview">Back to top ↑</a></footer>
      </main>
    </div>
  </div>;
}
