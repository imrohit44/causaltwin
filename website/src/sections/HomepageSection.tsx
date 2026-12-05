import {
  ArrowRight,
  ArrowUpRight,
  Activity,
  BookOpen,
  Boxes,
  Database,
  GitBranch,
  Network,
  ShieldCheck,
  Workflow,
} from 'lucide-react';

const guideLinks = [
  ['Getting started', 'Install the project and run a first local investigation.', '#getting-started', BookOpen],
  ['Core concepts', 'Understand observations, graphs, identification, and effects.', '#core-concepts', GitBranch],
  ['Architecture', 'See how the browser, API, engine, MCP process, and storage fit together.', '#architecture', Boxes],
  ['Working with data', 'Describe datasets, validate measurements, and align separate event streams.', '#generic-dataset-workflow', Database],
  ['Causal discovery', 'Learn what PC and FCI return and how to read graph endpoints.', '#workflow-discovery', Network],
  ['Investigation workflow', 'Follow an investigation from selected data to guarded analysis.', '#how-it-works', Workflow],
  ['Intervention analysis', 'Compare supported simulations and constrained candidates.', '#workflow-simulation', Activity],
  ['MCP integration', 'Connect compatible local clients to the stdio server.', '#mcp-integration', Boxes],
  ['API reference', 'Browse HTTP endpoints and request examples.', '#api-reference', Network],
  ['Configuration', 'Find runtime, startup, and persistence settings.', '#start-troubleshoot', Database],
  ['Limitations', 'Review assumptions, abstentions, and safety boundaries.', '#limitations', ShieldCheck],
] as const;

export default function HomepageSection() {
  return <section id="overview" className="home-overview" aria-labelledby="home-title">
    <div className="home-hero">
      <div className="home-hero-copy">
        <span className="home-eyebrow"><i/> CAUSAL INVESTIGATION FOR INDUSTRIAL SYSTEMS</span>
        <h1 id="home-title">Understand why your<br/>system is <em>failing.</em></h1>
        <p>CausalTwin is an open-source causal investigation tool. Explore possible causes, inspect causal relationships, and investigate supported what-if scenarios with synthetic or user-supplied telemetry.</p>
        <div className="home-hero-actions">
          <a className="home-button primary" href="#getting-started">Get started <ArrowRight size={15}/></a>
          <a className="home-button secondary" href="#architecture">Explore the architecture <ArrowRight size={15}/></a>
          <a className="home-github" href="https://github.com/imrohit44/causaltwin" target="_blank" rel="noopener noreferrer">View on GitHub <ArrowUpRight size={14}/></a>
        </div>
        <p className="home-hero-caveat"><ShieldCheck size={14}/> Investigates evidence. It does not control industrial equipment.</p>
      </div>
      <WorkflowVisual/>
    </div>

    <div className="home-story-row">
      <div><span className="home-eyebrow">WHY CAUSALTWIN?</span><h2>When several signals change,<br/>the first alarm may be a symptom.</h2></div>
      <div className="home-story-copy"><p>A machine starts failing. Temperature rises, vibration changes, and pressure drops. Those readings may be related, but watching them move together does not reveal which one is driving the failure.</p><p>CausalTwin helps engineers examine possible relationships and check what the available evidence supports. The result may be a useful graph, a guarded estimate, or an explicit statement that the system cannot answer yet.</p><a href="#problem">Why correlation is not enough <ArrowRight size={13}/></a></div>
    </div>

    <div className="home-workflow" aria-labelledby="home-workflow-title">
      <div className="home-subheading"><span className="home-eyebrow">FROM DATA TO A BETTER QUESTION</span><h2 id="home-workflow-title">How the investigation flows</h2></div>
      <div className="home-flow-list">
        {[
          ['01', 'Ingest telemetry and event data', 'Measurements and timestamped events use separate, explicit schemas.'],
          ['02', 'Discover possible relationships', 'Constraint-based methods explore graph structures compatible with the selected observations.'],
          ['03', 'Inspect the causal graph', 'Directed, undirected, and unresolved endpoint marks remain distinct.'],
          ['04', 'Check and estimate effects', 'Identification runs before estimation; support checks may stop the request.'],
          ['05', 'Explore possible changes', 'Use a fitted model where supported or run a controlled experiment in the factory simulator.'],
          ['06', 'Compare investigation windows', 'Immutable graph snapshots preserve provenance and report representation changes.'],
        ].map(([number, title, description]) => <article key={number}><span>{number}</span><div><b>{title}</b><p>{description}</p></div></article>)}
      </div>
      <a className="home-section-link" href="#how-it-works">Read the complete workflow <ArrowRight size={14}/></a>
    </div>

    <div className="home-guide" aria-labelledby="home-guide-title">
      <div className="home-subheading"><span className="home-eyebrow">EXPLORE THE GUIDE</span><h2 id="home-guide-title">Start with the story. Go deeper when you need to.</h2><p>Short introductions lead into detailed implementation notes, examples, and limitations.</p></div>
      <div className="home-guide-grid">{guideLinks.map(([title, description, href, Icon]) => <a className="home-guide-link" href={href} key={title}><span><Icon size={17}/></span><div><b>{title}</b><p>{description}</p></div><ArrowRight className="guide-arrow" size={14}/></a>)}</div>
    </div>

    <div className="home-developer-row"><div><span className="home-eyebrow">BUILT TO BE INSPECTED</span><h2>A working local-first project,<br/>with its boundaries in view.</h2></div><div><p>The product combines a Python causal engine and FastAPI application with a React + TypeScript interface. A separate MCP stdio process exposes its own local tool workflow; graph snapshots are stored in SQLite.</p><p>The factory is synthetic. Generic uploads expand the data workflow, but they do not make causal claims valid automatically. Every result still depends on assumptions, support, and the evidence available.</p><a href="#limitations">Read the limitations <ArrowRight size={13}/></a></div></div>
  </section>;
}

function WorkflowVisual() {
  return <figure className="home-workflow-visual">
    <figcaption><span>INVESTIGATION FLOW</span><span>CONCEPTUAL, NOT A RESULT</span></figcaption>
    <div className="home-flow-nodes">
      <div><Activity size={17}/><b>Industrial data</b><small>Measurements + events</small></div><i>→</i>
      <div><Network size={17}/><b>Causal discovery</b><small>Possible dependencies</small></div><i>→</i>
      <div><GitBranch size={17}/><b>Causal graph</b><small>Marks retain uncertainty</small></div><i>→</i>
      <div><Workflow size={17}/><b>Intervention analysis</b><small>Only where supported</small></div>
    </div>
    <p>Each stage answers a different question. A discovered graph is not, by itself, a numerical model or proof of causation.</p>
  </figure>;
}
