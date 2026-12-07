import { useState } from 'react';
import {
  Activity,
  ArrowRight,
  ArrowUpRight,
  Database,
  Factory,
  FlaskConical,
  GitBranch,
  Gauge,
  Menu,
  Network,
  ShieldCheck,
  Thermometer,
  Waves,
  X,
} from 'lucide-react';
import {
  CartesianGrid,
  Line,
  LineChart,
  ResponsiveContainer,
  Tooltip,
  XAxis,
} from 'recharts';

type DemoDataset = {
  dataset_id: string;
  row_count: number;
  preview: Record<string, number>[];
  source: 'builtin_demo' | 'user_uploaded';
};

type Props = {
  dataset: DemoDataset | null;
  busy: boolean;
  error: string;
  onLoadDemo: () => void;
  onExploreDemo: () => void;
  onOpenWorkspace: () => void;
  onOpenInvestigation: () => void;
};

const GITHUB_URL = 'https://github.com/imrohit44/causaltwin';

const features = [
  {
    icon: Network,
    title: 'Explore possible causes',
    text: 'Use causal discovery to examine dependencies between measured variables. The graph can preserve uncertainty when direction is unclear.',
  },
  {
    icon: FlaskConical,
    title: 'Ask what-if questions',
    text: 'Run supported model-based simulations and, for the factory demo, compare measured outcomes from the simulator itself.',
  },
  {
    icon: Activity,
    title: 'Compare operating windows',
    text: 'Review data quality, regime findings, and graph snapshots across selected windows. A change in a graph is not proof of a causal change.',
  },
  {
    icon: GitBranch,
    title: 'See how the answer was reached',
    text: 'Inspect graph marks, identification results, estimates, diagnostics, and reasons the system could not answer.',
  },
];

const workflow = [
  {
    icon: Database,
    number: '01',
    title: 'Bring in the data',
    text: 'Load the factory demonstration or describe a dataset and upload measurements. Event records can be supplied separately.',
    visual: <><span className="flow-file">measurements.csv</span><span className="flow-file muted-file">events.csv</span><span className="flow-merge">→ aligned by time when configured</span></>,
  },
  {
    icon: Network,
    number: '02',
    title: 'Explore relationships',
    text: 'Choose a discovery method and window, then inspect the graph. Some connections may remain undirected or unresolved.',
    visual: <div className="mini-graph" aria-label="Illustrative graph with unresolved endpoints"><i/><i/><i/><span>○</span><span>○</span><b>?</b></div>,
  },
  {
    icon: Gauge,
    number: '03',
    title: 'Check what can be answered',
    text: 'Select a treatment and outcome. Identification and estimation are separate; the system may stop or abstain when support is lacking.',
    visual: <div className="mini-status"><span>Identification</span><b>Check graph support</b><span>Estimation</span><b className="status-muted">Only if eligible</b></div>,
  },
  {
    icon: FlaskConical,
    number: '04',
    title: 'Compare possible changes',
    text: 'Use supported simulations or evaluate explicitly supplied candidate values. Results are model-based or simulator-measured, not equipment commands.',
    visual: <div className="mini-compare"><span>Baseline</span><span>Candidate A</span><span>Candidate B</span><b>Compare outcomes</b></div>,
  },
];

export default function LandingPage({ dataset, busy, error, onLoadDemo, onExploreDemo, onOpenWorkspace, onOpenInvestigation }: Props) {
  const [menuOpen, setMenuOpen] = useState(false);
  const liveDataset = dataset?.source === 'builtin_demo' ? dataset : null;
  const livePreview = liveDataset?.preview ?? null;
  const chartData = (livePreview ?? []).map((row, index) => ({ row: index, ...row }));
  const closeMenu = () => setMenuOpen(false);

  return <div className="landing">
    <a className="skip-link" href="#main-content">Skip to content</a>
    <header className="landing-header">
      <a className="landing-brand" href="#top" onClick={closeMenu} aria-label="CausalTwin home">
        <span className="landing-brand-icon"><Factory size={19}/></span>
        <span>CAUSAL<span>TWIN</span></span>
      </a>
      <button className="landing-menu-toggle" aria-label={menuOpen ? 'Close navigation' : 'Open navigation'} aria-expanded={menuOpen} onClick={() => setMenuOpen(value => !value)}>
        {menuOpen ? <X size={20}/> : <Menu size={20}/>}
      </button>
      <nav className={menuOpen ? 'landing-nav is-open' : 'landing-nav'} aria-label="Main navigation">
        <a href="#problem" onClick={closeMenu}>The problem</a>
        <a href="#capabilities" onClick={closeMenu}>What it does</a>
        <a href="#workflow" onClick={closeMenu}>How it works</a>
        <a href="#demo" onClick={closeMenu}>Demonstration</a>
        <a className="landing-nav-workspace" href="#workspace" onClick={(event) => { event.preventDefault(); closeMenu(); onOpenWorkspace(); }}>Open workspace <ArrowUpRight size={14}/></a>
      </nav>
    </header>

    <main id="main-content">
      <section className="landing-hero" id="top">
        <div className="landing-hero-copy">
          <span className="landing-eyebrow"><i/> CAUSAL INVESTIGATION FOR INDUSTRIAL SYSTEMS</span>
          <h1>Don't just detect what's going wrong.<br/><em>Discover why.</em></h1>
          <p>A machine starts overheating. Vibration increases. Pressure changes. But which signal is driving the failure? CausalTwin helps engineers investigate possible causes, explore interventions, and understand what might happen next.</p>
          <div className="landing-actions">
            <button className="landing-button primary-action" onClick={onExploreDemo} disabled={busy}>{busy ? 'Loading factory demo…' : 'Explore the live demo'} <ArrowRight size={16}/></button>
            <a className="landing-button secondary-action" href="#workflow">See how it works <span>↓</span></a>
          </div>
          <div className="landing-hero-note"><ShieldCheck size={15}/> Investigation and decision support. No control of physical equipment.</div>
        </div>
        <SignalIllustration/>
        <a className="hero-scroll" href="#problem">Scroll to explore <span>↓</span></a>
      </section>

      <section className="landing-section problem-section" id="problem">
        <div className="section-intro">
          <span className="landing-eyebrow">THE INVESTIGATION GAP</span>
          <h2>The problem isn't a lack of data.<br/><em>It's knowing what to do with it.</em></h2>
          <p>Industrial systems record temperature, pressure, vibration, coolant flow, machine load, and events. When a fault appears, several signals may move together. That pattern can point to a place to investigate—but it does not tell you which change would improve the outcome.</p>
          <p>A temperature rise and a failure can be associated without temperature being the direct cause. Treating a symptom as the cause can mean adjusting the wrong part of the process.</p>
        </div>
        <SignalProblemVisual/>
      </section>

      <section className="landing-section capability-section" id="capabilities">
        <div className="section-intro compact-intro">
          <span className="landing-eyebrow">MEET CAUSALTWIN</span>
          <h2>A causal investigation layer<br/>for industrial systems.</h2>
          <p>Start with the signals you can observe. Explore relationships, check what the evidence supports, and keep uncertainty visible along the way.</p>
        </div>
        <div className="capability-list">
          {features.map(({ icon: Icon, title, text }, index) => <article className="capability-row" key={title}>
            <span className="capability-index">0{index + 1}</span><span className="capability-icon"><Icon size={19}/></span>
            <div><h3>{title}</h3><p>{text}</p></div><ArrowRight className="capability-arrow" size={17}/>
          </article>)}
        </div>
      </section>

      <section className="landing-section workflow-section" id="workflow">
        <div className="section-intro compact-intro">
          <span className="landing-eyebrow">FROM READINGS TO INVESTIGATION</span>
          <h2>Four steps. One clearer question.</h2>
          <p>Each stage uses the output of the one before it. An estimate or simulation is only shown when its own checks allow it.</p>
        </div>
        <div className="workflow-grid">
          {workflow.map(({ icon: Icon, number, title, text, visual }) => <article className="workflow-step" key={number}>
            <div className="workflow-top"><span>{number}</span><Icon size={18}/></div>
            <div className="workflow-visual">{visual}</div>
            <h3>{title}</h3><p>{text}</p>
          </article>)}
        </div>
      </section>

      <section className="landing-demo" id="demo">
        <div className="demo-copy">
          <span className="landing-eyebrow">A WORKING FACTORY DEMONSTRATION</span>
          <h2>See the difference between<br/>a signal and a possible cause.</h2>
          <p>The built-in synthetic factory gives you a place to try the workflow. Load its telemetry, investigate a selected window, and compare simulator experiments. The example demonstrates the tool; it does not establish real-world industrial reliability.</p>
          <div className="demo-variable-list"><span><Gauge size={14}/> Machine load</span><span><Waves size={14}/> Coolant flow</span><span><Thermometer size={14}/> Temperature</span><span><Activity size={14}/> Vibration</span><span><Activity size={14}/> Pressure</span><span><Factory size={14}/> Failure events</span></div>
          {liveDataset ? <button className="landing-button primary-action" onClick={onOpenWorkspace}>Open the factory workspace <ArrowRight size={16}/></button> : <button className="landing-button primary-action" disabled={busy} onClick={onLoadDemo}>{busy ? 'Loading real demo data…' : 'Load a live data preview'} <ArrowRight size={16}/></button>}
          {error && <div className="landing-error" role="alert"><p>{error}</p><button type="button" className="landing-error-action" onClick={onOpenInvestigation}>Open Investigation scenario <ArrowRight size={14}/></button></div>}
        </div>
        <div className="demo-screen">
          {liveDataset && livePreview ? <>
            <div className="demo-screen-head"><div><i/> LIVE API DATA</div><span>{liveDataset.dataset_id}</span></div>
            <div className="demo-chart-title"><b>Factory telemetry preview</b><small>First {livePreview.length} rows returned by the demo API</small></div>
            <div className="live-chart"><ResponsiveContainer width="100%" height="100%"><LineChart data={chartData} margin={{ top: 9, right: 8, bottom: 0, left: 0 }}>
              <CartesianGrid stroke="#263942" strokeDasharray="3 5" vertical={false}/><XAxis dataKey="row" tick={{ fill: '#82969a', fontSize: 9 }} axisLine={{ stroke: '#344850' }} tickLine={false}/><Tooltip contentStyle={{ background: '#111d22', border: '1px solid #385057', borderRadius: 4, color: '#e0e9e7', fontSize: 11 }} labelFormatter={value => `Preview row ${Number(value) + 1}`}/>
              <Line type="monotone" dataKey="temperature" name="Temperature" stroke="#82c6b2" strokeWidth={2} dot={false} isAnimationActive={false}/><Line type="monotone" dataKey="machine_load" name="Machine load" stroke="#d0ad75" strokeWidth={1.7} dot={false} isAnimationActive={false}/><Line type="monotone" dataKey="vibration" name="Vibration" stroke="#8d9cce" strokeWidth={1.7} dot={false} isAnimationActive={false}/>
            </LineChart></ResponsiveContainer></div>
            <div className="demo-chart-legend"><span><i className="temp-key"/>Temperature</span><span><i className="load-key"/>Machine load</span><span><i className="vib-key"/>Vibration</span></div>
            <div className="demo-source-note">Synthetic simulator telemetry · {liveDataset.row_count.toLocaleString()} observations · not an investigation result</div>
          </> : <>
            <div className="demo-screen-head"><div><i className="screen-idle"/> DEMO PREVIEW</div><span>AWAITING DATA</span></div>
            <div className="demo-empty-visual"><SignalIllustration compact/></div>
            <p className="demo-empty-caption">The preview loads actual telemetry from the factory demo API. No sample values are drawn before that request succeeds.</p>
          </>}
        </div>
      </section>

      <section className="landing-section difference-section" id="difference">
        <div className="section-intro compact-intro">
          <span className="landing-eyebrow">WHY CAUSALTWIN</span>
          <h2>More than another monitoring dashboard.</h2>
          <p>Monitoring can tell you that readings changed. CausalTwin adds tools for investigating what those patterns may mean and what the available model can support.</p>
        </div>
        <div className="difference-grid">
          <article><span>01 / OBSERVATION</span><h3>Look beyond co-movement</h3><p>Review discovered graph relationships without treating every association as a direct cause.</p></article>
          <article><span>02 / UNCERTAINTY</span><h3>Keep unknowns visible</h3><p>Unresolved graph endpoints, unsupported effects, and abstentions stay part of the result.</p></article>
          <article><span>03 / COMPARISON</span><h3>Explore possible changes</h3><p>Compare model-based scenarios or run controlled changes in the synthetic factory simulator.</p></article>
          <article><span>04 / INTEGRATION</span><h3>Bring tools to local workflows</h3><p>A local MCP stdio server exposes investigation tools to compatible clients. It is separate from the web API.</p></article>
        </div>
      </section>

      <section className="technical-strip" id="technical">
        <div><span className="landing-eyebrow">UNDER THE HOOD</span><h2>Built for careful investigation.</h2></div>
        <p>The implementation includes FCI/KCI and PC/Fisher-Z discovery paths, graph representations that retain uncertain endpoints, PAG-GAC identification, guarded observational estimation, supported model-based simulation, local SQLite graph snapshots, and an MCP server over stdio.</p>
        <button className="text-link" onClick={onOpenWorkspace}>Explore the working application <ArrowRight size={15}/></button>
      </section>

      <section className="landing-boundaries" id="boundaries">
        <div className="boundary-icon"><ShieldCheck size={21}/></div>
        <div><span className="landing-eyebrow">DESIGNED WITH BOUNDARIES</span><h2>Built for investigation.<br/>Not blind automation.</h2></div>
        <div className="boundary-copy"><p>Results depend on data quality, graph assumptions, and the available support. A model-based simulation is not an executed intervention or a guaranteed physical outcome.</p><p>CausalTwin does not control industrial equipment. Engineering judgement and human approval remain essential before any real-world change.</p></div>
      </section>

      <section className="landing-final" id="workspace">
        <span className="landing-eyebrow">CAUSALTWIN · LOCAL-FIRST INVESTIGATION</span>
        <h2>Investigate the cause.<br/><em>Understand the consequences.</em></h2>
        <p>Explore relationships, test possible interventions, and make the next engineering decision with more context.</p>
        <div className="landing-actions"><button className="landing-button primary-action" onClick={onExploreDemo} disabled={busy}>{busy ? 'Loading factory demo…' : 'Explore CausalTwin'} <ArrowRight size={16}/></button><a className="landing-button secondary-action" href={GITHUB_URL} target="_blank" rel="noopener noreferrer">View GitHub repository <ArrowUpRight size={15}/></a></div>
      </section>
    </main>
    <footer className="landing-footer"><a className="landing-brand" href="#top"><span className="landing-brand-icon"><Factory size={17}/></span><span>CAUSAL<span>TWIN</span></span></a><span>Observe carefully. Keep uncertainty visible.</span><a href={GITHUB_URL} target="_blank" rel="noopener noreferrer">GitHub <ArrowUpRight size={13}/></a></footer>
  </div>;
}

function SignalIllustration({ compact = false }: { compact?: boolean }) {
  return <div className={compact ? 'signal-illustration compact' : 'signal-illustration'} aria-label="Illustrative sensor signals and unresolved relationships">
    {!compact && <div className="signal-visual-label"><span>CONCEPTUAL VIEW</span><span>NOT LIVE DATA</span></div>}
    <svg viewBox="0 0 660 390" role="img" aria-label="Illustrative sensor traces connect to a question about cause">
      <defs><pattern id="signal-grid" width="32" height="32" patternUnits="userSpaceOnUse"><path d="M32 0H0V32" fill="none" stroke="currentColor" strokeOpacity=".08" strokeWidth="1"/></pattern></defs>
      <rect x="0" y="0" width="660" height="390" fill="url(#signal-grid)"/>
      <text x="28" y="42" className="svg-kicker">OBSERVED SIGNALS</text>
      <text x="453" y="42" className="svg-kicker">INVESTIGATE</text>
      <g className="svg-traces">
        <text x="28" y="91">TEMPERATURE</text><path className="trace-temp" d="M30 112 C62 98 83 126 111 112 S157 96 184 111 S229 124 252 107 S295 96 330 108"/>
        <text x="28" y="164">VIBRATION</text><path className="trace-vibration" d="M30 184 C52 177 62 201 81 184 S104 166 123 188 S143 200 160 181 S182 169 199 189 S223 197 243 179 S276 169 300 185"/>
        <text x="28" y="237">PRESSURE</text><path className="trace-pressure" d="M30 257 C75 251 89 265 119 256 S157 246 184 261 S224 271 250 254 S284 244 330 258"/>
      </g>
      <path d="M337 113 C382 113 387 174 425 184 M337 185 H425 M337 257 C382 257 387 196 425 184" fill="none" stroke="#657a7c" strokeWidth="1.4" strokeDasharray="4 6"/>
      <circle cx="438" cy="184" r="34" fill="#17282d" stroke="#54706e" strokeWidth="1.5"/><text x="438" y="193" textAnchor="middle" className="svg-question">?</text>
      <path d="M472 184 H515" fill="none" stroke="#759d91" strokeWidth="1.5" strokeDasharray="4 5"/>
      <circle cx="528" cy="184" r="5" fill="#101a1e" stroke="#9ab8a9" strokeWidth="2"/><path d="M533 184 H577" stroke="#9ab8a9" strokeWidth="1.6"/><circle cx="584" cy="184" r="5" fill="#101a1e" stroke="#9ab8a9" strokeWidth="2"/>
      <text x="438" y="242" textAnchor="middle" className="svg-note">Signals can move together</text><text x="555" y="222" textAnchor="middle" className="svg-note">Direction may</text><text x="555" y="238" textAnchor="middle" className="svg-note">remain unknown</text>
      <rect x="28" y="309" width="604" height="1" fill="#34474b"/><text x="28" y="340" className="svg-foot">A PATTERN RAISES A QUESTION. IT DOESN'T ANSWER IT.</text>
    </svg>
    {!compact && <p className="signal-caption">Illustrative system signals · no measured values or discovered graph shown</p>}
  </div>;
}

function SignalProblemVisual() {
  return <div className="problem-visual">
    <div className="problem-visual-head"><span>ILLUSTRATIVE SENSOR PATTERNS</span><span>NO MEASURED VALUES</span></div>
    <svg viewBox="0 0 590 276" role="img" aria-label="Illustration of temperature, vibration, and pressure signals changing together">
      <path className="chart-grid-line" d="M57 27V229H570 M57 76H570 M57 127H570 M57 178H570"/>
      <text x="8" y="59">TEMP</text><text x="8" y="110">VIBE</text><text x="8" y="161">PRESS</text><text x="8" y="212">FAIL</text>
      <path className="problem-temp" d="M65 56 C100 55 108 58 136 54 S180 53 205 55 S247 52 274 53 S320 45 347 42 S385 39 407 31 S452 27 475 22 S527 22 565 18"/>
      <path className="problem-vibe" d="M65 106 C94 100 108 111 136 104 S177 112 204 105 S246 100 273 104 S310 95 340 94 S382 83 408 87 S450 72 477 78 S526 66 565 68"/>
      <path className="problem-pressure" d="M65 154 C94 157 111 150 137 155 S181 151 205 157 S248 150 273 155 S318 165 343 164 S380 169 407 177 S449 170 477 180 S530 184 565 187"/>
      <path className="problem-failure" d="M65 205 H394 V188 H427 V205 H466 V184 H500 V205 H532 V179 H565"/>
      <path className="boundary-mark" d="M394 20V229"/><text x="402" y="21">OPERATING CONDITIONS CHANGE</text>
      <text x="57" y="257">SIGNALS MAY CO-MOVE; THIS VIEW DOES NOT SHOW WHICH ONE CAUSES FAILURE.</text>
    </svg>
    <p>Illustration only. It explains the investigation question; it is not a dataset or a CausalTwin result.</p>
  </div>;
}
