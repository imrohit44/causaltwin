import { useEffect, useState } from 'react';
import {
  Activity,
  AlertTriangle,
  ArrowRight,
  BookOpen,
  CheckCircle2,
  Compass,
  ExternalLink,
  FlaskConical,
  FolderOpen,
  GitBranch,
  Github,
  HelpCircle,
  Menu,
  ShieldAlert,
  ShieldCheck,
  SlidersHorizontal,
  Thermometer,
  X,
} from 'lucide-react';

type NavItem = {
  id: string;
  num: string;
  label: string;
};

const NAV_ITEMS: NavItem[] = [
  { id: 'problem', num: '01', label: 'Problem' },
  { id: 'correlation', num: '02', label: 'Correlation' },
  { id: 'meet-causaltwin', num: '03', label: 'CausalTwin' },
  { id: 'how-it-works', num: '04', label: 'How It Works' },
  { id: 'experiment', num: '05', label: 'Experiment' },
  { id: 'evidence', num: '06', label: 'Evidence' },
  { id: 'technology', num: '07', label: 'Tech' },
  { id: 'explore', num: '08', label: 'Explore' },
];

const WORKFLOW_STEPS = [
  {
    id: 'observe',
    num: '01',
    title: 'Observe',
    summary: 'Ingest operational and time-series data.',
    detail:
      'Checks sensor schemas, missing values, operating bounds, and whether operating regimes have shifted before any causal analysis runs.',
    tag: 'Data Quality & Regime Monitor',
    icon: Activity,
  },
  {
    id: 'discover',
    num: '02',
    title: 'Discover',
    summary: 'Identify potential causal relationships.',
    detail:
      'Runs conditional independence tests (FCI and KCI) on observable telemetry to build a Partial Ancestral Graph that preserves uncertainty.',
    tag: 'FCI / KCI → PAG',
    icon: GitBranch,
  },
  {
    id: 'experiment',
    num: '03',
    title: 'Experiment',
    summary: 'Simulate what-if interventions.',
    detail:
      'Checks formal identifiability (PAG GAC) and estimates or simulates targeted do()-interventions while keeping the baseline distribution separate.',
    tag: 'GAC + G-Computation / Simulator',
    icon: FlaskConical,
  },
  {
    id: 'recommend',
    num: '04',
    title: 'Recommend',
    summary: 'Evaluate candidate actions and explain the supporting evidence.',
    detail:
      'Reports effect estimates, bootstrap confidence intervals, and explicit abstentions whenever graph structure or data support is insufficient.',
    tag: 'Evidence-Gated Output',
    icon: CheckCircle2,
  },
] as const;

const ARCH_STEPS = [
  {
    title: 'Data ingestion & preprocessing',
    term: 'Quality + Regime Checks',
    plain:
      'Validates column types, missingness, operating limits, and potential shifts between time windows before modeling.',
  },
  {
    title: 'Causal discovery (FCI & KCI)',
    term: 'Conditional Independence',
    plain:
      'FCI and Kernel Conditional Independence tests determine which variables can be separated given others, even when unmeasured factors exist.',
  },
  {
    title: 'Causal graph representation',
    term: 'Partial Ancestral Graphs (PAGs)',
    plain:
      'PAGs use explicit edge marks (--> , o-> , o-o , <->) to record definite causes alongside unresolved or confounded relationships.',
  },
  {
    title: 'Structural Causal Models',
    term: 'Partial SCM',
    plain:
      'Stores discovered ancestry, dataset fingerprints, and metadata without inventing unverified physical equations.',
  },
  {
    title: 'Intervention estimation & simulation',
    term: 'PAG GAC & G-Computation',
    plain:
      'Verifies whether a total causal effect is formally identifiable via an adjustment set, then estimates or simulates what-if changes.',
  },
  {
    title: 'Evidence, confidence & abstention',
    term: 'Fail-Closed Safeguards',
    plain:
      'Computes moving-block bootstrap intervals and abstains whenever support, sample size, or identification requirements fail.',
  },
] as const;

type ExperimentScenarioKey = 'baseline' | 'coolant' | 'load';

const EXPERIMENT_SCENARIOS: Record<
  ExperimentScenarioKey,
  {
    label: string;
    title: string;
    controlNote: string;
    temperature: number;
    tempDelta: string;
    failureRate: number;
    failureDelta: string;
    vibration: number;
    pressure: number;
    verdict: string;
    verdictTone: 'neutral' | 'unchanged' | 'good';
  }
> = {
  baseline: {
    label: 'Baseline (No Intervention)',
    title: 'Observed factory telemetry (10,000 synthetic timesteps)',
    controlNote: 'Mean load setpoint 0.60 · Mean coolant setpoint 21.87 L/min',
    temperature: 69.74,
    tempDelta: 'Reference',
    failureRate: 14.01,
    failureDelta: 'Reference',
    vibration: 3.89,
    pressure: 100.86,
    verdict: 'Machine runs hot and fails 14.01% of the time.',
    verdictTone: 'neutral',
  },
  coolant: {
    label: 'Cooling Intervention (35 L/min)',
    title: 'Intervening on coolant setpoint (35.0 L/min)',
    controlNote: 'Coolant raised from 21.87 L/min → 35.0 L/min (load unchanged)',
    temperature: 61.17,
    tempDelta: '−8.58 °C',
    failureRate: 14.01,
    failureDelta: '0.00 pp (unchanged)',
    vibration: 3.89,
    pressure: 100.86,
    verdict: 'Symptom improves (−8.58°C), but failure rate stays at 14.01%.',
    verdictTone: 'unchanged',
  },
  load: {
    label: 'Machine-Load Intervention (0.30)',
    title: 'Intervening on machine-load setpoint (0.30)',
    controlNote: 'Machine-load setpoint reduced from 0.60 → 0.30',
    temperature: 50.32,
    tempDelta: '−19.43 °C',
    failureRate: 0.15,
    failureDelta: '−13.86 pp',
    vibration: 2.25,
    pressure: 67.98,
    verdict: 'Root driver addressed: failure rate drops from 14.01% to 0.15%.',
    verdictTone: 'good',
  },
};

const TECH_GROUPS = [
  {
    purpose: 'Causal intelligence',
    items: ['Python', 'FCI', 'KCI', 'PAGs', 'Structural Causal Models'],
  },
  {
    purpose: 'Data processing',
    items: ['NumPy', 'Pandas'],
  },
  {
    purpose: 'Backend',
    items: ['FastAPI', 'SQLite'],
  },
  {
    purpose: 'Frontend',
    items: ['React', 'TypeScript'],
  },
  {
    purpose: 'Agent integration',
    items: ['Model Context Protocol (MCP)'],
  },
] as const;

export default function App() {
  const [mobileOpen, setMobileOpen] = useState(false);
  const [activeNav, setActiveNav] = useState('problem');
  const [activeStepId, setActiveStepId] = useState<(typeof WORKFLOW_STEPS)[number]['id']>('observe');
  const [scenario, setScenario] = useState<ExperimentScenarioKey>('coolant');

  useEffect(() => {
          const sections = NAV_ITEMS.map((item) => document.getElementById(item.id)).filter(
            (el): el is HTMLElement => el !== null,
          );
          if (!sections.length || typeof IntersectionObserver === 'undefined') return;

          const observer = new IntersectionObserver(
            (entries) => {
              const visible = entries
                .filter((entry) => entry.isIntersecting)
                .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
              if (visible?.target.id) {
                setActiveNav(visible.target.id);
              }
    },
      { rootMargin: '-20% 0px -60% 0px', threshold: [0.1, 0.4] },
    );

    sections.forEach((sec) => observer.observe(sec));
    return () => observer.disconnect();
  }, []);

  const activeStep = WORKFLOW_STEPS.find((s) => s.id === activeStepId) ?? WORKFLOW_STEPS[0];
  const currentExp = EXPERIMENT_SCENARIOS[scenario];

  return (
    <div className="doc-shell">
      <header className="topbar">
        <div className="topbar-inner">
          <a href="#top" className="brand" aria-label="CausalTwin documentary home">
            <span className="brand-mark" aria-hidden="true">
              <Compass size={17} strokeWidth={2} />
            </span>
            <span>
              CausalTwin
              <span className="brand-sub">Project Documentary</span>
            </span>
          </a>

          <nav className="nav-links" aria-label="Documentary sections">
            {NAV_ITEMS.map((item) => (
              <a
                key={item.id}
                href={`#${item.id}`}
                className={activeNav === item.id ? 'active' : undefined}
                onClick={() => setActiveNav(item.id)}
              >
                <span>{item.num}</span>
                {item.label}
              </a>
            ))}
          </nav>

          <a
            className="topbar-github"
            href="https://github.com/imrohit44/causaltwin"
            target="_blank"
            rel="noopener noreferrer"
          >
            <Github size={15} aria-hidden="true" />
            GitHub
          </a>

          <button
            type="button"
            className="mobile-menu-btn"
            aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
            aria-expanded={mobileOpen}
            onClick={() => setMobileOpen((open) => !open)}
          >
            {mobileOpen ? <X size={18} /> : <Menu size={18} />}
          </button>
        </div>

          {mobileOpen && (
            <nav className="mobile-drawer" aria-label="Mobile navigation">
              {NAV_ITEMS.map((item) => (
                <a
                  key={item.id}
                  href={`#${item.id}`}
                  onClick={() => {
                    setActiveNav(item.id);
                    setMobileOpen(false);
                  }}
                >
                  {item.num} — {item.label}
                </a>
              ))}
              <a
                href="https://github.com/imrohit44/causaltwin"
                target="_blank"
                rel="noopener noreferrer"
              >
                GitHub Repository ↗
              </a>
            </nav>
          )}
      </header>

        <main id="top" className="doc-main">
          {/* Hero */}
          <section className="hero" aria-labelledby="hero-title">
            <div className="eyebrow">
              <span className="eyebrow-line" aria-hidden="true" />
              Interactive Technical Documentary
            </div>
            <h1 id="hero-title">Knowing a machine is failing isn&apos;t the same as knowing why.</h1>
            <p className="hero-lead">
              CausalTwin is a causal AI-powered digital twin that investigates why systems fail, tests
              possible interventions, and evaluates what actually changes—without mistaking
              correlation for cause.
            </p>

              <div className="hero-story-strip" aria-label="Core narrative">
                <strong>A machine fails</strong>
                <ArrowRight size={14} aria-hidden="true" />
                <span>monitoring detects the symptom</span>
                <ArrowRight size={14} aria-hidden="true" />
                <strong>CausalTwin investigates the cause</strong>
                <ArrowRight size={14} aria-hidden="true" />
                <span>interventions are tested</span>
                <ArrowRight size={14} aria-hidden="true" />
                <strong>evidence guides the recommendation</strong>
              </div>

              <div className="hero-actions">
                <a href="#experiment" className="btn-primary">
                  Explore the Factory Experiment
                  <ArrowRight size={16} aria-hidden="true" />
                </a>
                <a href="#how-it-works" className="btn-secondary">
                  How CausalTwin Works
                </a>
              </div>
          </section>

          {/* 01 — The Problem */}
          <section id="problem" className="doc-section" aria-labelledby="problem-title">
            <div className="section-header">
              <span className="section-num">01 — Problem</span>
              <div>
                <h2 id="problem-title">
                  Knowing a machine is failing isn&apos;t the same as knowing why.
                </h2>
                <p className="section-intro">
                  When a factory machine begins overheating, traditional monitoring catches the alarm,
                  but it cannot reliably tell operators which underlying factor is causing the
                  failure.
                </p>
              </div>
            </div>

            <div className="section-body problem-layout">
              <div>
                <p className="editorial-text">
                  In industrial telemetry, dozens of sensors rise and fall together. Temperature
                  climbs, vibration increases, and failures cluster around hot periods.
                </p>
                <p className="editorial-text">
                  An operator looking at an alert dashboard sees the warning signs clearly—but still
                  faces the hardest decision: if we turn up the cooling, will the failures stop, or
                  is another hidden load factor driving the damage?
                </p>
              </div>

              <div className="alert-visual" role="region" aria-label="Monitoring alert scenario">
                <div className="alert-visual-head">
                  <span>Traditional Monitoring View</span>
                  <span>Symptom Only</span>
                </div>
                <div className="alert-stack">
                  <div className="alert-item warn">
                    <div className="alert-icon" aria-hidden="true">
                      <Thermometer size={17} />
                    </div>
                    <div>
                      <b>Machine Overheating</b>
                      <small>Operating temperature climbs to 69.74°C avg</small>
                    </div>
                    <span className="alert-badge">TEMP WARN</span>
                  </div>

                  <div className="alert-item danger">
                    <div className="alert-icon" aria-hidden="true">
                      <AlertTriangle size={17} />
                    </div>
                    <div>
                      <b>Failure Alert Triggered</b>
                      <small>Simulated failure rate reaches 14.01%</small>
                    </div>
                    <span className="alert-badge">FAILURE</span>
                  </div>

                  <div className="alert-item unknown">
                    <div className="alert-icon" aria-hidden="true">
                      <HelpCircle size={17} />
                    </div>
                    <div>
                      <b>Unanswered Question</b>
                      <small>&ldquo;What&apos;s actually causing it?&rdquo;</small>
                    </div>
                    <span className="alert-badge">UNKNOWN</span>
                  </div>
                </div>
              </div>
            </div>
          </section>

          {/* 02 — Why Traditional Monitoring Falls Short */}
          <section id="correlation" className="doc-section" aria-labelledby="correlation-title">
            <div className="section-header">
              <span className="section-num">02 — Correlation</span>
              <div>
                <h2 id="correlation-title">Correlation flags patterns, not what will fix them.</h2>
                <p className="section-intro">
                  Temperature and failure often move together in sensor data. That does not mean
                  temperature causes the failure.
                </p>
              </div>
            </div>

            <div className="section-body comparison-grid">
              <article className="compare-card correlation">
                <span className="compare-label">What Correlation Shows</span>
                <h3>Temperature and failure move together</h3>
                <p>
                  Because both rise at the same time, standard monitoring makes cooling look like an
                  obvious fix. Changing the wrong variable improves the temperature reading without
                  preventing the failure.
                </p>
                <div className="mini-diagram">
                  <div className="mini-row">
                    <span className="node-pill">Temperature ↑</span>
                    <span>moves with</span>
                    <span className="node-pill danger">Failure ↑</span>
                  </div>
                  <div className="mini-row">
                    <span className="node-pill accent">Action: Increase Coolant</span>
                    <ArrowRight size={14} aria-hidden="true" />
                    <span className="node-pill">Temp ↓, Failure unchanged</span>
                  </div>
                </div>
              </article>

              <article className="compare-card causal">
                <span className="compare-label">What Actually Causes Failure</span>
                <h3>A shared driver creates the trap</h3>
                <p>
                  In the CausalTwin factory system, machine load raises temperature <em>and</em>{' '}
                  drives vibration, pressure, and hidden internal stress. Internal stress is what
                  causes failure.
                </p>
                <div className="mini-diagram">
                  <div className="mini-row">
                    <span className="node-pill accent">Machine Load</span>
                    <ArrowRight size={14} aria-hidden="true" />
                    <span className="node-pill">Temperature</span>
                  </div>
                  <div className="mini-row">
                    <span className="node-pill accent">Machine Load</span>
                    <ArrowRight size={14} aria-hidden="true" />
                    <span className="node-pill dashed">Internal Stress (Hidden)</span>
                    <ArrowRight size={14} aria-hidden="true" />
                    <span className="node-pill danger">Failure</span>
                  </div>
                </div>
              </article>
            </div>
          </section>

          {/* 03 — Meet CausalTwin */}
          <section id="meet-causaltwin" className="doc-section" aria-labelledby="meet-title">
            <div className="section-header">
              <span className="section-num">03 — CausalTwin</span>
              <div>
                <h2 id="meet-title">Meet CausalTwin</h2>
              </div>
            </div>

            <div className="section-body">
              <blockquote className="lead-quote">
                &ldquo;CausalTwin is a causal AI-powered digital twin that investigates why systems
                fail, tests possible interventions and evaluates what actually changes.&rdquo;
              </blockquote>

              <div className="workflow-grid" role="tablist" aria-label="CausalTwin four-step workflow">
                {WORKFLOW_STEPS.map((step) => {
                  const Icon = step.icon;
                  const isSelected = activeStepId === step.id;
                  return (
                    <button
                      key={step.id}
                      type="button"
                      role="tab"
                      aria-selected={isSelected}
                      className={`workflow-step ${isSelected ? 'active' : ''}`}
                      onClick={() => setActiveStepId(step.id)}
                    >
                      <div className="step-top">
                        <span className="step-num">{step.num}</span>
                        <span className="step-icon" aria-hidden="true">
                          <Icon size={16} />
                        </span>
                      </div>
                      <h3>{step.title}</h3>
                      <p>{step.summary}</p>
                    </button>
                  );
                })}
              </div>

              <div className="step-detail-box" role="tabpanel" aria-live="polite">
                <div>
                  <strong>
                    Step {activeStep.num} · {activeStep.title}
                  </strong>
                  <p>{activeStep.detail}</p>
                </div>
                <span className="step-detail-tag">{activeStep.tag}</span>
              </div>
            </div>
          </section>

          {/* 04 — How It Works */}
          <section id="how-it-works" className="doc-section" aria-labelledby="how-title">
            <div className="section-header">
              <span className="section-num">04 — How It Works</span>
              <div>
                <h2 id="how-title">From raw sensor traces to evidence-gated recommendations.</h2>
                <p className="section-intro">
                  Each stage preserves uncertainty rather than forcing a single causal story when the
                  data cannot support it.
                </p>
              </div>
            </div>

            <div className="section-body">
              <div className="pipeline-strip" aria-label="CausalTwin architecture pipeline">
                <span className="pipeline-node">Operational Data</span>
                <ArrowRight size={15} className="pipeline-arrow" aria-hidden="true" />
                <span className="pipeline-node">Causal Discovery</span>
                <ArrowRight size={15} className="pipeline-arrow" aria-hidden="true" />
                <span className="pipeline-node highlight">Causal Graph (PAG)</span>
                <ArrowRight size={15} className="pipeline-arrow" aria-hidden="true" />
                <span className="pipeline-node">Intervention Simulation</span>
                <ArrowRight size={15} className="pipeline-arrow" aria-hidden="true" />
                <span className="pipeline-node highlight">Evidence-Based Recommendation</span>
              </div>

              <div className="arch-cards">
                {ARCH_STEPS.map((item) => (
                  <article key={item.title} className="arch-card">
                    <div className="arch-card-head">
                      <h3>{item.title}</h3>
                      <span className="arch-term">{item.term}</span>
                    </div>
                    <p>{item.plain}</p>
                  </article>
                ))}
              </div>
            </div>
          </section>

          {/* 05 — The Factory Experiment */}
          <section id="experiment" className="doc-section" aria-labelledby="experiment-title">
            <div className="section-header">
              <span className="section-num">05 — Experiment</span>
              <div>
                <h2 id="experiment-title">The Factory Experiment: testing the causal trap.</h2>
                <p className="section-intro">
                  CausalTwin uses a synthetic factory dataset containing 10,000 observations (seed
                  42), with a simulated regime change at observation 5,000 where cooling efficiency
                  drops from 0.85 to 0.45.
                </p>
              </div>
            </div>

            <div className="section-body">
              <div className="experiment-controls" role="group" aria-label="Select intervention scenario">
                {(Object.keys(EXPERIMENT_SCENARIOS) as ExperimentScenarioKey[]).map((key) => (
                  <button
                    key={key}
                    type="button"
                    className={`exp-tab ${scenario === key ? 'active' : ''}`}
                    onClick={() => setScenario(key)}
                  >
                    {EXPERIMENT_SCENARIOS[key].label}
                  </button>
                ))}
              </div>

              <div className="exp-spotlight">
                <div className="exp-spotlight-head">
                  <h3>{currentExp.title}</h3>
                  <span>{currentExp.controlNote}</span>
                </div>

                <div className="exp-metrics-row">
                  <div className="metric-box">
                    <span>Average Temperature</span>
                    <strong>{currentExp.temperature.toFixed(2)}°C</strong>
                    <small>{currentExp.tempDelta}</small>
                  </div>
                  <div
                    className={`metric-box ${currentExp.verdictTone === 'good'
                        ? 'good'
                        : currentExp.verdictTone === 'unchanged'
                          ? 'unchanged'
                          : ''
                      }`}
                  >
                    <span>Simulated Failure Rate</span>
                    <strong>{currentExp.failureRate.toFixed(2)}%</strong>
                    <small>{currentExp.failureDelta}</small>
                  </div>
                  <div className="metric-box">
                    <span>Mean Vibration</span>
                    <strong>{currentExp.vibration.toFixed(2)} mm/s</strong>
                    <small>Mechanical sensor</small>
                  </div>
                  <div className="metric-box">
                    <span>Mean Pressure</span>
                    <strong>{currentExp.pressure.toFixed(2)} bar</strong>
                    <small>Mechanical sensor</small>
                  </div>
                </div>
                <small style={{ color: 'var(--ink-secondary)' }}>
                  <SlidersHorizontal
                    size={13}
                    style={{ verticalAlign: 'middle', marginRight: 6 }}
                    aria-hidden="true"
                  />
                  {currentExp.verdict}
                </small>
              </div>

              <div className="experiment-panels">
                <article className="exp-panel">
                  <span className="exp-panel-tag trap">Causal Trap · Symptom Only</span>
                  <h3>Cooling Intervention (35 L/min)</h3>
                  <p>
                    Average temperature drops from <strong>69.74°C to 61.17°C</strong>, but the
                    simulated failure rate remains unchanged at <strong>14.01%</strong>.
                  </p>
                  <div className="bar-group">
                    <div className="bar-row">
                      <div className="bar-label">
                        <span>Temperature (Baseline 69.74°C → 61.17°C)</span>
                        <b>−8.58°C</b>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill temp" style={{ width: '61.2%' }} />
                      </div>
                    </div>
                    <div className="bar-row">
                      <div className="bar-label">
                        <span>Failure Rate (Baseline 14.01% → 14.01%)</span>
                        <b>14.01%</b>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill fail-high" style={{ width: '100%' }} />
                      </div>
                    </div>
                  </div>
                </article>

                <article className="exp-panel highlight-ok">
                  <span className="exp-panel-tag fix">Root Cause · Effective Intervention</span>
                  <h3>Machine-Load Intervention (0.30)</h3>
                  <p>
                    Setting machine load to <strong>0.30</strong> lowers temperature to{' '}
                    <strong>50.32°C</strong> and reduces simulated failure rate from{' '}
                    <strong>14.01% to 0.15%</strong>.
                  </p>
                  <div className="bar-group">
                    <div className="bar-row">
                      <div className="bar-label">
                        <span>Temperature (Baseline 69.74°C → 50.32°C)</span>
                        <b>−19.43°C</b>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill temp" style={{ width: '50.3%' }} />
                      </div>
                    </div>
                    <div className="bar-row">
                      <div className="bar-label">
                        <span>Failure Rate (Baseline 14.01% → 0.15%)</span>
                        <b>0.15%</b>
                      </div>
                      <div className="bar-track">
                        <div className="bar-fill fail-low" style={{ width: '2%' }} />
                      </div>
                    </div>
                  </div>
                </article>
              </div>

              <div className="takeaway-banner">
                <strong>&ldquo;Improving a symptom does not necessarily fix its cause.&rdquo;</strong>
                <span>
                  The factory simulator isolates hidden internal stress from runtime discovery so
                  causal methods must work from observable data alone.
                </span>
              </div>

              <p className="sim-disclaimer">
                <ShieldAlert size={15} aria-hidden="true" />
                These figures come from CausalTwin&apos;s synthetic factory simulator (10,000 paired
                timesteps, seed 42), not real-world industrial equipment guarantees.
              </p>
            </div>
          </section>

          {/* 06 — Evidence and Limitations */}
          <section id="evidence" className="doc-section" aria-labelledby="evidence-title">
            <div className="section-header">
              <span className="section-num">06 — Evidence &amp; Limits</span>
              <div>
                <h2 id="evidence-title">CausalTwin can abstain when evidence falls short.</h2>
                <p className="section-intro">
                  Rather than guessing a number when the graph is ambiguous or data is thin, the
                  system enforces formal checks and reports why it abstained.
                </p>
              </div>
            </div>

            <div className="section-body">
              <div className="evidence-grid">
                <article className="evidence-card">
                  <h3>
                    <ShieldCheck size={17} aria-hidden="true" />
                    Formal Identifiability Gate
                  </h3>
                  <p>
                    Every effect request is checked against the PAG Generalized Adjustment Criterion
                    (GAC). If no valid adjustment set exists, estimation does not run.
                  </p>
                </article>

                <article className="evidence-card">
                  <h3>
                    <BookOpen size={17} aria-hidden="true" />
                    Tracked Provenance &amp; Uncertainty
                  </h3>
                  <p>
                    Partial SCMs bind results to exact dataset fingerprints and discovery metadata,
                    and estimates report moving-block bootstrap confidence intervals.
                  </p>
                </article>

                <article className="evidence-card">
                  <h3>
                    <AlertTriangle size={17} aria-hidden="true" />
                    Explicit Abstention
                  </h3>
                  <p>
                    When a target intervention extrapolates outside observed support (for example,
                    coolant setpoint 38 L/min above the observed 10–35 L/min range) or data is
                    rank-deficient, CausalTwin returns <code>UNSUPPORTED</code> or{' '}
                    <code>INSUFFICIENT_DATA</code>.
                  </p>
                </article>

                <article className="evidence-card">
                  <h3>
                    <FlaskConical size={17} aria-hidden="true" />
                    Separate Evaluations
                  </h3>
                  <p>
                    End-to-end causal discovery (FCI/KCI against latent-projected ground truth) and
                    effect-estimator validation (g-computation against paired simulator oracles) are
                    measured separately.
                  </p>
                </article>
              </div>

              <div className="honesty-callout">
                <strong>Honesty boundary:</strong> Validating the g-computation estimator on a
                correctly specified graph does not prove that observational causal discovery recovers
                the true graph in every regime or sample size. Unresolved PAG marks and abstentions
                are preserved in the output.
              </div>
            </div>
          </section>

          {/* 07 — Technology Behind the Project */}
          <section id="technology" className="doc-section" aria-labelledby="tech-title">
            <div className="section-header">
              <span className="section-num">07 — Technology</span>
              <div>
                <h2 id="tech-title">Technology behind the project.</h2>
                <p className="section-intro">
                  A compact stack combining statistical causal discovery, web APIs, and local agent
                  tooling.
                </p>
              </div>
            </div>

            <div className="section-body tech-groups">
              {TECH_GROUPS.map((group) => (
                <div key={group.purpose} className="tech-row">
                  <b>{group.purpose}</b>
                  <div className="tech-pills">
                    {group.items.map((item) => (
                      <span key={item} className="tech-pill">
                        {item}
                      </span>
                    ))}
                  </div>
                </div>
              ))}
            </div>
          </section>

          {/* 08 — Explore the Project */}
          <section id="explore" className="doc-section" aria-labelledby="explore-title">
            <div className="section-header">
              <span className="section-num">08 — Explore</span>
              <div>
                <h2 id="explore-title">Explore the repository, documentation, and resources.</h2>
                <p className="section-intro">
                  Inspect the source code, run the local web demo and FastAPI backend, or browse the
                  project resource folder.
                </p>
              </div>
            </div>

            <div className="section-body explore-grid">
              <a
                className="explore-card"
                href="https://github.com/imrohit44/causaltwin"
                target="_blank"
                rel="noopener noreferrer"
              >
                <div>
                  <h3>GitHub Repository</h3>
                  <p>
                    Full source code for the causal engine, synthetic factory simulator, FastAPI
                    backend, React app, and 99+ automated tests.
                  </p>
                </div>
                <span className="explore-link">
                  Open on GitHub <ExternalLink size={14} aria-hidden="true" />
                </span>
              </a>

              <a
                className="explore-card"
                href="https://drive.google.com/drive/folders/1rKU9eJPFLCEoW-YnIZ-jnAAM05pObubZ"
                target="_blank"
                rel="noopener noreferrer"
              >
                <div>
                  <h3>Project Resources (Drive)</h3>
                  <p>
                    Shared Google Drive folder containing project presentation materials, artifacts,
                    and supporting demonstration resources.
                  </p>
                </div>
                <span className="explore-link">
                  <FolderOpen size={14} aria-hidden="true" /> Open Drive Folder{' '}
                  <ExternalLink size={14} aria-hidden="true" />
                </span>
              </a>

              <a
                className="explore-card"
                href="https://github.com/imrohit44/causaltwin#readme"
                target="_blank"
                rel="noopener noreferrer"
              >
                <div>
                  <h3>Documentation &amp; Local Demo</h3>
                  <p>
                    Step-by-step setup in <code>README.md</code> and <code>JUDGE_DEMO.md</code> for
                    running the FastAPI server, React frontend, and local MCP stdio server.
                  </p>
                </div>
                <span className="explore-link">
                  Read Project Docs <ExternalLink size={14} aria-hidden="true" />
                </span>
              </a>
            </div>
          </section>
        </main>

        <footer className="doc-footer">
          <span>CausalTwin · Interactive Technical Documentary (Synthetic Simulator Prototype)</span>
          <a href="#top">Back to top ↑</a>
        </footer>
      </div>
  );
}
