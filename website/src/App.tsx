import { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowRight,
  ChevronDown,
  ChevronUp,
  Cpu,
  ExternalLink,
  FolderOpen,
  Github,
  HelpCircle,
  Menu,
  Pause,
  Play,
  X,
} from 'lucide-react';
import {
  CAUSAL_NODES,
  ENGINE_PIPELINE_STAGES,
  EVIDENCE_ITEMS,
  MACHINE_SEQUENCE,
  MCP_LAYERS,
  MCP_QUERY_FLOW,
  MCP_TOOLS,
  MONITORING_COMPARISON,
  TECH_ARCHITECTURE_GROUPS,
  WORKFLOW_STAGES,
  type CausalNodeInfo,
} from './data/documentaryData';

const NAV_ITEMS = [
  { id: 'problem', num: '01', label: 'Problem' },
  { id: 'correlation', num: '02', label: 'Correlation' },
  { id: 'introducing-causaltwin', num: '03', label: 'CausalTwin' },
  { id: 'mcp-architecture', num: '04', label: 'MCP' },
  { id: 'mcp-tools', num: '05', label: 'Tools' },
  { id: 'engine', num: '06', label: 'Engine' },
  { id: 'experiment', num: '07', label: 'Experiment' },
  { id: 'evidence', num: '08', label: 'Evidence' },
  { id: 'technology', num: '09', label: 'Tech' },
  { id: 'explore', num: '10', label: 'Explore' },
] as const;

type ExperimentChoice = 'baseline' | 'cooling' | 'load';

const EXPERIMENT_DETAILS: Record<
    ExperimentChoice,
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
      observed: string;
      intervention: string;
      outcome: string;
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
    observed: 'Mean temp 69.74°C · Failure rate 14.01%',
    intervention: 'None (mean coolant 21.87 L/min, mean load 0.60)',
    outcome: 'Failures continue at 14.01% across 10,000 timesteps.',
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
    cooling: {
      label: 'Experiment A — Increase Cooling (35 L/min)',
      observed: 'Mean temp 69.74°C · Failure rate 14.01%',
      intervention: 'do(coolant_setpoint = 35.0 L/min)',
      outcome: 'Temperature drops to 61.17°C, but failure rate remains 14.01%.',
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
      label: 'Experiment B — Reduce Machine Load (0.30)',
      observed: 'Mean temp 69.74°C · Failure rate 14.01%',
      intervention: 'do(machine_load_setpoint = 0.30)',
      outcome: 'Failure rate drops from 14.01% to 0.15% (temp 50.32°C).',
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
const [activeNav, setActiveNav] = useState<string>('problem');

// 1. Animated machine sequence
const [machineIdx, setMachineIdx] = useState(0);
const [machinePlaying, setMachinePlaying] = useState(true);

// 2. Interactive correlation vs causation node inspector
const [selectedNodeId, setSelectedNodeId] = useState<CausalNodeInfo['id']>('load');

// 3. Interactive 4-stage workflow
const [selectedWorkflowId, setSelectedWorkflowId] = useState<string>('observe');

// 4. Interactive MCP architecture layer inspector
const [selectedMcpLayerId, setSelectedMcpLayerId] = useState<string>('mcp-server');

// 5. MCP capability explorer
const [selectedToolName, setSelectedToolName] = useState<string>(MCP_TOOLS[0].name);

// 6. Expandable causal engine flowchart
const [openEngineStageId, setOpenEngineStageId] = useState<string>('causal-discovery');

// 7. Interactive factory experiment selector
const [experimentChoice, setExperimentChoice] = useState<ExperimentChoice>('cooling');

// 8. Expandable evidence & limitations
const [openEvidenceId, setOpenEvidenceId] = useState<string>('estimator-val');

useEffect(() => {
  const sections = NAV_ITEMS.map((item) => document.getElementById(item.id)).filter(
    (el): el is HTMLElement => el !== null,
  );
  if (!sections.length || typeof IntersectionObserver === 'undefined') return;
  if (!machinePlaying) return;
  const timer = window.setInterval(() => {
    setMachineIdx((prev) => (prev + 1) % MACHINE_SEQUENCE.length);
  }, 2400);
  return () => window.clearInterval(timer);
}, [machinePlaying]);

const observer = new IntersectionObserver(
  (entries) => {
    const visible = entries
      .filter((entry) => entry.isIntersecting)
      .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
    if (visible?.target.id) {
      setActiveNav(visible.target.id);
    }
  },
  useEffect(() => {
    const sections = NAV_ITEMS.map((item) => document.getElementById(item.id)).filter(
      (el): el is HTMLElement => el !== null,
    );
    if (!sections.length || typeof IntersectionObserver === 'undefined') return;
    const observer = new IntersectionObserver(
      (entries) => {
        const topEntry = entries
          .filter((entry) => entry.isIntersecting)
          .sort((a, b) => b.intersectionRatio - a.intersectionRatio)[0];
        if (topEntry?.target.id) {
          setActiveNav(topEntry.target.id);
        }
      },
      { rootMargin: '-20% 0px -60% 0px', threshold: [0.1, 0.4] },
    );

    sections.forEach((sec) => observer.observe(sec));
    return () => observer.disconnect();
  }, []);

const activeStep = WORKFLOW_STEPS.find((s) => s.id === activeStepId) ?? WORKFLOW_STEPS[0];
const currentExp = EXPERIMENT_SCENARIOS[scenario];
const machineStage = MACHINE_SEQUENCE[machineIdx];
const selectedNode = CAUSAL_NODES.find((n) => n.id === selectedNodeId) ?? CAUSAL_NODES[0];
const selectedWorkflow =
  WORKFLOW_STAGES.find((w) => w.id === selectedWorkflowId) ?? WORKFLOW_STAGES[0];
const selectedMcpLayer =
  MCP_LAYERS.find((l) => l.id === selectedMcpLayerId) ?? MCP_LAYERS[2];
const selectedTool = MCP_TOOLS.find((t) => t.name === selectedToolName) ?? MCP_TOOLS[0];
const activeExp = EXPERIMENT_DETAILS[experimentChoice];

const gaugeColor =
  machineStage.tone === 'failure'
    ? '#f43f5e'
    : machineStage.tone === 'warning'
      ? '#f59e0b'
      : machineStage.tone === 'rising'
        ? '#38bdf8'
        : '#22d3ee';

return (
  <div className="doc-shell">
    <header className="topbar">
      <div className="topbar-inner">
        <a href="#top" className="brand" aria-label="CausalTwin documentary home">
          <a href="#problem" className="brand" aria-label="CausalTwin documentary home">
            <span className="brand-mark" aria-hidden="true">
              <Compass size={17} strokeWidth={2} />
              <Cpu size={16} />
            </span>
            <span>
              CausalTwin
              <span className="brand-sub">Project Documentary</span>
              <span className="brand-sub">Engineering Documentary</span>
            </span>
          </a>

          <nav className="nav-links" aria-label="Documentary sections">
            <nav className="nav-links" aria-label="Section navigation">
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
              <Github size={14} aria-hidden="true" />
              GitHub
            </a>

            <button
              type="button"
              className="mobile-menu-btn"
              aria-label={mobileOpen ? 'Close navigation menu' : 'Open navigation menu'}
              aria-label={mobileOpen ? 'Close menu' : 'Open menu'}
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
              {mobileOpen && (
                <nav className="mobile-drawer" aria-label="Mobile navigation">
                  {NAV_ITEMS.map((item) => (
                    <a
                      href="https://github.com/imrohit44/causaltwin"
                      target="_blank"
                      rel="noopener noreferrer"
                      key={item.id}
                      href={`#${item.id}`}
                      onClick={() => {
                        setActiveNav(item.id);
                        setMobileOpen(false);
                      }}
                    >
                      GitHub Repository ↗
                      {item.num} — {item.label}
                    </a>
            </nav>
              )}
            ))}
            </nav>
          )}
        </header>

        <main id="top" className="doc-main">
          {/* Hero */}
          <section className="hero" aria-labelledby="hero-title">
            <div className="eyebrow">
              <span className="eyebrow-line" aria-hidden="true" />
              Interactive Technical Documentary
              <main className="doc-main">
                {/* SECTION 01 — The problem */}
                <section id="problem" className="doc-section" aria-labelledby="s01-title">
                  <div className="section-header">
                    <span className="section-num">Section 01</span>
                    <div>
                      <h1 id="s01-title">Detecting a failure is easy. Understanding why it happens is harder.</h1>
                      <p className="section-lead">
                        In industrial systems, multiple variables change together. Traditional monitoring can
                        identify unusual behaviour, but correlation alone cannot establish which factor is
                        driving a failure. Acting on the wrong variable may improve a symptom without fixing
                        the underlying problem.
                      </p>
                      <div className="btn-row">
                        <a href="#experiment" className="btn-primary">
                          Explore the Factory Experiment <ArrowRight size={15} aria-hidden="true" />
                        </a>
                        <a href="#engine" className="btn-secondary">
                          See How CausalTwin Works
                        </a>
                      </div>
                    </div>
                    <h1 id="hero-title">Knowing a machine is failing isn&apos;t the same as knowing why.</h1>
                    <p className="hero-lead">
                      CausalTwin is a causal AI-powered digital twin that investigates why systems fail, tests
                      possible interventions, and evaluates what actually changes—without mistaking
                      correlation for cause.
                    </p>
                  </div>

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
                    <div className="section-body problem-grid">
                      <div className="machine-panel">
                        <div className="machine-panel-top">
                          <span>Industrial Machine Sequence</span>
                          <button
                            type="button"
                            className="play-toggle"
                            onClick={() => setMachinePlaying((p) => !p)}
                          >
                            {machinePlaying ? (
                              <>
                                <Pause size={12} aria-hidden="true" /> Pause
                              </>
                            ) : (
                              <>
                                <Play size={12} aria-hidden="true" /> Play
                              </>
                            )}
                          </button>
                        </div>

                        <div className="hero-actions">
                          <a href="#experiment" className="btn-primary">
                            Explore the Factory Experiment
                            <ArrowRight size={16} aria-hidden="true" />
                          </a>
                          <a href="#how-it-works" className="btn-secondary">
                            How CausalTwin Works
                          </a>
                          <div className="machine-svg-wrap">
                            <svg
                              className="machine-svg"
                              viewBox="0 0 420 155"
                              role="img"
                              aria-label={`Machine state: ${machineStage.label}`}
                            >
                              {/* Machine Housing */}
                              <rect
                                x="22"
                                y="28"
                                width="180"
                                height="98"
                                rx="8"
                                fill="#111a22"
                                stroke={gaugeColor}
                                strokeWidth="1.8"
                              />
                              {/* Rotor / Spindle */}
                              <circle
                                cx="82"
                                cy="77"
                                r="28"
                                fill="#0b1116"
                                stroke="#314557"
                                strokeWidth="2"
                              />
                              <g
                                className={`rotor-spin ${machineStage.tone === 'warning' || machineStage.tone === 'failure'
                                    ? 'fast'
                                    : ''
                                  } ${machinePlaying ? '' : 'paused'}`}
                              >
                                <line x1="82" y1="53" x2="82" y2="101" stroke={gaugeColor} strokeWidth="2.5" />
                                <line x1="58" y1="77" x2="106" y2="77" stroke={gaugeColor} strokeWidth="2.5" />
                              </g>
                              {/* Thermal Core */}
                              <rect
                                x="130"
                                y="48"
                                width="54"
                                height="58"
                                rx="5"
                                fill="#15202b"
                                stroke="#314557"
                              />
                              <rect
                                x="140"
                                y={
                                  machineStage.tone === 'failure'
                                    ? 56
                                    : machineStage.tone === 'warning'
                                      ? 66
                                      : machineStage.tone === 'rising'
                                        ? 76
                                        : 88
                                }
                                width="34"
                                height={
                                  machineStage.tone === 'failure'
                                    ? 44
                                    : machineStage.tone === 'warning'
                                      ? 34
                                      : machineStage.tone === 'rising'
                                        ? 24
                                        : 12
                                }
                                rx="3"
                                fill={gaugeColor}
                              />
                              {/* Coolant Pipe */}
                              <path d="M 202 58 L 265 58" stroke="#38bdf8" strokeWidth="3" />
                              <path d="M 202 96 L 265 96" stroke="#314557" strokeWidth="3" />
                              {/* Telemetry Output Box */}
                              <rect
                                x="265"
                                y="32"
                                width="135"
                                height="90"
                                rx="7"
                                fill="#111a22"
                                stroke="#22313f"
                              />
                              <text x="278" y="54" fill="#6e8295" fontSize="10" fontFamily="monospace">
                                TELEMETRY
                              </text>
                              <text x="278" y="75" fill="#e6edf3" fontSize="13" fontWeight="600">
                                {machineStage.temp}
                              </text>
                              <text x="278" y="94" fill="#9fb0c0" fontSize="12">
                                {machineStage.vibration}
                              </text>
                              <text x="278" y="112" fill={gaugeColor} fontSize="10" fontFamily="monospace">
                                {machineStage.status}
                              </text>
                            </svg>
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
                              <div className="sequence-tabs" role="tablist" aria-label="Failure stages">
                                {MACHINE_SEQUENCE.map((st, idx) => (
                                  <button
                                    key={st.id}
                                    type="button"
                                    role="tab"
                                    aria-selected={machineIdx === idx}
                                    className={`seq-btn ${machineIdx === idx ? 'active' : ''}`}
                                    onClick={() => {
                                      setMachinePlaying(false);
                                      setMachineIdx(idx);
                                    }}
                                  >
                                    <span>{st.step}</span>
                                    {st.label}
                                  </button>
                                ))}
                              </div>

                              <div className="question-reveal">
                                <HelpCircle size={18} aria-hidden="true" />
                                <span>Which variable is actually driving the failure?</span>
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
                                <div>
                                  <div className="machine-readouts">
                                    <div className={`readout ${machineStage.tone}`}>
                                      <small>TEMPERATURE</small>
                                      <strong>{machineStage.temp}</strong>
                                    </div>
                                    <div className={`readout ${machineStage.tone}`}>
                                      <small>VIBRATION</small>
                                      <strong>{machineStage.vibration}</strong>
                                    </div>
                                    <div className={`readout ${machineStage.tone}`}>
                                      <small>MONITOR STATUS</small>
                                      <strong>{machineStage.status}</strong>
                                    </div>
                                  </div>
                                  <p className="section-lead" style={{ marginTop: 0 }}>
                                    {machineStage.caption}
                                  </p>
                                  <p className="section-lead">
                                    Because sensors move together during an incident, a dashboard alarm tells operators
                                    <em> that</em> something is wrong—not which control knob will actually stop the
                                    failures.
                                  </p>
                                </div>
                              </div>
                            </section>

                            <div className="alert-visual" role="region" aria-label="Monitoring alert scenario">
                              <div className="alert-visual-head">
                                <span>Traditional Monitoring View</span>
                                <span>Symptom Only</span>
                                {/* SECTION 02 — Correlation is not causation */}
                                <section id="correlation" className="doc-section" aria-labelledby="s02-title">
                                  <div className="section-header">
                                    <span className="section-num">Section 02</span>
                                    <div>
                                      <h2 id="s02-title">Correlation is not causation.</h2>
                                      <p className="section-lead">
                                        Temperature and failure can rise together without temperature causing the failure.
                                        Click any variable below to see its actual role in the system.
                                      </p>
                                    </div>
                                  </div>

                                  <div className="section-body">
                                    <div className="causal-interactive">
                                      <div className="causal-diagram-lanes">
                                        <div className="causal-lane">
                                          <span className="lane-tag">Failure Path</span>
                                          <button
                                            type="button"
                                            className={`graph-node-btn ${selectedNodeId === 'load' ? 'active' : ''}`}
                                            onClick={() => setSelectedNodeId('load')}
                                          >
                                            Machine Load
                                          </button>
                                          <ArrowRight size={15} className="graph-arrow" aria-hidden="true" />
                                          <button
                                            type="button"
                                            className={`graph-node-btn hidden-var ${selectedNodeId === 'stress' ? 'active' : ''}`}
                                            onClick={() => setSelectedNodeId('stress')}
                                          >
                                            Internal Stress (Hidden)
                                          </button>
                                          <ArrowRight size={15} className="graph-arrow" aria-hidden="true" />
                                          <button
                                            type="button"
                                            className={`graph-node-btn ${selectedNodeId === 'failure' ? 'active' : ''}`}
                                            onClick={() => setSelectedNodeId('failure')}
                                          >
                                            Failure
                                          </button>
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
                                          <div className="causal-lane">
                                            <span className="lane-tag">Thermal Path</span>
                                            <button
                                              type="button"
                                              className={`graph-node-btn ${selectedNodeId === 'cooling' ? 'active' : ''}`}
                                              onClick={() => setSelectedNodeId('cooling')}
                                            >
                                              Cooling
                                            </button>
                                            <ArrowRight size={15} className="graph-arrow" aria-hidden="true" />
                                            <button
                                              type="button"
                                              className={`graph-node-btn ${selectedNodeId === 'temperature' ? 'active' : ''}`}
                                              onClick={() => setSelectedNodeId('temperature')}
                                            >
                                              Temperature
                                            </button>
                                            <span style={{ fontSize: 12, color: 'var(--muted)' }}>
                                              (also raised by Machine Load — no path to Failure)
                                            </span>
                                          </div>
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
                                        <div className="node-inspector" aria-live="polite">
                                          <div>
                                            <h3>{selectedNode.label}</h3>
                                            <p>{selectedNode.summary}</p>
                                            <p style={{ marginTop: 6, color: 'var(--cyan)' }}>{selectedNode.effectNote}</p>
                                          </div>
                                          <span className="node-role-badge">{selectedNode.role}</span>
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
                                        <table className="comparison-table">
                                          <thead>
                                            <tr>
                                              <th>Traditional monitoring</th>
                                              <th>CausalTwin</th>
                                            </tr>
                                          </thead>
                                          <tbody>
                                            {MONITORING_COMPARISON.map(([trad, ct]) => (
                                              <tr key={trad}>
                                                <td>{trad}</td>
                                                <td>{ct}</td>
                                              </tr>
                                            ))}
                                          </tbody>
                                        </table>
                                      </div>
                                    </section>

                                    {/* SECTION 03 — Introducing CausalTwin */}
                                    <section id="introducing-causaltwin" className="doc-section" aria-labelledby="s03-title">
                                      <div className="section-header">
                                        <span className="section-num">Section 03</span>
                                        <div>
                                          <h2 id="s03-title">From observing failures to investigating their causes.</h2>
                                          <p className="section-lead">
                                            CausalTwin is a causal AI-powered digital twin designed to investigate system
                                            failures, evaluate what-if interventions and provide evidence-backed
                                            recommendations.
                                          </p>
                                        </div>
                                      </div>

                                      <div className="section-body comparison-grid">
                                        <article className="compare-card correlation">
                                          <span className="compare-label">What Correlation Shows</span>
                                          <h3>Temperature and failure move together</h3>
                                          <div className="section-body">
                                            <div className="workflow-row" role="tablist" aria-label="CausalTwin stages">
                                              {WORKFLOW_STAGES.map((stage) => (
                                                <button
                                                  key={stage.id}
                                                  type="button"
                                                  role="tab"
                                                  aria-selected={selectedWorkflowId === stage.id}
                                                  className={`wf-card ${selectedWorkflowId === stage.id ? 'active' : ''}`}
                                                  onClick={() => setSelectedWorkflowId(stage.id)}
                                                >
                                                  <span className="wf-num">{stage.num}</span>
                                                  <h3>{stage.title}</h3>
                                                  <p>{stage.summary}</p>
                                                </button>
                                              ))}
                                            </div>

                                            <div className="wf-detail" role="tabpanel" aria-live="polite">
                                              <strong>
                                                {selectedWorkflow.num} · {selectedWorkflow.title}:
                                              </strong>{' '}
                                              {selectedWorkflow.detail}
                                            </div>
                                          </div>
                                        </section>

                                        {/* SECTION 04 — MCP: The key differentiator */}
                                        <section id="mcp-architecture" className="doc-section mcp-hero-section" aria-labelledby="s04-title">
                                          <div className="section-header">
                                            <span className="section-num">Section 04 · USP</span>
                                            <div>
                                              <h2 id="s04-title">Your AI client. Connected to causal intelligence.</h2>
                                              <p className="section-lead">
                                                CausalTwin exposes its causal investigation capabilities through the Model Context
                                                Protocol (MCP), allowing compatible AI clients to invoke structured tools, read
                                                causal graph resources, and follow auditable investigation prompts.
                                              </p>
                                            </div>
                                          </div>

                                          <div className="section-body">
                                            <div className="mcp-intro-grid">
                                              <div className="mcp-explain-box">
                                                <h3>What is MCP?</h3>
                                                <p>
                                                  Because both rise at the same time, standard monitoring makes cooling look like an
                                                  obvious fix. Changing the wrong variable improves the temperature reading without
                                                  preventing the failure.
                                                  Model Context Protocol (MCP) is a standard that allows AI applications to connect
                                                  to external tools and data sources. Instead of building a separate integration for
                                                  every AI application, an MCP server exposes capabilities through a common
                                                  interface.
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
                                            </div>
                                            <div className="mcp-explain-box">
                                              <h3>What CausalTwin adds</h3>
                                              <p>
                                                In the CausalTwin factory system, machine load raises temperature <em>and</em>{' '}
                                                drives vibration, pressure, and hidden internal stress. Internal stress is what
                                                causes failure.
                                                We built CausalTwin as an MCP server, making its causal investigation capabilities
                                                accessible to MCP-compatible AI clients over local stdio transport.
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
                                                  <div className="mcp-arch-layout">
                                                    <div className="mcp-stack" aria-label="Animated MCP architecture diagram">
                                                      {MCP_LAYERS.map((layer, index) => (
                                                        <div key={layer.id} style={{ width: '100%', display: 'grid', justifyItems: 'center' }}>
                                                          <button
                                                            key={step.id}
                                                            type="button"
                                                            role="tab"
                                                            aria-selected={isSelected}
                                                            className={`workflow-step ${isSelected ? 'active' : ''}`}
                                                            onClick={() => setActiveStepId(step.id)}
                                                            className={`mcp-layer-btn kind-${layer.kind} ${selectedMcpLayerId === layer.id ? 'active' : ''
                                                              }`}
                                                            onClick={() => setSelectedMcpLayerId(layer.id)}
                                                            onMouseEnter={() => setSelectedMcpLayerId(layer.id)}
                                                          >
                                                            <div className="step-top">
                                                              <span className="step-num">{step.num}</span>
                                                              <span className="step-icon" aria-hidden="true">
                                                                <Icon size={16} />
                                                              </span>
                                                              <div>
                                                                <strong>{layer.title}</strong>
                                                                <small>{layer.subtitle}</small>
                                                              </div>
                                                              <h3>{step.title}</h3>
                                                              <p>{step.summary}</p>
                                                              <span className="mcp-layer-tag">{layer.kind.toUpperCase()}</span>
                                                          </button>
                                                          );
                })}
                                                          {index < MCP_LAYERS.length - 1 && (
                                                            <div className="mcp-connector" aria-hidden="true" />
                                                          )}
                                                        </div>
                                                      ))}
                                                    </div>

                                                    <div className="step-detail-box" role="tabpanel" aria-live="polite">
                                                      <div>
                                                        <strong>
                                                          Step {activeStep.num} · {activeStep.title}
                                                        </strong>
                                                        <p>{activeStep.detail}</p>
                                                        <div className="mcp-side-panel">
                                                          <div className="mcp-inspector" aria-live="polite">
                                                            <span>Selected Component</span>
                                                            <h3>{selectedMcpLayer.title}</h3>
                                                            <p>{selectedMcpLayer.explanation}</p>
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
                                                          <div className="mcp-flow-box">
                                                            <h4>End-to-end query flow</h4>
                                                            <blockquote className="mcp-query-quote">
                                                              &ldquo;Why are machine failures increasing, and what should we change?&rdquo;
                                                            </blockquote>
                                                            <ul className="mcp-flow-list">
                                                              {MCP_QUERY_FLOW.map((step) => (
                                                                <li key={step}>{step}</li>
                                                              ))}
                                                            </ul>
                                                          </div>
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
                                                        <div className="mcp-boundary-note">
                                                          <strong>Architecture boundary:</strong> MCP is the integration and communication
                                                          layer. All causal discovery, identifiability checks, and effect estimation are
                                                          performed by CausalTwin&apos;s own Python engine—not by MCP or the AI client itself.
                                                        </div>
                                                    </section>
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
                                                {/* SECTION 05 — Explore the MCP tools */}
                                                <section id="mcp-tools" className="doc-section" aria-labelledby="s05-title">
                                                  <div className="section-header">
                                                    <span className="section-num">Section 05</span>
                                                    <div>
                                                      <h2 id="s05-title">Explore the MCP tools, resources, and prompts.</h2>
                                                      <p className="section-lead">
                                                        Every capability below is implemented in <code>src/causaltwin/mcp/server.py</code>{' '}
                                                        and backed by the in-memory <code>SessionRegistry</code>. Click any tool to inspect
                                                        its contract and example JSON interaction.
                                                      </p>
                                                    </div>
                                                  </div>

                                                  <div className="section-body">
                                                    <div className="experiment-controls" role="group" aria-label="Select intervention scenario">
                                                      {(Object.keys(EXPERIMENT_SCENARIOS) as ExperimentScenarioKey[]).map((key) => (
                                                        <div className="section-body">
                                                          <div className="mcp-explorer">
                                                            <div className="tool-list" role="tablist" aria-label="Registered MCP tools">
                                                              {MCP_TOOLS.map((tool) => (
                                                                <button
                                                                  key={key}
                                                                  key={tool.name}
                                                                  type="button"
                                                                  className={`exp-tab ${scenario === key ? 'active' : ''}`}
                                                                  onClick={() => setScenario(key)}
                                                                  role="tab"
                                                                  aria-selected={selectedToolName === tool.name}
                                                                  className={`tool-btn ${selectedToolName === tool.name ? 'active' : ''}`}
                                                                  onClick={() => setSelectedToolName(tool.name)}
                                                                >
                                                                  {EXPERIMENT_SCENARIOS[key].label}
                                                                  <code>{tool.name}</code>
                                                                  <small>{tool.stage}</small>
                                                                </button>
                                                              ))}
                                                            </div>

                                                            <div className="exp-spotlight">
                                                              <div className="exp-spotlight-head">
                                                                <h3>{currentExp.title}</h3>
                                                                <span>{currentExp.controlNote}</span>
                                                                <div className="tool-detail" role="tabpanel" aria-live="polite">
                                                                  <div className="tool-detail-head">
                                                                    <code>{selectedTool.name}</code>
                                                                    <span className="tool-stage-pill">{selectedTool.stage}</span>
                                                                  </div>

                                                                  <div className="exp-metrics-row">
                                                                    <div className="metric-box">
                                                                      <span>Average Temperature</span>
                                                                      <strong>{currentExp.temperature.toFixed(2)}°C</strong>
                                                                      <small>{currentExp.tempDelta}</small>
                                                                      <div className="tool-meta">
                                                                        <div>
                                                                          <b>What it does</b>
                                                                          <span>{selectedTool.plain}</span>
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
                                                                          <div>
                                                                            <b>Inputs</b>
                                                                            <span>{selectedTool.inputs}</span>
                                                                          </div>
                                                                          <div className="metric-box">
                                                                            <span>Mean Vibration</span>
                                                                            <strong>{currentExp.vibration.toFixed(2)} mm/s</strong>
                                                                            <small>Mechanical sensor</small>
                                                                            <div>
                                                                              <b>Returns</b>
                                                                              <span>{selectedTool.returns}</span>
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
                                                                              <div className="tool-io-grid">
                                                                                <div className="code-card">
                                                                                  <span>Example Request</span>
                                                                                  <pre>{selectedTool.exampleRequest}</pre>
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
                                                                                  <div className="code-card">
                                                                                    <span>Example Response</span>
                                                                                    <pre>{selectedTool.exampleResponse}</pre>
                                                                                  </div>
                                                                              </article>
                                                                            </div>
                                                                        </div>
                                                                      </div>

                                                                      <div className="takeaway-banner">
                                                                        <strong>&ldquo;Improving a symptom does not necessarily fix its cause.&rdquo;</strong>
                                                                        <span>
                                                                          The factory simulator isolates hidden internal stress from runtime discovery so
                                                                          causal methods must work from observable data alone.
                                                                        </span>
                                                                      </div>
                                                                      <div className="mcp-primitives-grid">
                                                                        <article className="primitive-card">
                                                                          <span>MCP Tools (9)</span>
                                                                          <h3>Actions an AI client can invoke</h3>
                                                                          <p>
                                                                            Execute telemetry loading, quality checks, regime comparison, discovery, SCM
                                                                            building, GAC identification, estimation, orchestration, or simulator runs.
                                                                          </p>
                                                                          <code>load_telemetry … investigate_failure</code>
                                                                        </article>

                                                                        <p className="sim-disclaimer">
                                                                          <ShieldAlert size={15} aria-hidden="true" />
                                                                          These figures come from CausalTwin&apos;s synthetic factory simulator (10,000 paired
                                                                          timesteps, seed 42), not real-world industrial equipment guarantees.
                                                                        </p>
                                                                      </div>
                                                                    </section>
                                                                    <article className="primitive-card">
                                                                      <span>MCP Resource (1)</span>
                                                                      <h3>Contextual graph information</h3>
                                                                      <p>
                                                                        Read-only JSON resource returning the registered PAG graph marks and PartialSCM
                                                                        provenance without exposing raw telemetry rows.
                                                                      </p>
                                                                      <code>
                                                                        causaltwin://datasets/&#123;dataset_id&#125;/reports/&#123;report_id&#125;/models/&#123;model_id&#125;/graph
                                                                      </code>
                                                                    </article>

                                                                    {/* 06 — Evidence and Limitations */}
                                                                    <section id="evidence" className="doc-section" aria-labelledby="evidence-title">
                                                                      <div className="section-header">
                                                                        <span className="section-num">06 — Evidence &amp; Limits</span>
                                                                        <div>
                                                                          <h2 id="evidence-title">CausalTwin can abstain when evidence falls short.</h2>
                                                                          <p className="section-intro">
                                                                            Rather than guessing a number when the graph is ambiguous or data is thin, the
                                                                            system enforces formal checks and reports why it abstained.
                                                                            <article className="primitive-card">
                                                                              <span>MCP Prompt (1)</span>
                                                                              <h3>Reusable investigation instructions</h3>
                                                                              <p>
                                                                                Guides the AI client through an evidence-first causal failure investigation using
                                                                                registered handles; retrieving the prompt does not execute tools.
                                                                              </p>
                                                                            </div>
                                                                            <code>investigate_industrial_failure</code>
                                                                          </article>
                                                                        </div>
                                                                      </div>
                                                                    </section>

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
                                                                        {/* SECTION 06 — Inside the causal engine */}
                                                                        <section id="engine" className="doc-section" aria-labelledby="s06-title">
                                                                          <div className="section-header">
                                                                            <span className="section-num">Section 06</span>
                                                                            <div>
                                                                              <h2 id="s06-title">Inside the causal engine.</h2>
                                                                              <p className="section-lead">
                                                                                An eight-stage pipeline converts raw observations into abstention-safe causal
                                                                                evidence. Click any stage to expand its plain-English explanation.
                                                                              </p>
                                                                            </div>
                                                                          </div>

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
                                                                          <div className="section-body">
                                                                            <div className="engine-flowchart">
                                                                              {ENGINE_PIPELINE_STAGES.map((stage, idx) => {
                                                                                const isOpen = openEngineStageId === stage.id;
                                                                                return (
                                                                                  <button
                                                                                    key={stage.id}
                                                                                    type="button"
                                                                                    className={`engine-node ${isOpen ? 'open' : ''}`}
                                                                                    aria-expanded={isOpen}
                                                                                    onClick={() => setOpenEngineStageId(isOpen ? '' : stage.id)}
                                                                                  >
                                                                                    <div className="engine-node-head">
                                                                                      <span className="engine-node-title">
                                                                                        <span className="engine-node-num">
                                                                                          {String(idx + 1).padStart(2, '0')}
                                                                                        </span>
                                                                                        {stage.label}
                                                                                      </span>
                                                                                      <span className="engine-node-term">
                                                                                        {stage.term}{' '}
                                                                                        {isOpen ? (
                                                                                          <ChevronUp size={14} style={{ verticalAlign: 'middle' }} />
                                                                                        ) : (
                                                                                          <ChevronDown size={14} style={{ verticalAlign: 'middle' }} />
                                                                                        )}
                                                                                      </span>
                                                                                    </div>
                                                                                    {isOpen && <p className="engine-node-body">{stage.plain}</p>}
                                                                                  </button>
                                                                                );
                                                                              })}
                                                                            </div>
                                                                          </div>
                                                                        </section>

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
                                                                        {/* SECTION 07 — The factory experiment */}
                                                                        <section id="experiment" className="doc-section" aria-labelledby="s07-title">
                                                                          <div className="section-header">
                                                                            <span className="section-num">Section 07</span>
                                                                            <div>
                                                                              <h2 id="s07-title">The factory experiment.</h2>
                                                                              <p className="section-lead">
                                                                                A factory machine is experiencing failures. Temperature is rising, and operators
                                                                                suspect inadequate cooling.
                                                                              </p>
                                                                            </div>
                                                                          </div>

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
                                                                      <div className="section-body">
                                                                        <div className="exp-meta-strip">
                                                                          <span className="exp-meta-pill">10,000 observations</span>
                                                                          <span className="exp-meta-pill">Random seed 42</span>
                                                                          <span className="exp-meta-pill">Regime change at observation 5,000</span>
                                                                        </div>

                                                                        <div className="honesty-callout">
                                                                          <strong>Honesty boundary:</strong> Validating the g-computation estimator on a
                                                                          correctly specified graph does not prove that observational causal discovery recovers
                                                                          the true graph in every regime or sample size. Unresolved PAG marks and abstentions
                                                                          are preserved in the output.
                                                                        </div>
                                                                        <div className="exp-tabs" role="group" aria-label="Select simulator scenario">
                                                                          {(Object.keys(EXPERIMENT_DETAILS) as ExperimentChoice[]).map((key) => (
                                                                            <button
                                                                              key={key}
                                                                              type="button"
                                                                              className={`exp-tab-btn ${experimentChoice === key ? 'active' : ''}`}
                                                                              onClick={() => setExperimentChoice(key)}
                                                                            >
                                                                              {EXPERIMENT_DETAILS[key].label}
                                                                            </button>
                                                                          ))}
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
                                                                            <div className="exp-focus-card" aria-live="polite">
                                                                              <strong style={{ fontSize: 14, color: 'var(--cyan)' }}>{activeExp.label}</strong>
                                                                              <div className="exp-triad">
                                                                                <div className="triad-cell">
                                                                                  <small>Observed behaviour</small>
                                                                                  <strong>{activeExp.observed}</strong>
                                                                                  <span>Synthetic baseline telemetry</span>
                                                                                </div>
                                                                                <div className="triad-cell">
                                                                                  <small>Simulated intervention</small>
                                                                                  <strong>{activeExp.intervention}</strong>
                                                                                  <span>Paired seed simulator run</span>
                                                                                </div>
                                                                                <div className="triad-cell">
                                                                                  <small>Resulting outcome</small>
                                                                                  <strong>{activeExp.outcome}</strong>
                                                                                  <span>Measured simulator delta</span>
                                                                                </div>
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
            <div className="exp-side-by-side">
              <article className="exp-card">
                <span className="exp-badge warn">Experiment A · Increase Cooling</span>
                <h3>Coolant setpoint → 35.0 L/min</h3>
                <p>Average temperature drops from 69.74°C to 61.17°C, while failure stays flat.</p>
                <div className="bar-list">
                  <div>
                    <div className="bar-head">
                      <span>Average temperature (69.74°C → 61.17°C)</span>
                      <b>61.17°C</b>
                    </div>
                    <div className="bar-track">
                      <div className="bar-fill temp" style={{ width: '61.2%' }} />
                    </div>
                  </div>
                  <div>
                    <div className="bar-head">
                      <span>Failure rate (14.01% → 14.01%)</span>
                      <b>14.01%</b>
                    </div>
                    <div className="bar-track">
                      <div className="bar-fill fail-bad" style={{ width: '100%' }} />
                    </div>
                  </div>
                </div>
              ))}
                <p className="exp-conclusion">
                  Conclusion: Temperature improved, but the simulated failure rate did not.
                </p>
              </article>

              <article className="exp-card effective">
                <span className="exp-badge ok">Experiment B · Reduce Machine Load</span>
                <h3>Machine-load intervention → 0.30</h3>
                <p>Reducing load addresses internal stress and drops failure from 14.01% to 0.15%.</p>
                <div className="bar-list">
                  <div>
                    <div className="bar-head">
                      <span>Average temperature (69.74°C → 50.32°C)</span>
                      <b>50.32°C</b>
                    </div>
                    <div className="bar-track">
                      <div className="bar-fill temp" style={{ width: '50.3%' }} />
                    </div>
                  </div>
                  <div>
                    <div className="bar-head">
                      <span>Failure rate (14.01% → 0.15%)</span>
                      <b>0.15%</b>
                    </div>
                    <div className="bar-track">
                      <div className="bar-fill fail-good" style={{ width: '2%' }} />
                    </div>
                  </div>
                </div>
                <p className="exp-conclusion">
                  Conclusion: In this simulator experiment, reducing machine load substantially
                  reduced failures.
                </p>
              </article>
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
            <div className="sim-warning">
              <AlertTriangle size={17} aria-hidden="true" />
              <span>
                These are synthetic simulator results, not guarantees about real industrial
                equipment.
              </span>
            </div>
          </div>
        </section>

        {/* SECTION 08 — Evidence, validation and limitations */}
        <section id="evidence" className="doc-section" aria-labelledby="s08-title">
          <div className="section-header">
            <span className="section-num">Section 08</span>
            <div>
              <h2 id="s08-title">Evidence, validation and limitations.</h2>
              <p className="section-lead">
                CausalTwin treats transparency and abstention as first-class outputs rather than
                forcing unsupported causal estimates.
              </p>
            </div>
          </div>

          <div className="section-body">
            <div className="evidence-list">
              {EVIDENCE_ITEMS.map((item) => {
                const isOpen = openEvidenceId === item.id;
                return (
                  <button
                    key={item.id}
                    type="button"
                    className={`evidence-item ${isOpen ? 'open' : ''}`}
                    aria-expanded={isOpen}
                    onClick={() => setOpenEvidenceId(isOpen ? '' : item.id)}
                  >
                    <div className="evidence-head">
                      <b>{item.title}</b>
                      <span>{item.summary}</span>
                    </div>
                    {isOpen && <p className="evidence-detail">{item.detail}</p>}
                  </button>
                );
              })}
            </div>
          </div>
        </section>

        {/* SECTION 09 — Technology and architecture */}
        <section id="technology" className="doc-section" aria-labelledby="s09-title">
          <div className="section-header">
            <span className="section-num">Section 09</span>
            <div>
              <h2 id="s09-title">Technology and architecture.</h2>
              <p className="section-lead">
                Grouped by system layer—connecting Python causal inference with web APIs and MCP.
              </p>
            </div>
          </div>

          <div className="section-body tech-diagram">
            {TECH_ARCHITECTURE_GROUPS.map((grp) => (
              <div key={grp.group} className="tech-group-row">
                <div>
                  <b>{grp.group}</b>
                  <small>{grp.role}</small>
                </div>
                <div className="tech-tags">
                  {grp.items.map((tech) => (
                    <span key={tech} className="tech-tag">
                      {tech}
                    </span>
                  ))}
                </div>
              </div>
            ))}
          </div>
        </section>

        {/* SECTION 10 — Explore the project */}
        <section id="explore" className="doc-section" aria-labelledby="s10-title">
          <div className="section-header">
            <span className="section-num">Section 10</span>
            <div>
              <h2 id="s10-title">
                CausalTwin connects causal intelligence with the AI tools developers already use.
              </h2>
              <p className="section-lead">
                Inspect the source repository, documentation, and project resource archive.
              </p>
            </div>
          </div>

            <div className="section-body explore-grid">
          <div className="section-body">
            <div className="explore-grid">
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
                    Source code for the causal engine, synthetic simulator, FastAPI backend, React
                    app, and MCP stdio server.
                  </p>
                </div>
                <span className="explore-link">
                  Open on GitHub <ExternalLink size={14} aria-hidden="true" />
                <span className="explore-cta">
                  Open GitHub <ExternalLink size={13} aria-hidden="true" />
                </span>
              </a>

              <a
                className="explore-card"
                href="https://drive.google.com/drive/folders/1rKU9eJPFLCEoW-YnIZ-jnAAM05pObubZ"
                href="https://github.com/imrohit44/causaltwin#readme"
                target="_blank"
                rel="noopener noreferrer"
              >
                <div>
                  <h3>Project Resources (Drive)</h3>
                  <h3>Documentation</h3>
                  <p>
                    Shared Google Drive folder containing project presentation materials, artifacts,
                    and supporting demonstration resources.
                    Installation, Claude Desktop / Cursor MCP configuration, and verification
                    instructions in README.md and JUDGE_DEMO.md.
                  </p>
                </div>
                <span className="explore-link">
                  <FolderOpen size={14} aria-hidden="true" /> Open Drive Folder{' '}
                  <ExternalLink size={14} aria-hidden="true" />
                <span className="explore-cta">
                  Read Docs <ExternalLink size={13} aria-hidden="true" />
                </span>
              </a>

              <a
                className="explore-card"
                href="https://github.com/imrohit44/causaltwin#readme"
                href="https://drive.google.com/drive/folders/1rKU9eJPFLCEoW-YnIZ-jnAAM05pObubZ"
                target="_blank"
                rel="noopener noreferrer"
              >
                <div>
                  <h3>Documentation &amp; Local Demo</h3>
                  <h3>Google Drive Resources</h3>
                  <p>
                    Step-by-step setup in <code>README.md</code> and <code>JUDGE_DEMO.md</code> for
                    running the FastAPI server, React frontend, and local MCP stdio server.
                    Shared folder with project presentation materials, demonstration artifacts, and
                    supporting documents.
                  </p>
                </div>
                <span className="explore-link">
                  Read Project Docs <ExternalLink size={14} aria-hidden="true" />
                <span className="explore-cta">
                  <FolderOpen size={13} aria-hidden="true" /> Open Drive{' '}
                  <ExternalLink size={13} aria-hidden="true" />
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
            <div className="summary-arch" aria-label="Final architecture summary">
              <span>AI Client</span>
              <ArrowRight size={13} aria-hidden="true" />
              <span className="mcp-hi">MCP Server (9 Tools · 1 Resource · 1 Prompt)</span>
              <ArrowRight size={13} aria-hidden="true" />
              <span>FCI / KCI + PAG-GAC + G-Computation</span>
              <ArrowRight size={13} aria-hidden="true" />
              <span>Evidence &amp; Abstentions</span>
            </div>
          </div>
                                                                          </section>
                                                                        </main>

                                                                        <footer className="doc-footer">
                                                                          <span>CausalTwin · Dark Technical Documentary (Research Prototype)</span>
                                                                          <a href="#problem">Back to top ↑</a>
                                                                        </footer>
                                                                    </div>
                                                                    );
}
