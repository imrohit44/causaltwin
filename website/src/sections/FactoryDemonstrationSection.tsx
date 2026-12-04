import { ArrowDown, ArrowRight, Eye, EyeOff } from 'lucide-react';
import { InfoCallout, SectionHeader } from '../components/Documentation';

function GroundTruthDiagram() {
  return <figure className="factory-graph-figure">
    <figcaption><span>SIMULATOR GROUND TRUTH · STRUCTURAL DAG</span><span>Dashed node = hidden state</span></figcaption>
    <div className="factory-graph-scroll">
      <svg className="factory-graph" viewBox="0 0 980 330" role="img" aria-labelledby="factory-graph-title factory-graph-desc">
        <title id="factory-graph-title">Factory simulator ground-truth causal graph</title>
        <desc id="factory-graph-desc">Machine load setpoint causes machine load. Coolant setpoint causes coolant flow. Machine load and coolant flow cause temperature. Machine load causes vibration and pressure. Machine load, vibration, and pressure cause hidden internal stress, which causes failure. Temperature has no path to failure in this simulator ground truth. The coolant-to-temperature effect coefficient changes at the simulated regime transition.</desc>
        <defs><marker id="factory-arrow" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="6" markerHeight="6" orient="auto-start-reverse"><path d="M 0 0 L 10 5 L 0 10 z" fill="#607968" /></marker></defs>
        <g className="factory-edges" fill="none" stroke="#718879" strokeWidth="1.5" markerEnd="url(#factory-arrow)">
          <path d="M160 76 L215 76" /><path d="M160 248 L215 248" />
          <path d="M355 76 L425 76" /><path d="M355 248 C390 248 395 106 425 92" />
          <path d="M355 76 C390 76 395 164 425 164" /><path d="M355 98 C375 160 380 245 425 252" />
          <path d="M355 54 C430 14 560 14 650 142" />
          <path d="M565 164 L625 164" /><path d="M565 252 C595 252 600 183 625 183" />
          <path d="M775 165 L835 165" />
        </g>
        <g className="factory-node"><rect x="25" y="54" width="135" height="44" rx="3"/><text x="92" y="73">Machine load</text><text x="92" y="88" className="node-subtitle">setpoint</text></g>
        <g className="factory-node"><rect x="25" y="226" width="135" height="44" rx="3"/><text x="92" y="245">Coolant</text><text x="92" y="260" className="node-subtitle">setpoint</text></g>
        <g className="factory-node"><rect x="215" y="54" width="140" height="44" rx="3"/><text x="285" y="80">Machine load</text></g>
        <g className="factory-node"><rect x="215" y="226" width="140" height="44" rx="3"/><text x="285" y="252">Coolant flow</text></g>
        <g className="factory-node"><rect x="425" y="54" width="140" height="44" rx="3"/><text x="495" y="80">Temperature</text></g>
        <g className="factory-node"><rect x="425" y="142" width="140" height="44" rx="3"/><text x="495" y="168">Vibration</text></g>
        <g className="factory-node"><rect x="425" y="230" width="140" height="44" rx="3"/><text x="495" y="256">Pressure</text></g>
        <g className="factory-node hidden-node"><rect x="625" y="142" width="150" height="44" rx="3"/><text x="700" y="161">Internal stress</text><text x="700" y="176" className="node-subtitle">hidden simulator state</text></g>
        <g className="factory-node"><rect x="835" y="142" width="110" height="44" rx="3"/><text x="890" y="168">Failure</text></g>
      </svg>
    </div>
    <div className="factory-regime-note"><ArrowDown size={14} /><span><b>Coolant flow → temperature coefficient:</b> 0.85 before timestep 5000; 0.45 from timestep 5000 onward. Other listed structural relationships remain the same in the configured simulator.</span></div>
    <p className="figure-caption">This is ground truth available to the simulator and offline evaluation. The runtime discovery engine receives only observable columns and does not use this graph to orient its output.</p>
  </figure>;
}

const observableVariables = [
  ['machine_load_setpoint', 'fraction', 'Actionable input'],
  ['machine_load', 'fraction', 'Measured operating variable'],
  ['coolant_setpoint', 'L/min', 'Actionable input'],
  ['coolant_flow', 'L/min', 'Measured operating variable'],
  ['temperature', 'degC', 'Measured sensor'],
  ['vibration', 'mm/s RMS', 'Measured sensor'],
  ['pressure', 'bar', 'Measured sensor'],
  ['failure', 'binary', 'Measured outcome'],
];

export default function FactoryDemonstrationSection() {
  return <section id="factory-demonstration" className="content-section documentation-section factory-documentation" aria-labelledby="factory-title">
    <SectionHeader number="06 — FACTORY DEMONSTRATION" title="A controlled example with separate truth and observations." intro="The built-in factory is simulated, not measured at a real plant. Its known data-generating rules make it possible to compare simulator truth with what discovery returns from observed telemetry." />
    <nav className="workflow-toc factory-toc" aria-label="Factory demonstration contents"><b>ON THIS PAGE</b><a href="#factory-scenario"><span>01</span>Scenario and variables</a><a href="#factory-ground-truth"><span>02</span>Simulator ground truth</a><a href="#factory-evidence"><span>03</span>Evidence paths</a><a href="#factory-learning"><span>04</span>What the demo teaches</a></nav>

    <section id="factory-scenario" className="factory-subsection">
      <div className="factory-subheading"><span>SCENARIO</span><h3>One synthetic machine, eight observable columns.</h3></div>
      <p>The default configuration generates 10,000 ordered observations with seed 42. Each row is one simulator timestep. Load setpoints are sampled from a clipped normal distribution; coolant setpoints begin in a configured uniform range and occasionally change. Actuator tracking, sensor noise, bounds, and the failure process generate the other values.</p>
      <div className="factory-variable-table-wrap"><table className="factory-variable-table"><thead><tr><th>Observable variable</th><th>Unit or type</th><th>Role in the demo</th></tr></thead><tbody>{observableVariables.map(([name, unit, role]) => <tr key={name}><th scope="row"><code>{name}</code></th><td>{unit}</td><td>{role}</td></tr>)}</tbody></table></div>
      <div className="visibility-row"><span><Eye size={14} /> Observable data returned to discovery</span><span><EyeOff size={14} /> Hidden simulator state: <code>internal_stress</code></span></div>
      <p className="factory-small-note">The simulator also retains <code>failure_probability</code>, <code>coolant_coefficient</code>, regime labels, and timestep metadata in a separate ground-truth state. These fields are not ordinary telemetry columns.</p>
      <details className="factory-equation-details"><summary>Default observation-generation equations and parameters</summary><div className="factory-equation-table-wrap"><table className="factory-equation-table"><tbody>
        <tr><th>Load setpoint</th><td><code>clip(Normal(0.60, 0.20), 0.10, 1.00)</code></td></tr>
        <tr><th>Coolant setpoint</th><td>Starts as <code>Uniform(10, 35)</code>; each later step has probability <code>0.015</code> of choosing a new value in that range; actuator bounds are 5–40 L/min.</td></tr>
        <tr><th>Machine load / coolant flow</th><td><code>clip(setpoint + Normal(0, noise), operating bounds)</code>; tracking gain is 1.0, with noise standard deviation 0.03 load and 0.25 L/min coolant.</td></tr>
        <tr><th>Temperature</th><td><code>clip(45 + 65 × load − c(t) × coolant_flow + Normal(0, 0.75), 20, 115)</code> °C.</td></tr>
        <tr><th>Vibration / pressure</th><td><code>clip(0.60 + 5.50 × load + Normal(0, 0.12), 0.1, 8.5)</code> mm/s RMS; <code>clip(35 + 110 × load + Normal(0, 0.50), 10, 180)</code> bar.</td></tr>
        <tr><th>Hidden stress / failure</th><td><code>stress = max(0, 2.50 × load + 0.55 × vibration + pressure/100 + Normal(0, 0.25))</code>; <code>p = sigmoid(−2.80 + 1.60 × (stress − 4.80))</code>, then <code>failure ~ Bernoulli(p)</code>.</td></tr>
      </tbody></table></div><p className="factory-equation-footnote">Here <code>Normal(mean, sd)</code> denotes a normal draw and <code>clip(value, low, high)</code> bounds it. Values shown are defaults from the checked-in simulator configuration; the simulator is configurable.</p></details>
    </section>

    <section id="factory-ground-truth" className="factory-subsection">
      <div className="factory-subheading"><span>SIMULATOR STRUCTURE</span><h3>Load connects sensors and the hidden failure mechanism.</h3></div>
      <p>The diagram below is derived from the simulator’s ground-truth parent relationships. A ground-truth arrow is not a claim that the discovery algorithm necessarily returned that directed edge.</p>
      <GroundTruthDiagram />
      <div className="factory-equations">
        <article><h4>Observable mechanisms</h4><p><code>machine_load_setpoint → machine_load</code> and <code>coolant_setpoint → coolant_flow</code> include tracking noise and clipping. Temperature combines ambient level, load, coolant flow, and noise.</p><p>Vibration and pressure also depend on machine load, with sensor noise and configured bounds.</p></article>
        <article><h4>Hidden failure mechanism</h4><p>Internal stress is the non-negative noisy combination of load, vibration, and scaled pressure. The simulator converts stress through a logistic probability, then samples the binary failure observation from a Bernoulli distribution.</p><p>Temperature is not a parent of internal stress or failure in this simulator’s specified graph.</p></article>
      </div>
    </section>

    <InfoCallout label="Why temperature can mislead" tone="caution"><p>In the simulator, machine load raises temperature and also feeds the vibration and pressure paths into hidden internal stress and failure. Load can therefore make temperature and failure move together even though temperature itself has no directed path to failure in the specified ground truth. This explains the synthetic red-herring example; it is not a general claim about real machines.</p></InfoCallout>

    <section id="factory-evidence" className="factory-subsection factory-evidence-section">
      <div className="factory-subheading"><span>FROM DATA TO COMPARISON</span><h3>Five evidence types stay separate.</h3></div>
      <p><code>POST /api/investigations</code> runs the existing orchestration for a registered dataset and selected treatment/outcome. It performs data-quality checks, optional caller-specified regime comparison, windowed graph discovery, PartialSCM construction, PAG-GAC identification, and estimation only when requested and permitted by the safeguards. Its default discovery configuration is FCI/KCI; a caller may select the supported PC/Fisher-Z baseline. Discovery sees observable columns only.</p>
      <div className="evidence-lanes">
        <article><span>01 · SIMULATOR GROUND TRUTH</span><p>The structural equations and latent state above are held separately for simulator operation and offline evaluation.</p></article>
        <ArrowRight aria-hidden="true" />
        <article><span>02 · OBSERVABLE INPUT</span><p><code>GET /api/demo/dataset</code> registers only the eight observable columns and returns dataset ID, seed, and the known change position as simulator metadata.</p></article>
        <ArrowRight aria-hidden="true" />
        <article><span>03 · DISCOVERED GRAPH</span><p>FCI/KCI or the PC/Fisher-Z baseline analyze observable telemetry. The returned PAG/CPDAG marks and uncertainty are the discovery result—not simulator truth.</p></article>
      </div>
      <div className="evidence-lanes evidence-lanes-outcomes">
        <article><span>04 · OBSERVATIONAL ESTIMATE</span><p>The integrated investigation identifies before estimation. It may skip or abstain; a numeric result is reported only if its gates pass.</p></article>
        <ArrowRight aria-hidden="true" />
        <article><span>05 · SIMULATOR INTERVENTION</span><p><code>POST /api/interventions/simulate</code> reruns the simulator at baseline and one specified setpoint, using matched random streams, then reports measured synthetic outcomes.</p></article>
      </div>
      <div className="factory-workflow-strip" aria-label="Factory demo workflow"><span>GET /api/demo/dataset</span><ArrowRight /><span>Inspect monitoring</span><ArrowRight /><span>POST /api/investigations</span><ArrowRight /><span>POST /api/interventions/simulate</span></div>
      <div className="factory-intervention-examples">
        <div><b>Coolant setpoint</b><p>Changes coolant flow and temperature. Because temperature is outside the simulator’s failure mechanism, the matched simulator comparison can show temperature moving while failure observations stay unchanged.</p></div>
        <div><b>Machine-load setpoint</b><p>Changes machine load, which feeds vibration, pressure, and internal stress. The simulator comparison can show downstream failure-rate changes. The endpoint only accepts these two declared simulator controls and validates their configured bounds.</p></div>
      </div>
    </section>

    <section id="factory-learning" className="factory-subsection">
      <div className="factory-subheading"><span>WHAT TO TAKE AWAY</span><h3>The demonstration teaches evidence discipline.</h3></div>
      <ul className="factory-learning-list"><li>Association in telemetry is a prompt for investigation, not proof of a direct cause.</li><li>Ground truth is available for the synthetic simulator but is isolated from runtime discovery.</li><li>An observational estimate requires its own identification and support checks.</li><li>A simulator intervention measures what this configured synthetic system does under a changed input; it is not a real-world prediction.</li><li>Unresolved graph marks and estimator abstentions should remain visible rather than being replaced with confident directions or zero effects.</li></ul>
    </section>
    <InfoCallout label="Demonstration limits"><p>The simulator encodes its causal structure by construction, including the latent stress mechanism and a parameter change at timestep 5000. Its results cannot establish real-world reliability, causal discovery accuracy, or transfer to another machine. The known regime boundary is simulator metadata; monitoring evidence does not by itself prove a mechanism changed.</p></InfoCallout>
    <p className="factory-crosslinks">Related: <a href="#architecture">Architecture</a> <ArrowRight size={12} /> <a href="#how-it-works">How It Works</a> <ArrowRight size={12} /> <a href="#core-concepts">Core Concepts</a>.</p>
  </section>;
}
