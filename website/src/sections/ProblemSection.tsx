import { ArrowRight, CircleHelp, GitBranch, Network, ShieldAlert } from 'lucide-react';
import { InfoCallout, SectionHeader } from '../components/Documentation';

export default function ProblemSection() {
  return <section id="problem" className="content-section documentation-section problem-documentation" aria-labelledby="problem-title">
    <SectionHeader number="01 — THE PROBLEM" title="Alerts locate a deviation. They do not explain it." intro="Industrial monitoring answers whether a signal crossed a limit or changed. Root-cause investigation asks a harder question: which changes could explain the failure, under which assumptions, and what evidence supports changing them?" />

    <div className="problem-explainer">
      <article className="problem-narrative">
        <h3>Detection and explanation are different jobs.</h3>
        <p>A threshold alarm is useful for timely response: vibration is above a limit, pressure is falling, or a failure indicator has activated. But a threshold does not tell an engineer whether the signal is a cause, a consequence, a symptom, or a co-occurring measurement.</p>
        <p>Many signals can change together because an operating condition changed. A rule that ranks the largest deviations may point to a sensor that is easy to observe while missing a less visible driver. Root-cause analysis therefore needs more than the order in which alarms appeared or the strength of a pairwise correlation.</p>
        <InfoCallout label="Illustrative example" tone="caution">
          <p>Suppose a plant records higher temperature and more failures during high-load periods. Temperature and failure move together, but load could influence both. Temperature could also be an intermediate symptom, or another unmeasured condition could affect the two readings. The observations alone do not decide among these explanations.</p>
        </InfoCallout>
      </article>

      <figure className="confounding-figure">
        <div className="figure-heading"><span>ILLUSTRATIVE STRUCTURES</span><span>Not a discovered project graph</span></div>
        <div className="causal-sketch" role="img" aria-label="Three possible explanations for associated temperature and failure: load points to both; load points to temperature which points to failure; or an unobserved factor points to both temperature and failure.">
          <div className="sketch-row"><span className="sketch-label">Common cause</span><div className="sketch-graph"><div className="sketch-path"><b>Load</b><i>→</i><b>Temperature</b></div><div className="sketch-path"><b>Load</b><i>→</i><b>Failure</b></div></div></div>
          <div className="sketch-row"><span className="sketch-label">Indirect path</span><div className="sketch-graph"><div className="sketch-path"><b>Load</b><i>→</i><b>Temperature</b><i>→</i><b>Failure</b></div></div></div>
          <div className="sketch-row"><span className="sketch-label">Unmeasured factor</span><div className="sketch-graph"><div className="sketch-path"><b className="hidden-node">Unobserved</b><i>→</i><b>Temperature</b></div><div className="sketch-path"><b className="hidden-node">Unobserved</b><i>→</i><b>Failure</b></div></div></div>
        </div>
        <figcaption>These are alternative causal stories that can produce similar observed association. The diagram is explanatory, not output from CausalTwin.</figcaption>
      </figure>
    </div>

    <div className="problem-principles">
      <article><span><CircleHelp size={16}/></span><div><h3>Correlation does not choose a cause</h3><p>Two variables can covary because one affects the other, because a third variable affects both, or because of a more complex network. Correlation describes a pattern in data; it does not by itself identify the direction or mechanism.</p></div></article>
      <article><span><GitBranch size={16}/></span><div><h3>Paths can be indirect</h3><p>A variable may affect an outcome through intermediate variables. An edge in a discovered graph is not necessarily a direct physical mechanism, and a missing or unresolved edge is not proof that an effect is zero.</p></div></article>
      <article><span><ShieldAlert size={16}/></span><div><h3>Interventions need a defensible target</h3><p>Changing a correlated sensor reading may not change the failure process. Causal identification and data-support checks help determine whether an effect estimate is warranted; abstention keeps unsupported answers from looking certain.</p></div></article>
    </div>

    <div className="implemented-example">
      <div className="implemented-example-heading"><Network size={16}/><span>IMPLEMENTED SYNTHETIC DEMONSTRATION</span></div>
      <p>The repository’s factory simulator supplies a concrete red-herring example: temperature and failure are observationally associated, while the simulator intervention evidence shows that cooling can lower temperature without materially changing measured failure rates. A machine-load change can lower measured failure rates in that simulator.</p>
      <p>Those intervention outcomes come from controlled runs of the synthetic simulator. They are not conclusions proved by observational discovery and are not guarantees about real equipment.</p>
      <a href="#factory-demonstration">Factory demonstration details <ArrowRight size={14}/></a>
    </div>
  </section>;
}
