import { useState } from 'react';
import { ArrowRight, BookOpenCheck, Network } from 'lucide-react';
import { ConceptCard, InfoCallout, SectionHeader, type Concept } from '../components/Documentation';

const concepts: Concept[] = [
  {
    id: 'concept-correlation-causation', title: 'Correlation and causation', status: 'Implemented',
    meaning: <>Correlation describes how variables vary together. Causation asks what would change if one variable were deliberately set to a different value.</>,
    technical: <>An observed association is a property of the recorded joint distribution. A causal effect compares outcome distributions under interventions, and needs assumptions beyond the association itself.</>,
    why: <>The product reports observational diagnostics and causal conclusions separately. A discovered edge is not automatically a physical mechanism or intervention effect.</>,
    example: <>Temperature can rise alongside failures because both track load. A simulator cooling run is a different evidence source from the observed temperature/failure association.</>,
  },
  {
    id: 'concept-confounding', title: 'Confounding variables', status: 'Implemented',
    meaning: <>A confounder is a common cause that can make a treatment and outcome appear related, even when their observed association does not equal the treatment’s causal effect.</>,
    technical: <>In a causal graph, a common cause has paths into both the treatment and outcome. Adjustment can address confounding only when an appropriate set is supported by the graph and assumptions.</>,
    why: <>FCI is selected where latent confounding may be present; PAG-GAC checks adjustment identification while preserving uncertainty. The estimator also retains support and assumption safeguards.</>,
    example: <>In an illustrative plant, a production schedule could raise both machine load and heat. Comparing hot and cool readings without accounting for operating conditions could mix these influences.</>,
  },
  {
    id: 'concept-conditional-independence', title: 'Conditional independence', status: 'Implemented',
    meaning: <>Two variables are conditionally independent given a third set when learning the first variable’s value gives no additional distributional information about the second once the conditioning values are known.</>,
    technical: <>Written <code>X ⟂ Y | Z</code>: X is independent of Y conditional on Z. Constraint-based discovery tests such relations to remove or retain candidate adjacencies and orient some graph endpoints under algorithmic rules.</>,
    why: <>FCI/KCI and PC/Fisher-Z use conditional-independence tests as discovery inputs. A test result is finite-sample evidence, not a guarantee that independence is true.</>,
    example: <>If load and temperature are associated overall but their association changes after conditioning on operating load, the conditional pattern can constrain graph candidates.</>,
  },
  {
    id: 'concept-dag', title: 'Directed acyclic graphs (DAGs)', status: 'Partially supported',
    meaning: <>A DAG uses arrows to represent a proposed direction of influence and has no directed cycle: following arrows cannot lead back to the starting variable.</>,
    technical: <>A causal DAG encodes a factorization and conditional-independence assumptions. It is one fully specified graph; uncertain discovery results may instead be represented by a PAG or CPDAG.</>,
    why: <>The generic what-if provider requires a fully directed acyclic graph for the mechanisms it models. The discovery engine does not turn every result into a DAG.</>,
    example: <>A model might contain load → temperature → failure. That ordering is a modeling claim; it is not created merely by placing the variables in that order on screen.</>,
  },
  {
    id: 'concept-pag', title: 'Partially ancestral graphs (PAGs)', status: 'Implemented',
    meaning: <>A PAG represents a set of causal graphs compatible with observed conditional-independence information when latent variables may exist. Some directions can remain unknown.</>,
    technical: <>Endpoints carry marks: a tail, arrowhead, or circle. For example, <code>o-o</code> leaves both endpoints unresolved; <code>o-&gt;</code> has a circle at one end; <code>&lt;-&gt;</code> has arrowheads at both ends. These are not interchangeable with a fully directed arrow.</>,
    why: <>The FCI track returns PAG endpoint marks. CausalTwin preserves them in reports, uses them in PAG-GAC, and abstains from generic simulation when the graph is not a supported directed DAG.</>,
    example: <>A circle at temperature on an edge with failure means the corresponding endpoint remains unresolved under the returned graph—not that temperature is a confirmed cause.</>,
  },
  {
    id: 'concept-cpdag', title: 'CPDAGs and unresolved directions', status: 'Implemented',
    meaning: <>A CPDAG represents a class of directed acyclic graphs with the same observational equivalence structure. Directed edges are fixed within the class; undirected edges leave orientation unresolved.</>,
    technical: <>PC/Fisher-Z returns CPDAG-style marks. An undirected <code>---</code> is not a directed effect. CausalTwin’s PAG-GAC routine requires PAG endpoints and rejects graphs containing unsupported undirected edges.</>,
    why: <>Keeping CPDAG semantics intact prevents the UI or estimator from inventing directions simply to make a graph look complete.</>,
    example: <>If PC returns <code>load --- temperature</code>, the output does not establish whether load influences temperature or temperature influences load.</>,
  },
  {
    id: 'concept-fci-pc', title: 'FCI and PC discovery algorithms', status: 'Implemented',
    meaning: <>FCI and PC are constraint-based methods that use conditional-independence tests to narrow graph structures.</>,
    technical: <>The current FCI path uses KCI and returns PAG marks while allowing latent confounding in its assumptions. The PC baseline uses Fisher’s Z and assumes causal sufficiency; it returns a CPDAG-style graph. These tracks differ in assumptions and representation.</>,
    why: <>Both methods are available for discovery in factory/generic workflows where their input requirements are met. Their outputs should not be ranked as if they had identical assumptions or variable sets.</>,
    example: <>The generic API offers <code>fci_kci</code> or <code>pc_fisherz</code>. Its type checks reject categories/counts rather than silently encoding them for these tests.</>,
  },
  {
    id: 'concept-kci-fisher-z', title: 'KCI and Fisher’s Z tests', status: 'Implemented',
    meaning: <>These are statistical tests used to evaluate conditional-independence hypotheses during discovery.</>,
    technical: <>KCI is a kernel-based conditional-independence test and can represent nonlinear dependence subject to its finite-sample behavior and settings. Fisher’s Z transforms a partial correlation for a continuous, approximately Gaussian linear test setting.</>,
    why: <>CausalTwin pairs FCI with KCI and PC with Fisher’s Z in its supported configurations. The selected test and settings are retained as discovery provenance.</>,
    example: <>Two sensors may have little marginal correlation but become dependent after conditioning on load. The selected test is used to assess that conditional relation.</>,
  },
  {
    id: 'concept-discovery-estimation', title: 'Causal discovery versus effect estimation', status: 'Implemented',
    meaning: <>Discovery asks which graph structures fit statistical patterns under assumptions. Effect estimation asks for a numerical contrast for a chosen treatment and outcome.</>,
    technical: <>Discovery returns graph structure and uncertainty. Estimation requires a defined estimand, identification conditions, suitable data support, and a model for the outcome contrast.</>,
    why: <>The investigation API reports identification and estimation as separate stages. A graph edge or an identified effect is not itself a numerical estimate.</>,
    example: <>A graph may permit total-effect identification for a treatment/outcome pair, but the estimator can still abstain because support or regime checks fail.</>,
  },
  {
    id: 'concept-intervention-do', title: 'Intervention and the do-operator', status: 'Partially supported',
    meaning: <>An intervention means actively setting a variable, rather than merely selecting records where it happened to have a particular value.</>,
    technical: <>The notation <code>P(Y | do(X = x))</code> means the distribution of outcome Y when X is externally set to x. P denotes a probability distribution; Y is the outcome; X is the set variable; x is its chosen value; and “do” distinguishes setting from observing.</>,
    why: <>Factory simulation can execute a synthetic control change. Generic model-based what-if uses fitted mechanisms and graph constraints; it is not a physical intervention study.</>,
    example: <>Filtering historical rows to periods with low load estimates an observational conditional pattern. Setting load in the simulator is an intervention in that simulator.</>,
  },
  {
    id: 'concept-evidence-types', title: 'Observational and interventional effects', status: 'Implemented',
    meaning: <>An observational effect estimate uses recorded data under a causal model and identification assumptions. An interventional result comes from actively setting a treatment in an experiment or simulator.</>,
    technical: <>Observational estimation targets a causal contrast only when identification and estimator conditions hold. A simulator contrast measures that simulator’s response under its configured data-generating process.</>,
    why: <>CausalTwin labels these evidence sources separately and does not present a fitted observational model output as an executed experiment.</>,
    example: <>The synthetic factory experiment’s cooling result is a measured simulator outcome. The temperature/failure association is an observational diagnostic. They answer different questions.</>,
  },
  {
    id: 'concept-regimes', title: 'Regime shifts and non-stationarity', status: 'Implemented',
    meaning: <>A regime shift is a change in the observed operating distribution over time. A relationship measured in one period may not describe another period.</>,
    technical: <>Stationarity assumptions concern whether relevant data-generating properties remain sufficiently stable for the analysis. A detected distribution shift does not prove which mechanism changed or why.</>,
    why: <>CausalTwin can compare explicitly selected windows and carries boundary/window metadata. Estimation and simulation may require an explicit single-regime confirmation; monitoring alone does not provide that confirmation.</>,
    example: <>The built-in simulator records a known operating-condition boundary at timestep 5000. That metadata describes simulator ground truth, not a causal mechanism change inferred from monitoring.</>,
  },
  {
    id: 'concept-hidden-observed', title: 'Observed and hidden variables', status: 'Implemented',
    meaning: <>Observed variables are recorded in the dataset. Hidden variables influence the system but are not available as measured columns.</>,
    technical: <>FCI can represent uncertainty consistent with latent confounding without adding a hidden cause as an observed node. Observable telemetry and simulator ground truth are kept separate.</>,
    why: <>Runtime discovery and estimation reject hidden simulator ground-truth columns. The factory’s internal stress variable is not exposed as ordinary runtime telemetry.</>,
    example: <>A physical maintenance condition may be unrecorded. FCI’s latent-confounding assumptions can account for such possibilities in the graph class, but cannot name or measure that particular condition from nothing.</>,
  },
  {
    id: 'concept-identifiability', title: 'Identifiability', status: 'Implemented',
    meaning: <>An effect is identifiable when the available observed distribution and causal assumptions determine its value in principle.</>,
    technical: <>Identification is a property of the estimand, graph, and assumptions—not a result about sample precision. An identified effect still needs adequate data and an estimator to produce a number.</>,
    why: <>CausalTwin runs formal graph-based identification before estimation and keeps unsupported/insufficient statuses distinct from numeric estimates.</>,
    example: <>If graph endpoints leave incompatible causal structures for the treatment/outcome question, identification may be unsupported even when their measurements are strongly correlated.</>,
  },
  {
    id: 'concept-pag-gac', title: 'PAG-GAC', status: 'Implemented',
    meaning: <>The Generalized Adjustment Criterion checks whether a covariate adjustment set can identify a total effect in a partially oriented causal graph.</>,
    technical: <>The implementation checks PAG amenability, forbidden-set restrictions, and blocking of definite-status non-causal paths. It supports total effects in the implemented track; unsupported graph forms or absent conditions do not get silently repaired.</>,
    why: <>The identifier gives the estimation path a formal gate before a numerical estimate is attempted. It preserves the distinction between unsupported graph assumptions and an estimated effect.</>,
    example: <>A circle endpoint can prevent the required amenability condition. The system then reports a reason and skips estimation rather than orienting the circle by guesswork.</>,
  },
  {
    id: 'concept-scm', title: 'Structural causal models (SCMs)', status: 'Partially supported',
    meaning: <>An SCM combines a causal graph with equations or mechanisms that describe how each variable is generated from its causes and background factors.</>,
    technical: <>CausalTwin’s PartialSCM builder records graph classification, assumptions, data/report provenance, and summaries; it explicitly does not fit physical structural equations. A separate generic simulation provider fits supported mechanisms only for a fully directed acyclic graph.</>,
    why: <>The distinction prevents users from reading a graph container as a complete predictive simulator. Graph structure alone does not specify numerical response functions.</>,
    example: <>Knowing that load may influence temperature does not say how many degrees temperature changes per unit load. A fitted mechanism supplies a model-dependent relationship, not physical validation.</>,
  },
  {
    id: 'concept-model-simulation', title: 'Model-based simulation', status: 'Partially supported',
    meaning: <>A model-based simulation propagates a proposed setting through fitted mechanisms to predict downstream outcomes.</>,
    technical: <>The generic provider fits supported numerical mechanisms from selected observations and simulates the baseline and intervention settings on its fitted DAG. It does not estimate graph or parameter uncertainty and does not execute an external intervention.</>,
    why: <>It offers a bounded what-if path when graph, mechanism, type, support, and regime checks permit. Results remain conditional on the learned graph and fitted mechanisms.</>,
    example: <>A model might predict a different failure probability under two load settings. That is a model-based result, not proof that the real machine will respond that way.</>,
  },
  {
    id: 'concept-candidate-constraints', title: 'Intervention constraints and candidate values', status: 'Implemented',
    meaning: <>A constrained recommendation searches a finite list of explicitly supplied treatment values against a user-specified outcome target.</>,
    technical: <>The current recommendation endpoint evaluates each valid candidate against the same baseline. Feasibility uses an AT_MOST or AT_LEAST threshold; the default cost is absolute numeric distance from baseline.</>,
    why: <>Explicit candidates avoid silently inventing a feasible action range. The selected value is lowest cost only within the supplied set and cost definition.</>,
    example: <>If an analyst supplies three setpoints and asks for predicted outcome at most a threshold, the provider reports every candidate and may return no feasible candidate.</>,
  },
  {
    id: 'concept-graph-snapshots', title: 'Graph snapshots and window comparison', status: 'Implemented',
    meaning: <>A graph snapshot is an immutable record of one discovery result for a dataset, variable set, configuration, and row window.</>,
    technical: <>CausalTwin stores successful and failed-window snapshots in local SQLite with dataset fingerprint, specification version, method, settings, report reference, endpoint marks, and timestamps. Comparisons classify adjacency/endpoint changes only for compatible provenance.</>,
    why: <>Snapshots provide an auditable history without merging windows into one graph or inferring missing edges. Their history can persist beyond an in-memory investigation report.</>,
    example: <>If an edge changes from <code>o-o</code> to <code>--&gt;</code> in a later window, comparison calls this an orientation change in the discovered representation; it does not establish that a causal relation emerged.</>,
  },
];

export default function CoreConceptsSection() {
  const [query, setQuery] = useState('');
  const visible = concepts.filter(concept => `${concept.title} ${concept.status}`.toLowerCase().includes(query.trim().toLowerCase()));
  return <section id="core-concepts" className="content-section documentation-section concepts-documentation" aria-labelledby="concepts-title">
    <SectionHeader number="03 — CORE CONCEPTS" title="A shared vocabulary for reading the reports." intro="These concepts connect statistical evidence, graph assumptions, identification, and model-based what-if analysis. Each entry states how far the current code supports it." />
    <div className="concepts-callout-row"><InfoCallout label="Theory and implementation" ><p>Some terms describe general causal-inference theory. CausalTwin implements selected operations within explicit assumptions; it is not a universal causal solver.</p></InfoCallout><div className="concept-search"><label htmlFor="concept-filter">Find a concept</label><input id="concept-filter" type="search" placeholder="Filter by concept or status" value={query} onChange={event => setQuery(event.target.value)} /></div></div>
    <div className="concepts-layout">
      <nav className="concept-toc" aria-label="Core concepts table of contents"><b><BookOpenCheck size={14}/> CONCEPTS</b>{visible.map(concept => <a key={concept.id} href={`#${concept.id}`}>{concept.title}</a>)}</nav>
      <div className="concepts-content">
        <div className="concept-reasoning-map" role="img" aria-label="Conceptual workflow: conditional independence evidence informs a graph under assumptions; identification checks the target effect; estimation may then produce an observational contrast. A simulator intervention is a separate evidence path.">
          <span>Conditional-independence evidence</span><ArrowRight size={14}/><span>Graph + assumptions</span><ArrowRight size={14}/><span>Identification</span><ArrowRight size={14}/><span>Observational estimate</span>
          <div className="separate-evidence-path"><Network size={14}/><span>Simulator intervention: separate measurement path</span></div>
        </div>
        {visible.length ? visible.map(concept => <ConceptCard key={concept.id} concept={concept}/>) : <p className="muted">No concepts match that filter.</p>}
      </div>
    </div>
  </section>;
}
