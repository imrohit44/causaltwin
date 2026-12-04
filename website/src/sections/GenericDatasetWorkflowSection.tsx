import { ArrowDown, ArrowRight, CircleAlert, Database, FileText, GitBranch, Network, Table2 } from 'lucide-react';
import { InfoCallout, SectionHeader } from '../components/Documentation';

const workflow = [
  ['01', 'Prepare measurements', 'UTF-8 CSV with a unique header and one row per measurement observation. Include every required declared variable and the timestamp column, if specified.', 'Rows are parsed and checked against the schema. Upload limits: 10 MB, 100,000 rows, 256 columns; at least 30 non-empty observations.', 'Define the meaning and types in DatasetSpec.'],
  ['02', 'Describe the dataset', 'Versioned DatasetSpec: dataset/domain identifiers, variables, roles, types, eligibility flags, bounds, and optional time/event declarations.', 'Specification is validated before CSV values are considered. No roles or actionability are inferred from names.', 'Upload measurements with the spec.'],
  ['03', 'Upload and validate', 'Measurement CSV plus specification_json multipart field at POST /api/datasets/ingest.', 'Returns a process-local dataset ID, row/column counts, preview, fingerprint, warnings, unmapped columns, timestamp information, and structural capabilities.', 'Review validation and capability warnings.'],
  ['04', 'Supply events separately', 'Separate event CSV plus event_schema_json at POST /api/datasets/{id}/events/ingest; schema declares timestamp, event type, timezone, and any optional fields.', 'Keeps original event records separate from measurement rows; validates within the 10 MB and 100,000-record limits and preserves duplicates under the declared ordering policy.', 'Align only if both streams have explicit timezones.'],
  ['05', 'Align event timestamps', 'Event stream ID, positive window_seconds, and optional half-open measurement row bounds.', 'Groups event counts and types into fixed-duration UTC windows anchored at the selected measurement range start; lists events outside the measurement time range.', 'Use the alignment summary as timestamp context, not as causal input.'],
  ['06', 'Configure discovery', 'Method fci_kci or pc_fisherz, optional eligible variable list, alpha, sample cap, seed, and optional ordered row window.', 'FCI/KCI supports declared continuous/binary variables; PC/Fisher-Z supports continuous variables only. The current generic default sample cap is 400 and alpha is .05.', 'Submit supported selections for discovery.'],
  ['07', 'Inspect the graph', 'Registered dataset ID and discovery request at POST /api/datasets/{id}/investigations.', 'Returns the method, chosen variables, window, assumptions, warnings, provenance, and graph endpoints. FCI yields PAG semantics; PC yields CPDAG semantics.', 'Treat associations and unresolved endpoints cautiously.'],
  ['08', 'Estimate an observational effect', 'Investigation ID, explicitly actionable treatment, declared outcome, and optional target/baseline contrast at POST /api/datasets/{id}/effects.', 'Runs PAG-GAC identification before estimation. Returns separate statuses; skipped, unsupported, or abstained cases do not contain a fabricated numeric effect.', 'Continue only if identification and estimator checks allow it.'],
  ['09', 'Run a supported what-if', 'Investigation ID, treatment/outcome, baseline and target values, explicit single-regime confirmation, and temporal-continuity inputs at POST /api/datasets/{id}/interventions/simulate.', 'Fits supported continuous/binary mechanisms from the selected observational rows and propagates settings only through a supported fully directed acyclic graph.', 'Read model diagnostics and limitations; no equipment is changed.'],
  ['10', 'Supply candidate values', 'A finite baseline and 1–25 unique candidate values, outcome goal AT_MOST or AT_LEAST, threshold, and same investigation context.', 'Validates candidates against declared type and bounds; binary variables accept only 0/1. No candidates are generated from observed ranges or names.', 'The provider evaluates each supplied value against the same baseline.'],
  ['11', 'Review recommendation', 'Candidate evaluation results from POST /api/datasets/{id}/interventions/recommend.', 'Reports every candidate, feasibility, outcome summary, rejection reasons, and numeric distance cost; recommends only the lowest-cost feasible supplied value. Equal-cost candidates are ordered by ascending numeric value.', 'A model-based suggestion is not an operational command or global optimum.'],
  ['12', 'Save and compare graph snapshots', 'Explicit ordered row windows and discovery settings at POST /api/datasets/{id}/graph-snapshots.', 'Runs discovery per window and stores successful graphs and failed-window records as immutable local SQLite snapshots; list, retrieve, and compare endpoints preserve provenance.', 'Reopen history later; new snapshots require the current in-memory dataset.'],
];

const datasetSpec = `{
  "identifier": "water_process",
  "version": "1.0",
  "domain_identifier": "water_treatment",
  "variables": [
    {
      "identifier": "flow_rate",
      "display_name": "Flow rate",
      "roles": ["observed", "actionable"],
      "data_type": "continuous",
      "unit": "L/min",
      "validation": {"minimum": 0, "maximum": 100},
      "discovery_eligible": true,
      "estimation_eligible": true,
      "intervention_eligible": true
    },
    {
      "identifier": "tank_level",
      "display_name": "Tank level",
      "roles": ["observed", "outcome"],
      "data_type": "continuous", "unit": "%",
      "discovery_eligible": true, "estimation_eligible": true
    },
    {
      "identifier": "pressure",
      "display_name": "Line pressure",
      "roles": ["observed"],
      "data_type": "continuous", "unit": "bar",
      "discovery_eligible": true, "estimation_eligible": true
    }
  ],
  "time": {
    "timestamp_column": "recorded_at", "timezone": "UTC",
    "expected_cadence": 60, "cadence_unit": "seconds",
    "ordering_policy": "require_monotonic",
    "duplicate_timestamp_policy": "reject",
    "gap_handling_policy": "warn"
  },
  "events": {
    "event_timestamp_field": "event_time",
    "event_type_field": "event_type",
    "entity_field": "asset_id",
    "event_id_field": "event_id",
    "attributes_field": "attributes",
    "timezone": "UTC",
    "ordering_policy": "preserve",
    "schema": [
      {"identifier": "event_time", "data_type": "timestamp"},
      {"identifier": "event_type", "data_type": "categorical"},
      {"identifier": "asset_id", "data_type": "string"},
      {"identifier": "event_id", "data_type": "string", "required": false},
      {"identifier": "attributes", "data_type": "json", "required": false}
    ]
  }
}`;

const measurementCsv = `recorded_at,flow_rate,tank_level,pressure
2026-01-01T00:00:00Z,24.1,72.5,3.2
2026-01-01T00:01:00Z,24.4,72.2,3.3
2026-01-01T00:02:00Z,23.9,72.6,3.2`;

const eventCsv = `event_time,event_type,asset_id,event_id,attributes
2026-01-01T00:01:20Z,pump_alarm,pump-1,evt-001,"{""severity"":""warning""}"
2026-01-01T00:03:10Z,operator_check,pump-1,evt-002,"{""note"":""inspection""}"`;

const variableTypes = [
  ['continuous', 'Finite numeric values; optional numeric minimum/maximum bounds.'],
  ['binary', 'Numeric 0 or 1 only.'],
  ['integer_count', 'Whole numeric values; not accepted by the current generic discovery tracks or fitted simulation mechanisms.'],
  ['categorical', 'String categories, optionally restricted by allowed_values; not passed to the numeric discovery tests.'],
];

export default function GenericDatasetWorkflowSection() {
  return <section id="generic-dataset-workflow" className="content-section documentation-section generic-workflow-documentation" aria-labelledby="generic-workflow-title">
    <SectionHeader number="07 — GENERIC DATASETS" title="Describe your data before analysis." intro="The generic workflow accepts measurements described by a dataset specification and an optional, separate event stream. A successful upload means the file matches that description; it does not mean a causal effect is identifiable or a simulation is supported." />
    <nav className="workflow-toc generic-workflow-toc" aria-label="Generic dataset workflow contents"><b>ON THIS PAGE</b><a href="#generic-preparation"><span>01</span>Prepare files and schema</a><a href="#generic-roles"><span>02</span>Types and roles</a><a href="#generic-journey"><span>03</span>Analysis journey</a><a href="#generic-restrictions"><span>04</span>Analysis limits</a></nav>

    <section id="generic-preparation" className="generic-subsection">
      <div className="generic-subheading"><span><FileText size={13} /> MEASUREMENTS</span><h3>One row per observation, with declared meaning.</h3></div>
      <p>Use a CSV header whose declared measurement columns have stable identifiers. The timestamp column is temporal metadata, not a causal variable. The snippet shows three representative records; the API requires at least 30 data rows.</p>
      <pre className="generic-code"><code>{measurementCsv}</code></pre>
      <p>Upload the CSV as <code>file</code> and the versioned JSON contract as <code>specification_json</code> to <code>POST /api/datasets/ingest</code>. This example describes <code>flow_rate</code> as an explicitly eligible action and <code>tank_level</code> as an outcome; those roles are declarations, not conclusions drawn from column names.</p>
      <details className="generic-spec-details"><summary>View the matching DatasetSpec example</summary><pre className="generic-code"><code>{datasetSpec}</code></pre></details>
      <div className="generic-upload-limits"><span><Table2 size={14} /><b>Upload limits</b> 10 MB · 30–100,000 rows · up to 256 columns</span><span>UTF-8 CSV, unique non-empty headers, finite numeric values where numeric types are declared.</span></div>
    </section>

    <section id="generic-roles" className="generic-subsection">
      <div className="generic-subheading"><span>SPECIFICATION SEMANTICS</span><h3>Roles and types control eligibility explicitly.</h3></div>
      <div className="generic-reference-grid">
        <div className="generic-reference-table-wrap"><table className="generic-reference-table"><thead><tr><th>Role</th><th>Meaning and constraint</th></tr></thead><tbody>
          <tr><th><code>observed</code></th><td>Variable is a measurement available to analysis.</td></tr>
          <tr><th><code>actionable</code></th><td>Must also be observed and explicitly set <code>intervention_eligible: true</code>.</td></tr>
          <tr><th><code>outcome</code></th><td>Must also be observed; it does not imply effect identification.</td></tr>
          <tr><th><code>ignored</code></th><td>Cannot be combined with other roles or analysis eligibility.</td></tr>
        </tbody></table></div>
        <div className="generic-reference-table-wrap"><table className="generic-reference-table"><thead><tr><th>Measurement type</th><th>Validation and analysis support</th></tr></thead><tbody>{variableTypes.map(([type, description]) => <tr key={type}><th><code>{type}</code></th><td>{description}</td></tr>)}</tbody></table></div>
      </div>
      <p className="generic-small-note">Discovery and estimation eligibility are explicit variable flags; neither follows automatically from a role or identifier. Nullable fields may preserve missing values, but the loader does not impute or fabricate them. Discovery rejects non-finite values in selected variables; estimation and fitted simulation also require usable finite observations and may abstain. Unmapped extra measurement columns are retained as string metadata and are not silently added to discovery.</p>
    </section>

    <section className="generic-subsection generic-events-subsection">
      <div className="generic-subheading"><span>SEPARATE EVENT STREAM</span><h3>Events describe occurrences; measurements describe values.</h3></div>
      <p>Event records use their own schema and upload endpoint. A timestamp, non-empty event type, timezone interpretation, and optional entity, event ID, and JSON attributes remain attached to each original event record.</p>
      <pre className="generic-code"><code>{eventCsv}</code></pre>
      <p>Send the separate CSV as <code>file</code> and the same declared event schema as <code>event_schema_json</code> to <code>POST /api/datasets/{'{dataset_id}'}/events/ingest</code>. Event names are not converted to numeric measurements; duplicates are retained. Event ordering follows the schema's preserve, require_monotonic, or sort policy.</p>
      <div className="event-alignment-diagram" aria-label="Event records remain separate and are grouped by timestamp into configured fixed-duration UTC windows over measurement timestamps; records outside the measurement timestamp range are reported.">
        <div><b>Measurement timestamps</b><span>declared column + timezone</span></div><ArrowRight aria-hidden="true" /><div><b>Shared time axis</b><span>fixed-duration UTC windows</span></div><ArrowRight aria-hidden="true" /><div><b>Alignment summary</b><span>counts by event type + outside-range records</span></div>
        <ArrowDown className="event-alignment-drop" aria-hidden="true" /><div className="event-alignment-source"><b>Separate event stream</b><span>event timestamp + event type</span></div>
      </div>
      <p>Alignment uses <code>POST /api/datasets/{'{dataset_id}'}/events/align</code>, a positive <code>window_seconds</code>, and optional ordered row bounds. It reports event counts and types by interval and records outside the measurement timestamp range. It does not join event records into the measurement table, create discovery variables, or infer that a preceding event caused a later measurement.</p>
      <p className="generic-small-note">Event schema fields support timestamp, categorical/string, continuous, binary, integer_count, and JSON types; event fields remain metadata and are not discovery variables. For measurement timestamps, naive values are interpreted in the declared timezone and offset-aware values are converted to it. Ordering may be required, stably sorted, or left in input order; duplicate timestamps may be rejected or allowed. Aggregation and resampling are not implemented, so gaps are only warned about or rejected according to the spec. Event alignment specifically requires a declared timestamp column and timezone for both streams; a row-order index alone is not enough.</p>
    </section>

    <section id="generic-journey" className="generic-subsection">
      <div className="generic-subheading"><span>END-TO-END JOURNEY</span><h3>Each request carries the dataset and investigation lineage forward.</h3></div>
      <div className="generic-journey-diagram" aria-label="The workflow proceeds from CSV and DatasetSpec through validation, event alignment, discovery graph, guarded effect analysis, supported model simulation and candidate recommendation, then durable graph snapshots.">
        <div><Database /><b>CSV + spec</b><span>measurements</span></div><ArrowRight /><div><CircleAlert /><b>Validate</b><span>values and roles</span></div><ArrowRight /><div><GitBranch /><b>Discover</b><span>PAG or CPDAG</span></div><ArrowRight /><div><Network /><b>Gate analysis</b><span>identify then estimate</span></div><ArrowRight /><div><ArrowDown /><b>What-if</b><span>only supported DAG</span></div><ArrowRight /><div><Database /><b>Snapshot</b><span>local SQLite</span></div>
      </div>
      <div className="generic-journey-table-wrap"><table className="generic-journey-table"><thead><tr><th>Step</th><th>Input and operation</th><th>Output, restriction, next step</th></tr></thead><tbody>{workflow.map(([number, title, input, output, next]) => <tr key={number}><th scope="row"><span>{number}</span><b>{title}</b></th><td>{input}</td><td>{output} <b>Next:</b> {next}</td></tr>)}</tbody></table></div>
    </section>

    <section id="generic-restrictions" className="generic-subsection">
      <div className="generic-subheading"><span>WHEN THE EVIDENCE IS NOT ENOUGH</span><h3>Unsupported and abstained are valid outcomes.</h3></div>
      <div className="generic-restrictions-grid"><article><h4>Discovery</h4><p>At least two present discovery-eligible variables are needed. Categorical and integer/count variables are not passed to the current generic numeric tests; PC/Fisher-Z also excludes declared binary variables. The graph records a statistical discovery result, not a causal guarantee. Ordered row windows use half-open bounds and require a declared ordered time axis. Values above the configured discovery cap are uniformly subsampled; this is not a time-series-aware sample.</p></article><article><h4>Effect analysis</h4><p>The selected variables must be declared with compatible roles and types and belong to the investigation. PAG-GAC identification runs before estimation. If identification, support, positivity, regime, or estimator checks fail, the backend returns a non-estimated status or abstention.</p></article><article><h4>What-if simulation</h4><p>The graph must already be fully directed and acyclic; circle, undirected, and bidirected endpoints are not oriented for the model. Every modeled graph variable must meet role/eligibility and supported-type requirements. The user must explicitly confirm a single regime; the provider may still abstain.</p></article><article><h4>Recommendation</h4><p>Only supplied finite candidates are evaluated. Cost is absolute numeric distance from baseline, not financial or operational cost. A recommendation is limited to feasible submitted candidates and is not a command or proof of a globally best action. A changed snapshot edge/orientation is a change in discovered representation, not proof of a changing cause.</p></article></div>
      <InfoCallout label="Local data and persistence" tone="caution"><p>Generic datasets, events, and most investigation reports are held in the running application process and are cleared at restart. SQLite durably retains graph snapshots and failure records only. Snapshot retrieval and comparison survive restart, but creating new snapshots still requires a current dataset and investigation.</p></InfoCallout>
    </section>
    <p className="generic-crosslinks">Related: <a href="#architecture">Architecture</a> <ArrowRight size={12} /> <a href="#how-it-works">How It Works</a> <ArrowRight size={12} /> <a href="#core-concepts">Core Concepts</a>.</p>
  </section>;
}
