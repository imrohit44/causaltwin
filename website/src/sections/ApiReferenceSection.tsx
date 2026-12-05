import { ArrowRight, Braces, CircleHelp, FileInput, GitBranch, Network, Radio } from 'lucide-react';
import { CodeBlock, InfoCallout, SectionHeader } from '../components/Documentation';

const endpoints = [
  { group: 'Health and factory demo', rows: [
    ['GET', '/api/health', 'Check that the HTTP API is responding.'],
    ['GET', '/api/demo/dataset', 'Generate and register synthetic factory telemetry. Supports sample_count and seed query parameters.'],
    ['GET', '/api/evidence', 'Read the canonical precomputed synthetic evidence artifacts.'],
    ['POST', '/api/interventions/simulate', 'Run the factory-specific paired simulator comparison for a registered demo dataset.'],
    ['POST', '/api/investigations', 'Run the existing factory investigation orchestration for a registered dataset.'],
  ]},
  { group: 'Factory-shaped CSV upload', rows: [
    ['POST', '/api/data/preview', 'Parse a bounded CSV and return its columns and a small preview. Multipart field: file.'],
    ['POST', '/api/data/upload', 'Validate and map uploaded columns to the eight factory telemetry variables. Multipart fields: file, mapping_json.'],
  ]},
  { group: 'Generic datasets and events', rows: [
    ['POST', '/api/datasets/ingest', 'Register measurements with an explicit DatasetSpec. Multipart fields include file and specification_json.'],
    ['POST', '/api/datasets/{dataset_id}/events/ingest', 'Register a separate event stream matching the dataset EventSpecification.'],
    ['POST', '/api/datasets/{dataset_id}/events/align', 'Summarize events in configured fixed-duration windows over the selected measurement window.'],
    ['POST', '/api/datasets/{dataset_id}/investigations', 'Run generic FCI/KCI or PC/Fisher-Z discovery with eligible declared variables.'],
    ['POST', '/api/datasets/{dataset_id}/effects', 'Identify a selected effect, then estimate only when the existing safeguards allow it.'],
    ['POST', '/api/datasets/{dataset_id}/interventions/simulate', 'Run a fitted model-based what-if simulation when graph and mechanism checks permit.'],
    ['POST', '/api/datasets/{dataset_id}/interventions/recommend', 'Evaluate explicitly supplied candidates and rank feasible values under the stated distance cost.'],
  ]},
  { group: 'Graph snapshots', rows: [
    ['POST', '/api/datasets/{dataset_id}/graph-snapshots', 'Create append-only graph snapshots for explicit row windows.'],
    ['GET', '/api/datasets/{dataset_id}/graph-snapshots', 'List snapshots, optionally filtered by series_id.'],
    ['GET', '/api/datasets/{dataset_id}/graph-snapshots/{snapshot_id}', 'Retrieve a stored snapshot with its graph and provenance.'],
    ['POST', '/api/datasets/{dataset_id}/graph-snapshots/compare', 'Compare two compatible snapshots without merging or reorienting their graphs.'],
  ]},
];

export default function ApiReferenceSection() {
  return <section id="api-reference" className="content-section documentation-section api-reference" aria-labelledby="api-reference-title">
    <SectionHeader number="12 · HTTP REFERENCE" title="API reference" intro="FastAPI exposes the product workflows over HTTP. The route handlers and Pydantic request models in api/server.py are the source of truth; the running service also provides generated OpenAPI docs at /docs." />
    <nav className="workflow-toc api-toc" aria-label="API reference contents"><b>ON THIS PAGE</b>{endpoints.map((group, index) => <a href={`#api-group-${index + 1}`} key={group.group}><span>{String(index + 1).padStart(2, '0')}</span>{group.group}</a>)}<a href="#api-discovery-example"><span>05</span>Discovery example</a></nav>

    <div className="api-quick-links"><a href="#getting-started"><FileInput size={15}/> Run the local server <ArrowRight size={13}/></a><a href="#generic-dataset-workflow"><Braces size={15}/> Dataset and event formats <ArrowRight size={13}/></a><a href="#mcp-integration"><Radio size={15}/> MCP is a separate interface <ArrowRight size={13}/></a></div>

    {endpoints.map((group, index) => <section className="api-group" id={`api-group-${index + 1}`} key={group.group}>
      <h3><span>{String(index + 1).padStart(2, '0')}</span>{group.group}</h3>
      <div className="api-table-wrap"><table className="api-table"><thead><tr><th>Method</th><th>Path</th><th>Purpose and input notes</th></tr></thead><tbody>{group.rows.map(([method, path, purpose]) => <tr key={`${method}-${path}`}><td><span className={`api-method method-${method.toLowerCase()}`}>{method}</span></td><td><code>{path}</code></td><td>{purpose}</td></tr>)}</tbody></table></div>
    </section>)}

    <section id="api-discovery-example" className="api-example">
      <div className="api-example-heading"><Network size={16}/><div><span>GENERIC DISCOVERY REQUEST</span><h3>Run a graph investigation</h3></div></div>
      <p>After <code>POST /api/datasets/ingest</code> returns a dataset ID, send a discovery request to that dataset. The variables must be declared and discovery-eligible in its specification. A row window is accepted only when the specification declares an ordered time axis.</p>
      <CodeBlock language="json" code={'{\n  "method": "fci_kci",\n  "selected_variables": ["load", "temperature", "failure"],\n  "alpha": 0.05,\n  "max_samples": 400,\n  "seed": 42,\n  "start_row": 0,\n  "end_row": 1000\n}'} />
      <p>The response includes <code>investigation_id</code>, dataset fingerprint and specification version, selected variables, window, configuration, assumptions, warnings, and graph edge endpoints. An unsupported request returns <code>status: "UNSUPPORTED"</code> and no graph; it does not encode unsupported types automatically.</p>
      <CodeBlock language="json" code={'{\n  "status": "SUCCESS",\n  "investigation_id": "…",\n  "dataset_fingerprint": "…",\n  "method": "fci_kci",\n  "graph": {\n    "variables": ["load", "temperature", "failure"],\n    "edges": [],\n    "endpoint_semantics": {\n      "CIRCLE": "unresolved endpoint"\n    }\n  }\n}'} />
      <InfoCallout label="Status and evidence" tone="caution"><p>A successful discovery response is an observational graph result, not proof of causal truth or effect identification. Generic effect estimation, model-based simulation, and candidate recommendation are separate requests with additional validation and abstention safeguards.</p></InfoCallout>
    </section>

    <section className="api-response-notes">
      <div><CircleHelp size={16}/><div><h3>Validation and error responses</h3><p>FastAPI/Pydantic validation errors typically return 422. Unknown dataset or report IDs return 404; incompatible provenance or windows can return 409; oversized uploads return 413. Missing or invalid precomputed evidence returns 503. Read the response <code>detail</code> for the specific issue.</p></div></div>
      <div><GitBranch size={16}/><div><h3>Factory and generic paths stay distinct</h3><p><code>/api/investigations</code> and <code>/api/interventions/simulate</code> use the factory-oriented workflow. The <code>/api/datasets/{'{dataset_id}'}/…</code> routes use the registered generic DatasetSpec. Generic event alignment does not add event-derived variables to discovery.</p></div></div>
    </section>
    <InfoCallout label="Live OpenAPI reference"><p>When FastAPI is running locally, open <code>http://127.0.0.1:8000/docs</code> for generated route schemas. For the full dataset preparation journey, continue to <a href="#generic-dataset-workflow">Generic Dataset Workflow</a>; for causal meanings and assumptions, see <a href="#core-concepts">Core Concepts</a>.</p></InfoCallout>
  </section>;
}
