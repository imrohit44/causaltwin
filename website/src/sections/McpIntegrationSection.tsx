import { ArrowDown, ArrowRight, Braces, Cable, ShieldCheck } from 'lucide-react';
import { CodeBlock, InfoCallout, SectionHeader } from '../components/Documentation';

const tools = [
  ['load_telemetry', 'Load factory telemetry from the simulator or a local CSV.', 'source: csv | simulator', 'path for CSV; sample_count, seed for simulator', 'Registers an in-memory dataset and returns its ID, row count, columns, dtypes, and fingerprint. CSVs must use the supported factory observable columns; paths must be local.'],
  ['assess_data_quality', 'Inspect a registered dataset for data-quality issues.', 'dataset_id', 'Quality thresholds and example-index limit', 'Runs the telemetry quality monitor without modifying data.'],
  ['assess_regime_shift', 'Compare two explicitly chosen row windows.', 'dataset_id, reference_start, reference_end, current_start, current_end', 'columns, minimum observations, statistical thresholds', 'Returns both window metadata and regime-monitor findings. Windows must be valid, in bounds, non-empty, and non-overlapping.'],
  ['discover_causal_graph', 'Discover a graph from a registered dataset.', 'dataset_id', 'algorithm, ci_test, alpha, max_samples, seed, enforce_setpoint_tiers, min_failure_events, subsampling_strategy, start_row, end_row, known_boundary_positions', 'Supports FCI with KCI or PC with Fisher-Z; the only declared subsampling strategy is uniform_random. Returns a registered report and graph with its endpoint marks and provenance.'],
  ['build_partial_scm', 'Build the conservative PartialSCM representation for a discovery report.', 'dataset_id, report_id', 'dataset_version, assumed_exogenous_roots', 'Returns model_id and serialized partial SCM. This is not a fitted physical structural-equation model.'],
  ['identify_intervention', 'Check whether a total effect can be identified from the registered graph/model.', 'dataset_id, report_id, model_id, treatment, outcome', 'None', 'Runs the existing PAG-GAC identifier and returns identification_id plus status and explanation. Variables must belong to the report and treatment/outcome must differ.'],
  ['estimate_causal_effect', 'Estimate a contrast after identification using registered lineage.', 'dataset_id, report_id, model_id, identification_id, target_value', 'baseline_value, single_regime_confirmed, temporal_continuity_confirmed', 'Runs the existing conservative estimator and returns its estimate status, diagnostics, or abstention. Confirmations default to false; this does not execute an intervention.'],
  ['simulate_intervention', 'Compare baseline and changed settings in the built-in synthetic factory simulator.', 'control_variable, intervention_value', 'dataset_id, sample_count, seed', 'Requires a simulator scenario registered in this server process and validates the supported control/range. It only simulates; it never operates equipment.'],
  ['investigate_failure', 'Run the integrated failure-investigation workflow.', 'treatment, outcome', 'dataset_id, row window, discovery settings, regime windows, target/baseline values, explicit confirmations, simulator_interventions', 'Calls the shared orchestration for quality, optional regime assessment, discovery, SCM, identification and eligible estimation; requested simulator comparisons are optional. Returns a staged report and artifact references.'],
];

export default function McpIntegrationSection() {
  return <section id="mcp-integration" className="documentation-section mcp-documentation" aria-labelledby="mcp-title">
    <SectionHeader number="MCP" title="MCP Integration" intro="CausalTwin exposes selected local investigation operations through the Model Context Protocol (MCP), so a compatible client can discover and call typed tools while the Python engine remains the source of analysis." />

    <nav className="workflow-toc mcp-toc" aria-label="MCP section contents"><b>ON THIS PAGE</b>{[['mcp-basics','MCP in brief'],['mcp-architecture','Architecture'],['mcp-tools','Tool reference'],['mcp-resources','Resource and prompt'],['mcp-safety','Safety boundaries'],['mcp-connection','Connect locally'],['mcp-example','Example sequence']].map(([id,label],i)=><a href={`#${id}`} key={id}><span>{String(i+1).padStart(2,'0')}</span>{label}</a>)}</nav>

    <div className="mcp-crosslinks"><a href="#architecture">Architecture</a><a href="#how-it-works">How It Works</a><a href="#core-concepts">Core Concepts</a></div>

    <article id="mcp-basics" className="mcp-subsection">
      <h3>What MCP adds</h3>
      <p>The Model Context Protocol is a standard way for an AI-enabled host application to connect to external capabilities. The host contains an MCP client; the client connects to an MCP server; the server advertises tools, resources, and prompts that the client can request. MCP defines the exchange format. It does not itself provide causal analysis or make a tool safe.</p>
      <p>CausalTwin uses MCP to make its existing Python investigation operations discoverable to compatible local clients. The same engine can be used without MCP through the FastAPI and web application, which are separate interfaces and processes.</p>
    </article>

    <article id="mcp-architecture" className="mcp-subsection">
      <h3>Local architecture</h3>
      <figure className="mcp-flow" aria-label="MCP client communicates over standard input and output with CausalTwin MCP server, which calls the investigation engine and Python causal components">
        <div><b>MCP client / host</b><span>Discovers and requests tools, resources, or prompts</span></div><ArrowRight aria-hidden="true" />
        <div><b>stdio transport</b><span>JSON-RPC messages on process stdin/stdout</span></div><ArrowRight aria-hidden="true" />
        <div><b>causaltwin-mcp</b><span>FastMCP server and session registry</span></div><ArrowDown className="mcp-flow-down" aria-hidden="true" />
        <div className="mcp-flow-engine"><b>Investigation orchestration and Python engine</b><span>Monitoring · discovery · partial SCM · identification · estimation · synthetic simulator</span></div>
      </figure>
      <p>The MCP process communicates with its client over standard input and output. Protocol responses use stdout; logs are directed to stderr. MCP calls Python components directly rather than proxying through FastAPI. The web/API process has its own HTTP routes and its own process-local dataset registry.</p>
      <InfoCallout label="Session lifetime"><p>MCP datasets, simulator scenarios, reports, models, and identification results are held in that server process's in-memory registry. Restarting the MCP process clears them, so IDs must not be reused across process restarts.</p></InfoCallout>
    </article>

    <article id="mcp-tools" className="mcp-subsection">
      <h3>Registered tools</h3>
      <p>These are the nine tools registered by the current server. Required and optional arguments below reflect the handler signatures; outputs are structured data. Validation errors are returned as tool errors rather than silently substituting inputs.</p>
      <div className="mcp-table-wrap"><table className="mcp-tool-table"><thead><tr><th>Tool</th><th>Purpose and operation</th><th>Required arguments</th><th>Optional arguments and boundaries</th></tr></thead><tbody>{tools.map(([name,purpose,required,optional,output])=><tr key={name}><th scope="row"><code>{name}</code></th><td><b>{purpose}</b><br />{output}</td><td><code>{required}</code></td><td>{optional}</td></tr>)}</tbody></table></div>
      <p className="mcp-footnote">Discovery accepts only compatible algorithm/test pairs: FCI/KCI or PC/Fisher-Z. Its defaults come from <code>DiscoveryConfig</code>. Exact schemas are also exposed by MCP tool discovery at runtime.</p>
    </article>

    <article id="mcp-resources" className="mcp-subsection">
      <h3>One resource and one prompt</h3>
      <div className="mcp-reference-grid">
        <div><div className="mcp-label"><Braces size={13}/> RESOURCE TEMPLATE</div><code>causaltwin://datasets/{'{dataset_id}'}/reports/{'{report_id}'}/models/{'{model_id}'}/graph</code><p><code>causaltwin_graph</code> returns JSON containing the matching registered discovery report and PartialSCM, including graph representation and provenance. It is read-only and requires valid, lineage-matched IDs; it does not expose raw telemetry.</p></div>
        <div><div className="mcp-label"><Cable size={13}/> PROMPT</div><code>investigate_industrial_failure</code><p>Takes <code>dataset_id</code>, <code>report_id</code>, and <code>model_id</code>. It provides the client with a disciplined investigation instruction sequence, including quality review, graph resource use, identification, and estimation safeguards. The prompt itself does not invoke tools.</p></div>
      </div>
    </article>

    <article id="mcp-safety" className="mcp-subsection">
      <h3>Validation and execution boundaries</h3>
      <div className="mcp-safety-row"><ShieldCheck size={17}/><p>Handlers validate inputs and registered artifact lineage. Tools operate on datasets and artifacts held by this MCP server session; unknown IDs or mismatched dataset/report/model relationships produce errors. Discovery preserves graph endpoint uncertainty, and identification is distinct from estimation.</p></div>
      <p><code>simulate_intervention</code> runs the built-in synthetic factory simulator only. Optional simulator comparisons in <code>investigate_failure</code> are also explicit simulator experiments. No MCP tool connects to or controls real industrial equipment.</p>
      <p>CausalTwin does not implement a separate human-approval workflow. A client may have its own tool-confirmation settings, which vary by client and are not controlled or guaranteed by CausalTwin. Users should review tool inputs and results. This local MCP implementation does not expose the generic specification-driven dataset, event, generic simulation, or recommendation APIs as MCP tools.</p>
      <InfoCallout label="Interpretation" tone="caution"><p>MCP makes operations callable; it does not change what the underlying evidence establishes. Observational associations, graph-based identification, observational estimates, and synthetic simulator measurements remain different evidence types.</p></InfoCallout>
    </article>

    <article id="mcp-connection" className="mcp-subsection">
      <h3>Connect a local client</h3>
      <p>The package declares <code>causaltwin-mcp</code> as the entry point for <code>causaltwin.mcp.server:main</code>. From the repository root, create the project environment and install the package:</p>
      <div className="mcp-code-grid"><div><b>Windows PowerShell</b><CodeBlock language="powershell" code={'py -m venv .venv\n.\\.venv\\Scripts\\python.exe -m pip install -e ".[dev]"\n.\\.venv\\Scripts\\causaltwin-mcp.exe'} /></div><div><b>macOS / Linux</b><CodeBlock language="shell" code={'python3 -m venv .venv\n.venv/bin/python -m pip install -e ".[dev]"\n.venv/bin/causaltwin-mcp'} /></div></div>
      <p>For a client configuration, use the executable's absolute path. This Cursor project-level example matches the Windows checkout path shown in the repository README; update it if the checkout is elsewhere:</p>
      <CodeBlock language="json" code={'{\n  "mcpServers": {\n    "causaltwin": {\n      "type": "stdio",\n      "command": "D:\\\\SpectoV\\\\.venv\\\\Scripts\\\\causaltwin-mcp.exe",\n      "args": []\n    }\n  }\n}'} />
      <p className="mcp-footnote">This configuration example has not been launched in Cursor. The repository also documents Claude Desktop's local stdio configuration; that example is likewise untested in the client. No hosted MCP URL is provided or required. Stop a manually launched server with Ctrl+C; client-managed processes are stopped when the client shuts down or disconnects the server.</p>
      <InfoCallout label="CSV input"><p>For <code>load_telemetry</code>, provide a local CSV path accessible to the server process. The MCP CSV loader accepts the factory observable-column allowlist; generic specification-driven datasets use the separate HTTP workflow.</p></InfoCallout>
    </article>

    <article id="mcp-example" className="mcp-subsection">
      <h3>A practical investigation sequence</h3>
      <ol className="mcp-sequence">
        <li><b>Load data:</b> call <code>load_telemetry</code> with <code>source="simulator"</code> (or an allowed local CSV). Retain the returned <code>dataset_id</code>.</li>
        <li><b>Check quality:</b> call <code>assess_data_quality</code> using that ID and review the returned report.</li>
        <li><b>Discover:</b> call <code>discover_causal_graph</code> with the same ID and a supported algorithm/test pair. Keep the returned <code>report_id</code> and graph semantics.</li>
        <li><b>Build and inspect:</b> call <code>build_partial_scm</code> with the dataset and report IDs. Use its returned <code>model_id</code> to read the graph resource.</li>
        <li><b>Ask an effect question:</b> call <code>identify_intervention</code> with the matching IDs and selected variables. Only if identification and estimator requirements permit, call <code>estimate_causal_effect</code> with the returned <code>identification_id</code> and explicitly justified contrast values.</li>
      </ol>
      <p>Alternatively, <code>investigate_failure</code> runs the integrated workflow from treatment and outcome inputs. An estimate may be skipped or abstained; the sequence does not guarantee a causal conclusion. A simulator comparison is a separate, explicit synthetic experiment.</p>
    </article>
  </section>;
}
