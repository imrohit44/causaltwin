import { ArrowRight, Check, CircleHelp, Command, Database, Terminal } from 'lucide-react';
import { InfoCallout, SectionHeader } from '../components/Documentation';

const journey = [
  ['Factory demonstration', 'In Overview & Data, choose Load Factory Demo. The active synthetic dataset is the 10,000-row seed-42 factory run. The API reports the known simulator change at row 5,000 as ground-truth metadata.', 'Factory Demonstration'],
  ['Monitoring and investigation', 'Open Monitoring to inspect actual telemetry, quality findings, and regime comparison. In Investigation, select treatment, outcome, discovery method, and analysis window, then run the investigation. Identification and estimation are reported separately; an estimate may be skipped or abstained.', 'How It Works'],
  ['Factory intervention comparison', 'On Test a Change, choose one of the simulator controls, set a value, and run the comparison. The results are synthetic simulator measurements; the endpoint does not operate equipment.', 'Factory Demonstration'],
  ['Generic dataset workspace', 'Open Generic datasets to provide a measurement CSV and edit the DatasetSpec JSON. Declare types, roles, eligibility, and time metadata explicitly; ingestion returns validation and structural capability findings.', 'Generic Dataset Workflow'],
  ['Events, effects, and recommendations', 'If the measurement specification declares event metadata, upload a separate event CSV and choose a fixed alignment window. Discover a graph, inspect endpoint marks, request an observational effect analysis, and use supported model-based simulation or candidate recommendation only when enabled by backend checks.', 'Generic Dataset Workflow'],
  ['Graph history', 'Enter explicit row windows to create immutable graph snapshots, then open snapshots and compare two compatible records. History persists in local SQLite; the current dataset must be loaded again after an API restart before creating more snapshots.', 'Generic Dataset Workflow'],
];

function Code({ children, language = 'text' }: { children: string; language?: string }) {
  return <pre className="start-code" data-language={language}><code>{children}</code></pre>;
}

type TreeLine = { branch: string; name: string; kind: 'folder' | 'file'; description?: string };

const repositoryTree: TreeLine[] = [
  { branch: '', name: 'CausalTwin/', kind: 'folder', description: 'repository root' },
  { branch: '├── ', name: '.github/', kind: 'folder' },
  { branch: '│   └── ', name: 'workflows/ci.yml', kind: 'file', description: 'Python and frontend CI' },
  { branch: '├── ', name: 'api/', kind: 'folder' },
  { branch: '│   └── ', name: 'server.py', kind: 'file', description: 'FastAPI routes' },
  { branch: '├── ', name: 'configs/', kind: 'folder' },
  { branch: '│   └── ', name: 'simulator.yaml', kind: 'file', description: 'Factory simulator settings' },
  { branch: '├── ', name: 'datasets/', kind: 'folder', description: 'Currently contains .gitkeep only' },
  { branch: '├── ', name: 'demo_assets/', kind: 'folder' },
  { branch: '│   └── ', name: 'upload_sample_synthetic.csv', kind: 'file', description: 'Upload example' },
  { branch: '├── ', name: 'demo_screenshots/', kind: 'folder', description: 'Judge-demo screenshots' },
  { branch: '├── ', name: 'frontend/', kind: 'folder', description: 'Interactive React application' },
  { branch: '│   ├── ', name: 'src/', kind: 'folder', description: 'Application source' },
  { branch: '│   │   ├── ', name: 'api/', kind: 'folder', description: 'HTTP clients' },
  { branch: '│   │   ├── ', name: 'assets/', kind: 'folder' },
  { branch: '│   │   ├── ', name: 'components/', kind: 'folder' },
  { branch: '│   │   ├── ', name: 'pages/', kind: 'folder' },
  { branch: '│   │   ├── ', name: 'App.tsx', kind: 'file' },
  { branch: '│   │   ├── ', name: 'GenericWorkspace.tsx', kind: 'file' },
  { branch: '│   │   ├── ', name: 'main.tsx', kind: 'file' },
  { branch: '│   │   └── ', name: 'style.css', kind: 'file' },
  { branch: '│   ├── ', name: 'package.json', kind: 'file' },
  { branch: '│   ├── ', name: 'package-lock.json', kind: 'file' },
  { branch: '│   └── ', name: 'vite.config.ts', kind: 'file' },
  { branch: '├── ', name: 'results/', kind: 'folder', description: 'Evidence and offline evaluation outputs' },
  { branch: '│   ├── ', name: 'diag_results.json', kind: 'file' },
  { branch: '│   ├── ', name: 'dose_response_sweep.json', kind: 'file' },
  { branch: '│   ├── ', name: 'constrained_experiment.json', kind: 'file' },
  { branch: '│   └── ', name: 'diagnostic_report.json', kind: 'file' },
  { branch: '├── ', name: 'scripts/', kind: 'folder', description: 'Launchers and evaluation utilities' },
  { branch: '│   ├── ', name: 'start_demo.ps1', kind: 'file' },
  { branch: '│   └── ', name: 'start_demo.sh', kind: 'file' },
  { branch: '├── ', name: 'src/', kind: 'folder' },
  { branch: '│   └── ', name: 'causaltwin/', kind: 'folder', description: 'Python package' },
  { branch: '│       ├── ', name: 'configs/', kind: 'folder' },
  { branch: '│       │   └── ', name: 'simulator.yaml', kind: 'file' },
  { branch: '│       ├── ', name: 'discovery/', kind: 'folder', description: 'FCI/PC engines and graph models' },
  { branch: '│       │   ├── ', name: 'config.py', kind: 'file' },
  { branch: '│       │   ├── ', name: 'engine.py', kind: 'file' },
  { branch: '│       │   └── ', name: 'models.py', kind: 'file' },
  { branch: '│       ├── ', name: 'engine/', kind: 'folder', description: 'Factory simulator and ground truth' },
  { branch: '│       │   ├── ', name: 'ground_truth.py', kind: 'file' },
  { branch: '│       │   ├── ', name: 'intervention_simulation.py', kind: 'file' },
  { branch: '│       │   └── ', name: 'simulator.py', kind: 'file' },
  { branch: '│       ├── ', name: 'evaluation/', kind: 'folder', description: 'Offline evaluation tools' },
  { branch: '│       ├── ', name: 'mcp/', kind: 'folder', description: 'Local stdio server and sessions' },
  { branch: '│       ├── ', name: 'monitoring/', kind: 'folder', description: 'Quality and regime checks' },
  { branch: '│       ├── ', name: 'scm/', kind: 'folder', description: 'Identification and estimation' },
  { branch: '│       ├── ', name: 'simulation/', kind: 'folder', description: 'Generic model simulation and recommendations' },
  { branch: '│       ├── ', name: 'event_data.py', kind: 'file' },
  { branch: '│       ├── ', name: 'generic_ingestion.py', kind: 'file' },
  { branch: '│       ├── ', name: 'graph_snapshots.py', kind: 'file' },
  { branch: '│       ├── ', name: 'specification.py', kind: 'file', description: 'Dataset and capability models' },
  { branch: '│       └── ', name: 'snapshot_store.py', kind: 'file', description: 'SQLite graph history' },
  { branch: '├── ', name: 'tests/', kind: 'folder', description: 'Backend test suite' },
  { branch: '├── ', name: 'website/', kind: 'folder', description: 'Independent documentation site' },
  { branch: '│   ├── ', name: 'src/', kind: 'folder' },
  { branch: '│   │   ├── ', name: 'components/', kind: 'folder' },
  { branch: '│   │   ├── ', name: 'sections/', kind: 'folder', description: 'Documentation pages' },
  { branch: '│   │   ├── ', name: 'App.tsx', kind: 'file' },
  { branch: '│   │   ├── ', name: 'main.tsx', kind: 'file' },
  { branch: '│   │   └── ', name: 'style.css', kind: 'file' },
  { branch: '│   ├── ', name: 'package.json', kind: 'file' },
  { branch: '│   ├── ', name: 'package-lock.json', kind: 'file' },
  { branch: '│   └── ', name: 'vite.config.ts', kind: 'file', description: 'Build output is website/dist/' },
  { branch: '├── ', name: 'pyproject.toml', kind: 'file', description: 'Python package and dependencies' },
  { branch: '├── ', name: 'uv.lock', kind: 'file', description: 'Python dependency lockfile' },
  { branch: '├── ', name: 'README.md', kind: 'file', description: 'Project setup and usage' },
  { branch: '└── ', name: 'LICENSE', kind: 'file', description: 'MIT License' },
];

function RepositoryTree() {
  return <div className="repo-tree" role="region" aria-label="CausalTwin repository structure" tabIndex={0}>
    {repositoryTree.map((line) => <div className="repo-tree-line" key={`${line.branch}${line.name}`}>
      <span className="repo-tree-branch" aria-hidden="true">{line.branch}</span>
      <span className={`repo-tree-name ${line.kind}`}>{line.name}</span>
      {line.description && <span className="repo-tree-description">{line.description}</span>}
    </div>)}
  </div>;
}

export default function GettingStartedSection() {
  return <section id="getting-started" className="documentation-section getting-started-documentation" aria-labelledby="getting-started-title">
    <SectionHeader number="REFERENCE" title="Getting Started" intro="Run the API, the interactive workspace, and this documentation website as separate local processes. The repository does not provide a hosted service." />
    <nav className="workflow-toc start-toc" aria-label="Getting started contents"><b>ON THIS PAGE</b>{[['start-prerequisites','Prerequisites'],['start-clone','Clone and install'],['start-run','Run locally'],['start-explore','Explore CausalTwin'],['start-data','Prepare data'],['start-mcp','MCP setup'],['start-troubleshoot','Troubleshooting'],['start-structure','Repository structure']].map(([id,label],i)=><a href={`#${id}`} key={id}><span>{String(i+1).padStart(2,'0')}</span>{label}</a>)}</nav>

    <section id="start-prerequisites" className="start-group"><div className="start-heading"><Check size={15}/><h3>Prerequisites</h3></div><div className="start-table-wrap"><table className="start-table"><thead><tr><th>Tool</th><th>Requirement from this repository</th><th>Purpose</th></tr></thead><tbody>
      <tr><th>Git</th><td>Required to clone the repository; not needed to run an existing checkout.</td><td>Get the source and lockfiles.</td></tr>
      <tr><th>Python</th><td>Python 3.11 or newer, as declared by <code>pyproject.toml</code> and <code>uv.lock</code>.</td><td>FastAPI, causal engine, simulator, and MCP process.</td></tr>
      <tr><th>uv</th><td>External Python project/package manager; the repository includes <code>uv.lock</code>.</td><td>Creates <code>.venv</code> and installs locked dependencies and the <code>dev</code> extra.</td></tr>
      <tr><th>Node.js + npm</th><td>The resolved Vite 6 package accepts Node <code>^18</code>, <code>^20</code>, or <code>&gt;=22</code>; npm must be available. The project manifests do not pin a separate npm version.</td><td>Install and run both React applications. Use the <a href="https://nodejs.org/en/download">official Node.js downloads</a>.</td></tr>
      <tr><th>Operating system</th><td>Repository launchers cover Windows PowerShell and Linux/macOS Bash. Python, uv, and Node installations must match the local OS.</td><td>Choose the matching shell commands below.</td></tr>
    </tbody></table></div><p className="start-small">Install uv with your OS package manager, or use the official installer commands below. uv is an environment/dependency tool, not a CausalTwin runtime service. See the <a href="https://docs.astral.sh/uv/getting-started/installation/">official uv installation guide</a> for alternatives and details.</p><div className="start-platform-commands"><div><b>Windows · WinGet</b><Code language="shell">winget install --id=astral-sh.uv -e</Code></div><div><b>macOS · Homebrew</b><Code language="shell">brew install uv</Code></div><div><b>Linux / macOS · standalone installer</b><Code language="shell">curl -LsSf https://astral.sh/uv/install.sh | sh</Code></div></div></section>

    <section id="start-clone" className="start-group"><div className="start-heading"><Command size={15}/><h3>Clone and install</h3></div><ol className="start-steps">
      <li><b>Clone the repository.</b><p>The repository clone URL recorded for this checkout is:</p><Code language="shell">{'git clone https://github.com/imrohit44/causaltwin-ai.git CausalTwin\ncd CausalTwin'}</Code></li>
      <li><b>Install the Python environment.</b><p>Run from the repository root. <code>uv sync</code> creates <code>.venv</code>, reads <code>uv.lock</code>, installs the project, and includes Uvicorn and test dependencies through the declared development extra.</p><Code language="shell">uv sync --extra dev --locked</Code></li>
      <li><b>Install the interactive application dependencies.</b><p>Use the frontend lockfile; <code>npm ci</code> installs the pinned dependency tree.</p><Code language="shell">{'cd frontend\nnpm ci'}</Code></li>
      <li><b>Install the documentation website dependencies separately.</b><p>This is a second React app with its own lockfile and build output. It has no FastAPI connection.</p><Code language="shell">{'cd ../website\nnpm ci'}</Code></li>
    </ol></section>

    <section id="start-run" className="start-group"><div className="start-heading"><Terminal size={15}/><h3>Run CausalTwin locally</h3></div><p className="start-small">Use separate terminals from the repository root unless a step explicitly changes directory.</p>
      <div className="start-run-card"><h4>Terminal 1 · FastAPI backend</h4><p>Run the local API with reload enabled for development:</p><Code language="shell">uv run --extra dev uvicorn api.server:app --host 127.0.0.1 --port 8000 --reload</Code><p>API base: <code>http://127.0.0.1:8000</code>. Health check: <a href="http://127.0.0.1:8000/api/health"><code>http://127.0.0.1:8000/api/health</code></a>. Interactive OpenAPI reference: <a href="http://127.0.0.1:8000/docs"><code>http://127.0.0.1:8000/docs</code></a>. Stop with Ctrl+C.</p></div>
      <div className="start-run-card"><h4>Terminal 2 · Existing interactive React application</h4><Code language="shell">{'cd frontend\nnpm run dev'}</Code><p>Open <code>http://127.0.0.1:5173</code> (use the URL printed by Vite if that port is occupied). The frontend Vite config proxies <code>/api</code> to FastAPI at <code>127.0.0.1:8000</code>; start the backend first. Stop with Ctrl+C.</p></div>
      <div className="start-run-card"><h4>Terminal 3 · Independent documentation website</h4><Code language="shell">{'cd website\nnpm run dev'}</Code><p>Open the URL printed by Vite. This site is separate from <code>frontend/</code> and does not connect to FastAPI. Its production build goes to <code>website/dist</code>.</p><p>If both Vite servers are running, the default port may already be in use. Vite prints the alternate URL it chooses. Stop the server with Ctrl+C.</p><Code language="shell">{'cd website\nnpm run check\nnpm run build'}</Code></div>
      <InfoCallout label="Two React apps"><p><code>frontend/</code> is the interactive CausalTwin client and uses the FastAPI proxy. <code>website/</code> is a standalone project guide; it neither replaces the workspace nor shares its build output. The Windows demo launcher builds <code>frontend/</code>, not the documentation site.</p></InfoCallout>
    </section>

    <section id="start-explore" className="start-group"><div className="start-heading"><ArrowRight size={15}/><h3>Explore the application</h3></div><p className="start-small">The interactive client has five navigation areas: Overview &amp; Data, What the data shows, Investigation, Test a change, and Generic datasets.</p><div className="start-journey">{journey.map(([title,description,link],index)=><article key={title}><span>{String(index+1).padStart(2,'0')}</span><div><h4>{title}</h4><p>{description}</p><a href={link}>Read the detailed guide <ArrowRight size={11}/></a></div></article>)}</div></section>

    <section id="start-data" className="start-group"><div className="start-heading"><Database size={15}/><h3>Prepare measurement and event data</h3></div><h4 className="start-subheading">Measurement example</h4><p className="start-small">Generic ingestion expects a header row and at least 30 observations; the example below shows only three illustrative rows. The CSV headers must match the declared variable identifiers and declared timestamp column.</p><Code language="csv">{'recorded_at,flow_rate,tank_level\n2026-04-01T10:00:00Z,18.2,61.4\n2026-04-01T10:00:10Z,18.5,61.1\n2026-04-01T10:00:20Z,18.0,61.7'}</Code>
      <h4 className="start-subheading">Matching DatasetSpec excerpt</h4><Code language="json">{'{\n  "identifier": "water_process",\n  "version": "1.0",\n  "domain_identifier": "water_treatment",\n  "variables": [\n    {"identifier":"flow_rate","display_name":"Flow rate","roles":["observed","actionable"],"data_type":"continuous","unit":"L/min","discovery_eligible":true,"estimation_eligible":true,"intervention_eligible":true},\n    {"identifier":"tank_level","display_name":"Tank level","roles":["observed","outcome"],"data_type":"continuous","unit":"%","discovery_eligible":true,"estimation_eligible":true}\n  ],\n  "time": {"timestamp_column":"recorded_at","timezone":"UTC","ordering_policy":"require_monotonic","duplicate_timestamp_policy":"reject","gap_handling_policy":"warn"},\n  "events": null\n}'}</Code>
      <p className="start-small">Generic measurement CSVs can declare continuous, binary, categorical, or integer/count columns. Missing values are not filled in, and numeric values must satisfy the declared type and validation rules.</p>
      <p className="start-small">Uploads are limited to 10 MB, 100,000 data rows, and 256 columns, with at least 30 rows required. Discovery has narrower type support: FCI/KCI accepts continuous and binary variables; PC/Fisher-Z accepts continuous variables only. Declare variable roles and intervention eligibility explicitly.</p>
      <p className="start-small">The separate factory upload route uses a fixed schema: <code>machine_load_setpoint</code>, <code>machine_load</code>, <code>coolant_setpoint</code>, <code>coolant_flow</code>, <code>temperature</code>, <code>vibration</code>, <code>pressure</code>, and binary <code>failure</code>. Do not use it for unrelated datasets.</p>
      <div className="start-table-wrap"><table className="start-table"><thead><tr><th>DatasetSpec role / flag</th><th>Meaning and constraint</th></tr></thead><tbody><tr><th>observed</th><td>Variable is present as a measurement and may be eligible for analysis.</td></tr><tr><th>outcome</th><td>Must also be observed; explicitly identifies an outcome role.</td></tr><tr><th>actionable</th><td>Must also be observed and requires explicit <code>intervention_eligible: true</code>.</td></tr><tr><th>ignored</th><td>Exclusive role; cannot be eligible for discovery, estimation, or intervention.</td></tr><tr><th>Eligibility flags</th><td><code>discovery_eligible</code> and <code>estimation_eligible</code> are explicit. No role or actionability is inferred from the column name.</td></tr></tbody></table></div>
      <h4 className="start-subheading">Separate event CSV example</h4><Code language="csv">{'event_time,event_type,asset_id\n2026-04-01T10:00:05Z,maintenance_notice,pump_7\n2026-04-01T10:00:25Z,operator_note,pump_7'}</Code><p className="start-small">Declare matching event metadata in the DatasetSpec:</p><Code language="json">{'"events": {\n  "event_timestamp_field": "event_time",\n  "event_type_field": "event_type",\n  "entity_field": "asset_id",\n  "timezone": "UTC",\n  "ordering_policy": "preserve",\n  "schema": [\n    {"identifier":"event_time","data_type":"timestamp"},\n    {"identifier":"event_type","data_type":"categorical"},\n    {"identifier":"asset_id","data_type":"string","required":false}\n  ]\n}'}</Code><p className="start-small">Event uploads are separate UTF-8 CSVs, also limited to 10 MB and 100,000 records. To align them, the measurement specification must declare its timestamp column and timezone. Choose a positive fixed window length in seconds. CausalTwin reports events outside the measurement time range; it does not turn events into causal variables.</p>
      <InfoCallout label="Common CSV mistakes" tone="caution"><p>Check unique headers, exact identifier spelling, ISO-like timestamps with an explicit timezone interpretation, numeric finite values, binary 0/1 values, and required fields. Factory-schema upload is a different path: it requires all eight factory variables, finite numeric values, and binary-coded <code>failure</code>.</p></InfoCallout>
      <p className="start-small">For the complete role table, validation rules, and upload flow, see <a href="#generic-dataset-workflow">Generic Dataset Workflow</a>.</p>
    </section>

    <section id="start-mcp" className="start-group"><div className="start-heading"><Command size={15}/><h3>Run the MCP server</h3></div><p className="start-small">From the repository root, install the Python environment as above, then run the declared <code>causaltwin-mcp</code> console entry point:</p><Code language="shell">uv run causaltwin-mcp</Code><p className="start-small">The server communicates over stdio. An MCP client should launch the executable from this checkout: <code>.venv\Scripts\causaltwin-mcp.exe</code> on Windows or <code>.venv/bin/causaltwin-mcp</code> on macOS/Linux. It takes no command-line arguments.</p><p className="start-small">The Cursor example below uses the configuration shape documented in the README. Replace the path with the absolute path on your machine. The example has not been tested by launching Cursor.</p><Code language="json">{'{\n  "mcpServers": {\n    "causaltwin": {\n      "type": "stdio",\n      "command": "C:\\\\path\\\\to\\\\CausalTwin\\\\.venv\\\\Scripts\\\\causaltwin-mcp.exe",\n      "args": []\n    }\n  }\n}'}</Code><p className="start-small">The repository also documents an untested Claude Desktop example. See <a href="#mcp-integration">MCP Integration</a> for the registered tools, resource, and prompt.</p><div className="start-mcp-check"><CircleHelp size={15}/><p>After connecting, check that the client initializes the server and lists tools such as <code>load_telemetry</code> and <code>assess_data_quality</code>. Stop a manually started process with Ctrl+C; a client-managed process stops when you disconnect or close the client. Each MCP server process has its own in-memory session, so separate instances do not share datasets.</p></div></section>

    <section id="start-troubleshoot" className="start-group"><div className="start-heading"><CircleHelp size={15}/><h3>Configuration and troubleshooting</h3></div><div className="start-table-wrap"><table className="start-table troubleshooting-table"><thead><tr><th>Symptom</th><th>Check</th><th>Practical next step</th></tr></thead><tbody>
      <tr><th>uv cannot resolve or install</th><td>Python version, network access, and project lock state.</td><td>Confirm Python 3.11+, then run <code>uv sync --extra dev --locked</code> from the repository root. Read the first package-specific error; avoid deleting the environment as a first response.</td></tr>
      <tr><th>Python import or uvicorn missing</th><td>Was the environment synced from the project root, and does the command use uv?</td><td>Run <code>uv sync --extra dev --locked</code>, then retry the backend command with <code>uv run</code>.</td></tr>
      <tr><th>Port 8000 unavailable</th><td>Another service may already own the API port.</td><td>Identify the process using that specific port and stop it through its normal owner if appropriate. The Vite proxy targets port 8000, so changing the API port also requires matching proxy configuration.</td></tr>
      <tr><th>Frontend cannot reach API</th><td>Backend health endpoint and frontend proxy target.</td><td>Start FastAPI at <code>127.0.0.1:8000</code>, then retry. The browser requests <code>/api</code> through Vite; direct browser navigation to a proxy path is not the health check.</td></tr>
      <tr><th>CSV rejected</th><td>File size/row limits, header uniqueness, required columns, data types, timestamps, and explicit spec roles.</td><td>Read the structured validation issue and correct the source file/specification. Missing measurements are not automatically filled.</td></tr>
      <tr><th>MCP client fails to start or shows no tools</th><td>Configured absolute executable path, Python environment, JSON syntax, and client logs.</td><td>Run <code>uv sync --extra dev --locked</code>; verify the entry-point exists in that environment; use valid JSON without comments/trailing commas; restart or disconnect the configured server in the client. Avoid killing unrelated Python processes.</td></tr>
      <tr><th>Graph history not visible</th><td>Snapshot database path and active dataset identity.</td><td>Snapshots default to the OS application-data directory; configure <code>CAUSALTWIN_GRAPH_SNAPSHOT_DB</code> before API startup to select a path. Back up the SQLite file. Datasets and investigations remain process-local after restart.</td></tr>
    </tbody></table></div><p className="start-small">No additional application environment variables are required by the inspected code. Snapshot default paths: Windows <code>%LOCALAPPDATA%\CausalTwin\graph-snapshots.sqlite3</code>; macOS <code>~/Library/Application Support/CausalTwin/graph-snapshots.sqlite3</code>; Linux <code>${'{XDG_DATA_HOME:-~/.local/share}'}/causaltwin/graph-snapshots.sqlite3</code>. Set <code>CAUSALTWIN_GRAPH_SNAPSHOT_DB</code> before starting FastAPI to choose another filesystem path.</p></section>

    <section id="start-structure" className="start-group"><div className="start-heading"><Database size={15}/><h3>Repository structure</h3></div>
      <p className="start-small">These are the main source, configuration, and evidence paths in the repository. Generated environments, caches, and build outputs are left out so the tree stays useful as a map of the project.</p>
      <RepositoryTree />
      <p className="repo-tree-key">Folder names are teal and end in <code>/</code>; filenames are shown in navy. Scroll horizontally on a narrow screen to read the full tree.</p>
    </section>

    <nav className="start-crosslinks" aria-label="Related guides"><a href="#architecture">Architecture</a><a href="#technology-choices">Technology Choices</a><a href="#generic-dataset-workflow">Generic Dataset Workflow</a><a href="#factory-demonstration">Factory Demonstration</a><a href="#mcp-integration">MCP Integration</a><a href="#limitations">Limitations</a></nav>
  </section>;
}
