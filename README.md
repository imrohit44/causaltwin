# CausalTwin

CausalTwin is a local-first industrial investigation project with a FastAPI backend, a React web application, a local MCP server over stdio, and a configurable synthetic factory simulator. It helps users inspect telemetry, explore possible causal structure, and evaluate whether an intervention effect is identifiable and estimable. It is a research prototype, not an autonomous controller, and has not been validated on real industrial equipment.

## Project Resources

[Access Project Resources (Google Drive)](https://drive.google.com/drive/folders/1rKU9eJPFLCEoW-YnIZ-jnAAM05pObubZ)

## Contents

- [Project overview](#1-project-overview)
- [Why causal investigation](#2-why-it-matters)
- [Architecture and workflow](#3-architecture)
- [MCP capabilities](#4-mcp-capabilities)
- [Installation and local web app](#5-installation)
- [MCP setup](#6-mcp-server-setup)
- [Causal methodology and evidence](#9-causal-methodology)
- [Synthetic factory simulator](#10-synthetic-simulator)
- [Testing and evaluation](#11-testing)
- [Limitations](#13-limitations)
- [Local web application details](#14-local-web-application)
- [Repository layout and license](#12-repository-layout-and-licensing)

## 1. Project overview

Industrial failures are often investigated from sensor traces where several variables move together, operating conditions change over time, and important physical factors are unmeasured. CausalTwin provides a small, auditable workflow for separating descriptive evidence from causal assumptions and for preserving uncertainty rather than forcing a single causal story.

The project includes a configurable synthetic factory simulator, quality and regime monitors, causal discovery and partial-SCM components, an offline evaluation harness, and a local MCP server. The server accepts local CSV telemetry or synthetic simulator telemetry and returns structured reports and lineage-linked artifact IDs; it does not return raw telemetry.

The local web app provides **Overview & Data**, **What the data shows**, **Investigation**, **Test & verify**, **Generic datasets**, and **Saved investigations**. The factory presentation accepts a CSV selection for display, but the selected file's contents do not generate its investigation results: a bundled local sample provides the preview, and the proposed scenario model and recorded simulator evidence are fixed. Use **Generic datasets** for API-backed CSV ingestion, discovery, estimation, and persisted investigations. The API also supports model-based simulation and candidate-based intervention recommendations when their graph, variable, support, and regime checks permit; these outputs remain distinct from simulator measurements.

## 2. Why it matters

Correlation can help identify patterns, but correlated sensor readings alone do not establish which variable caused a failure or what would happen under an intervention. CausalTwin keeps those questions separate:

- Monitoring reports describe observed data quality and statistical changes.
- A discovered edge describes an algorithmic ancestry or PAG relationship under stated assumptions; it is not necessarily a direct physical mechanism.
- Intervention identification checks whether the discovered graph supports a total-effect adjustment strategy.
- Numeric effect estimation is appropriate only after formal identification; the estimator fails closed and can return an abstention when identification, assumptions, or data support checks do not permit an estimate.

## 3. Architecture

1. **Telemetry:** `load_telemetry` registers either a local CSV or observable data from the built-in simulator. In the MCP process, `SessionRegistry` holds session artifacts and links them by `dataset_id`, `report_id`, and `model_id`; simulator loads also retain configuration and seed for session-scoped comparisons. In the FastAPI application, registered dataset contents are persisted by the dataset SQLite store and loaded into the registry as needed. `investigate_failure` uses the most recently registered dataset by default; callers can supply a `dataset_id` to select another registered dataset.
2. **Quality and regime monitoring:** `assess_data_quality` reports schema/value issues. `assess_regime_shift` compares two explicit, non-overlapping half-open row windows `[start, end)`. It does not modify or split the data.
3. **Causal discovery:** `discover_causal_graph` uses the full registered dataset by default and accepts optional half-open row bounds `[start_row, end_row)`. It does not automatically detect or split regimes. Known-boundary evidence is assessed only when boundary positions are explicitly supplied by the caller; omission is reported as unavailable. Neither a missing boundary nor a stable regime-monitor result proves that a window is homogeneous.
4. **Partial SCM:** `build_partial_scm` records dataset provenance and discovery metadata while preserving PAG uncertainty. It does not fit physical structural equations or add mechanism parents.
5. **Identification:** `identify_intervention` applies the existing PAG Generalized Adjustment Criterion (GAC) logic to a selected treatment and outcome.
6. **Effect estimation:** `estimate_causal_effect` uses the registered identification result and matching artifacts. It returns a numeric estimate only for a formally identified total effect; otherwise it preserves the estimator's abstention. Support, data, and stationarity checks remain in force.
7. **Integrated investigation:** `investigate_failure` orchestrates the existing quality, optional regime comparison, windowed discovery, SCM, identification, and eligible estimation stages. It returns a structured report and skips downstream work when prerequisites fail. It does not choose treatment/outcome variables or infer missing regime windows; omitted regime windows are reported as unavailable. Estimation requires a supplied target and explicit single-regime confirmation. An optional `simulator_interventions` mapping runs only explicitly requested simulator experiments; those results remain separate from identified candidates and estimated causal effects, and do not depend on identification succeeding.
8. **Simulator intervention comparison:** `simulate_intervention` compares baseline and one-control-at-a-time simulated outcomes using the registered simulator scenario, matched seed, and common random numbers by simulator stage. It reports measured synthetic outcomes only; these results are not observational causal estimates, real-world predictions, or equipment commands.
9. **Candidate recommendation:** the generic recommendation route evaluates only the candidate values supplied by the caller using the model-based simulation provider. It applies the requested outcome threshold and ranks feasible supplied candidates by distance from baseline. It does not search unlisted values or account for real operational, safety, or financial costs.

The FastAPI workflow API also persists investigation records, suggestions and confirmations, graph references, and prediction runs. It keeps observational discovery reports and engineer-declared graphs as distinct origins. Their reports retain their native status and evidence types; a conditional prediction on an engineer-declared graph is not a PAG-GAC identified effect, and neither report represents a real-world outcome measurement.

### HTTP workflows

- `POST /api/datasets/ingest` registers a CSV with an explicit `DatasetSpecification`; `POST /api/datasets/{dataset_id}/events/ingest` accepts event records separately.
- `POST /api/datasets/{dataset_id}/investigations` runs specification-driven observational discovery. The configured tracks are FCI with KCI and PC with Fisher's Z; unsupported inputs or insufficient class balance can stop discovery.
- `/api/datasets/{dataset_id}/effects` performs the separate identification and observational estimation workflow. It may abstain; it does not execute a real intervention.
- `/api/datasets/{dataset_id}/interventions/simulate` performs fitted-model simulation using a supported discovered graph. `/api/datasets/{dataset_id}/interventions/recommend` evaluates caller-supplied candidate values with that simulation path; it does not search values the caller omitted.
- `/api/workflow-investigations` creates and retrieves persisted investigations, records confirmations and graph references, and stores prediction runs. Its prediction route dispatches by the graph already attached to the investigation: observational runs retain `SIMULATED` / `ABSTAINED` / `UNSUPPORTED`; engineer-declared conditional runs retain their separate `CONDITIONALLY_PREDICTED` / `ABSTAINED` / `UNSUPPORTED` vocabulary.
- `/api/health` is a liveness check; `/api/ready` checks local persistence readiness; `/docs` serves FastAPI's generated API reference when the service is running.

These model-based API predictions are not simulator measurements. Separately, `POST /api/interventions/simulate` runs the configured synthetic factory simulator; none of these routes controls physical equipment.

The declarative dataset contract in `causaltwin.specification` describes variable identifiers, display names, roles, data types, units, eligibility, validation constraints, time axes, and separate event schemas. `observed` is required for analysis; `outcome` may be combined with `observed`; `actionable` must be observed and explicitly set `intervention_eligible=True`; `ignored` cannot be combined with other roles or analysis eligibility. Eligibility is never inferred from a variable name. Capability assessment checks schema structure and declared type compatibility only; it does not establish sample sufficiency, causal identification, positivity, valid intervention evidence, or model accuracy.

The MCP server's session registry is process-local. The FastAPI application uses dedicated SQLite stores for uploaded dataset contents, graph snapshots, engineer-declared graphs, investigations, and prediction runs. On Render, these stores require the configured persistent disk to survive restarts; the optional ephemeral mode is explicitly non-durable. See [uploaded dataset persistence](#uploaded-dataset-persistence) for paths and deployment requirements.

## 4. MCP capabilities

The server registers these nine tools:

| Tool | Purpose |
|---|---|
| `load_telemetry` | Register observable telemetry from a local CSV or the built-in simulator. |
| `simulate_intervention` | Compare seeded baseline and intervention outcomes in a registered simulator scenario only. |
| `assess_data_quality` | Assess a registered dataset without changing it. |
| `assess_regime_shift` | Compare two caller-specified telemetry windows. |
| `discover_causal_graph` | Discover a graph from the full dataset or a selected row window, optionally assessing caller-supplied known boundary positions. |
| `build_partial_scm` | Build a conservative PartialSCM linked to a dataset and report. |
| `identify_intervention` | Evaluate identification for a treatment/outcome pair. |
| `estimate_causal_effect` | Estimate a supported total-effect contrast from a registered identification result. |
| `investigate_failure` | Orchestrate an evidence-led investigation, optionally including explicitly requested simulator comparisons. |

Read-only graph resource template:

```text
causaltwin://datasets/{dataset_id}/reports/{report_id}/models/{model_id}/graph
```

It returns strict JSON containing the registered discovery report and corresponding PartialSCM, including graph nodes, PAG endpoint marks, and SCM provenance. It does not include raw telemetry.

Prompt: `investigate_industrial_failure`, with required arguments `dataset_id`, `report_id`, and `model_id`. It guides the client through the workflow but does not execute tools during prompt retrieval.

## 5. Installation

Python 3.11 or newer is required. Clone the repository, then create and install an editable environment with the development extra:

```bash
git clone https://github.com/imrohit44/causaltwin.git
cd causaltwin
```

```bash
python -m venv .venv
```

```powershell
# Windows PowerShell
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

```bash
# macOS or Linux
.venv/bin/python -m pip install -e ".[dev]"
```

The package dependencies and `causaltwin-mcp` console entry point are declared in [`pyproject.toml`](pyproject.toml). The simulator defaults used by the installed package are under `src/causaltwin/configs/`; [`configs/simulator.yaml`](configs/simulator.yaml) is the project-level copy used by scripts and readers.

For the browser application, install Node.js and npm, then install the locked frontend dependencies:

```powershell
cd frontend
npm ci
```

The factory presentation's selected CSV is not sent to the backend. CSVs submitted through **Generic datasets** are sent to the configured FastAPI server, validated against a dataset specification, and stored by its SQLite dataset store. MCP telemetry remains scoped to its local MCP server process.

## 6. MCP server setup

CausalTwin runs as a **local-first MCP server over stdio**. An MCP client starts the process and communicates over stdin/stdout. There is no hosted CausalTwin MCP endpoint. Protocol output uses stdout; server logs go to stderr.

Create and install the project environment from the repository root:

```powershell
py -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
```

On macOS/Linux:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e ".[dev]"
```

The package entry point is `causaltwin-mcp`, declared in [`pyproject.toml`](pyproject.toml) as `causaltwin.mcp.server:main`. Launch it from the repository root with:

```powershell
.\.venv\Scripts\causaltwin-mcp.exe
```

```bash
.venv/bin/causaltwin-mcp
```

The entry point uses the installed environment, so `PYTHONPATH` and a special working directory are not required. Simulator configuration is loaded from the installed package. For `load_telemetry` with a CSV, use a local path visible to the server process; an absolute path avoids dependence on the MCP client's working directory. Telemetry and analysis artifacts live in that process's memory and are cleared when it exits.

### Claude Desktop on Windows

In Claude Desktop, open **Settings > Developer > Edit Config** and add this entry to `%APPDATA%\Claude\claude_desktop_config.json`. The command path below matches this checkout at `D:\SpectoV`; change it if your repository or virtual environment is elsewhere.

```json
{
  "mcpServers": {
    "causaltwin": {
      "command": "D:\\SpectoV\\.venv\\Scripts\\causaltwin-mcp.exe",
      "args": []
    }
  }
}
```

On macOS, use the absolute path to `.venv/bin/causaltwin-mcp` in the same entry, such as `/Users/your-name/CausalTwin/.venv/bin/causaltwin-mcp`. The usual Claude Desktop config path on macOS is `~/Library/Application Support/Claude/claude_desktop_config.json`. Restart Claude Desktop after editing. The manual local-server example has not been tested in Claude Desktop. See [Claude Desktop local MCP guidance](https://support.claude.com/en/articles/10949351-getting-started-with-local-mcp-servers-on-claude-desktop).

### Cursor on Windows

Create or edit `.cursor/mcp.json` in the project where Cursor should expose the server. This example uses the absolute path for this checkout:

```json
{
  "mcpServers": {
    "causaltwin": {
      "type": "stdio",
      "command": "D:\\SpectoV\\.venv\\Scripts\\causaltwin-mcp.exe",
      "args": []
    }
  }
}
```

On macOS/Linux, set `command` to the absolute path to `.venv/bin/causaltwin-mcp`, for example `/Users/your-name/CausalTwin/.venv/bin/causaltwin-mcp`. Cursor also supports a user-level `~/.cursor/mcp.json`. Restart or reload Cursor to discover the server. This example has not been tested in Cursor. See [Cursor's MCP configuration guide](https://cursor.com/guides/coding-agent-mcp).

These are local command-based configurations; they do not use an HTTP URL. Keep Windows backslashes doubled in JSON, omit comments and trailing commas, and merge the `causaltwin` entry into an existing `mcpServers` object rather than replacing other entries.

## 7. Registered MCP capabilities and troubleshooting

The server registers these nine tools:

| Tool | Description |
|---|---|
| `load_telemetry` | Register observable telemetry from a local CSV or the built-in simulator. |
| `simulate_intervention` | Compare paired baseline and intervention outcomes in the synthetic simulator; it does not operate real equipment. |
| `assess_data_quality` | Assess a registered telemetry dataset without modifying it. |
| `assess_regime_shift` | Compare two explicitly selected telemetry windows for statistical regime shifts. |
| `discover_causal_graph` | Discover a graph from registered observable telemetry. |
| `build_partial_scm` | Build a conservative PartialSCM from a dataset and discovery report. |
| `identify_intervention` | Evaluate PAG-GAC identification for a treatment/outcome pair using registered artifacts. |
| `estimate_causal_effect` | Estimate a supported total causal contrast from registered artifacts. |
| `investigate_failure` | Run the session-scoped quality, regime, discovery, identification, and estimation workflow; optional simulator comparisons must be explicitly requested. |

One read-only JSON resource template is registered: `causaltwin_graph`, at `causaltwin://datasets/{dataset_id}/reports/{report_id}/models/{model_id}/graph`. It returns the registered discovery graph and corresponding PartialSCM. One prompt, `investigate_industrial_failure` (title: `Investigate an Industrial Failure`), guides an investigation and requires `dataset_id`, `report_id`, and `model_id`; retrieving the prompt does not run tools.

### Troubleshooting

- **Command not found or server exits immediately:** confirm the client points to the executable inside the environment where CausalTwin was installed. Reinstall into that environment with `.venv/bin/python -m pip install -e ".[dev]"` on macOS/Linux or `.\.venv\Scripts\python.exe -m pip install -e ".[dev]"` on Windows.
- **Missing Python package/dependency:** install CausalTwin into the environment referenced by the configured executable, then use that same absolute executable path in the client configuration.
- **Invalid JSON:** double each Windows path backslash, remove comments/trailing commas, and make sure strings and keys use double quotes.
- **Process starts but no tools appear:** restart the MCP client, check its MCP logs for stdio startup errors, and verify the configured command runs directly in a terminal.

The Claude Desktop and Cursor examples above have not been launched in those clients. The stdio protocol is tested by the repository's MCP tests.

## 8. Example investigation

For an integrated MCP investigation, report/model IDs are managed internally. Supply the treatment/outcome pair and only the windows and effect values supported by the investigation context:

```text
investigate_failure({
  "treatment": "<supported variable>",
  "outcome": "<supported variable>",
  "dataset_id": "<optional registered dataset ID>",
  "start_row": <optional inclusive discovery row>,
  "end_row": <optional exclusive discovery row>,
  "known_boundary_positions": [<optional caller-authorized positions>],
  "regime_reference_start": <optional inclusive reference row>,
  "regime_reference_end": <optional exclusive reference row>,
  "regime_current_start": <optional inclusive current row>,
  "regime_current_end": <optional exclusive current row>,
  "target_value": <optional numeric treatment value>,
  "single_regime_confirmed": false
})
```

If no dataset ID is given, the most recently registered dataset in this server's in-memory registry is used. Regime-monitor windows must be supplied as a complete pair of reference/current windows; otherwise observational regime assessment is reported as unavailable. A missing target or unconfirmed stationarity causes estimation to be skipped, and a stable monitor result does not itself confirm stationarity.

This sequence uses a local CSV that contains only the permitted observable columns. Replace the path and window boundaries with values supplied by the data owner; do not infer them from tool output. For discovery, the registered dataset must represent a homogeneous period. If a regime change is found, prepare a single-regime CSV and register that dataset separately before discovery.

```text
load_telemetry({"source": "csv", "path": "<absolute-path-to-local-observable.csv>"})
  -> dataset_id = <returned dataset_id>

assess_data_quality({"dataset_id": dataset_id})
assess_regime_shift({
  "dataset_id": dataset_id,
  "reference_start": <provided integer>,
  "reference_end": <provided integer>,
  "current_start": <provided integer>,
  "current_end": <provided integer>
})

discover_causal_graph({
  "dataset_id": dataset_id,
  "start_row": <optional inclusive row position>,
  "end_row": <optional exclusive row position>,
  "known_boundary_positions": <optional positions supplied by an authorized source>
})
  -> report_id = <returned report_id>
build_partial_scm({"dataset_id": dataset_id, "report_id": report_id})
  -> model_id = <returned model_id>

read the resource:
causaltwin://datasets/{dataset_id}/reports/{report_id}/models/{model_id}/graph

identify_intervention({
  "dataset_id": dataset_id,
  "report_id": report_id,
  "model_id": model_id,
  "treatment": "<supported variable>",
  "outcome": "<supported variable>"
})
  -> identification_id = <returned identification_id>
```

Only if the returned identification status is `IDENTIFIED`, request `estimate_causal_effect` with those same lineage IDs, the returned `identification_id`, and a justified numeric `target_value`. Set `single_regime_confirmed` to true only when the evidence supports that confirmation. Preserve any `UNSUPPORTED` or `INSUFFICIENT_DATA` result; do not invent an effect value.

For the built-in simulator defaults, `configs/simulator.yaml` sets `regime_shift_timestep` to row 5,000 in a 10,000-row run. A caller may explicitly supply that position as `known_boundary_positions: [5000]` when its source and row indexing authorize that metadata. Loading simulator data does not silently attach this value to discovery. The explicit monitoring windows are `[0, 5000)` and `[5000, 10000)`. A supplied boundary strictly inside the discovery window is reported as crossed; one at either endpoint is not. No boundary supplied inside a window is not proof of regime homogeneity and does not establish whether a causal mechanism changed.

## 9. Causal methodology

### Evidence and claims

- **Observational findings** describe associations, data quality, or statistical differences computed from recorded rows. They do not alone establish causal effects.
- **Identified effects** mean the current graph and identification method support an estimand under their assumptions. Identification does not produce a number by itself.
- **Estimated effects** are model-based numerical contrasts returned only after the estimator’s identification and support gates. They remain conditional on assumptions and data quality.
- **Synthetic simulator measurements** are outcomes from executing a controlled change in this project’s simulator. They are not real equipment results or observational estimates.
- **Background-knowledge-oriented edges** reflect explicitly supplied system constraints. They must not be presented as orientations learned from observations.
- **Abstentions and limitations** mean the available method, assumptions, or data did not support a reliable answer. An abstention is not a zero effect and does not prove that an effect is absent.

The UI labels these evidence types where they appear. Precomputed benchmark reports are offline synthetic evidence and are not rerun when a page opens.

- **FCI/KCI is the default discovery configuration.** FCI does not assume causal sufficiency and reports a PAG that can retain circles, arrowheads, and other uncertainty. A definite directed PAG edge expresses ancestry under the algorithm's assumptions, not necessarily a direct physical mechanism.
- **PC/Fisher-Z is a comparison baseline.** It assumes causal sufficiency and linear-Gaussian relationships; the binary `failure` variable is excluded from that track. KCI processes `failure` as numeric 0/1, which can be poorly calibrated when failure events are rare. Optional setpoint-tier background knowledge encodes constraints; it is not evidence learned from the telemetry.
- **Identification uses PAG-GAC for total effects.** Direct-effect identification and some uncertain/undirected graph cases are unsupported. `UNSUPPORTED` means this implementation did not support the requested identification; it is not proof of non-identifiability.
- **Estimation uses additive outcome-regression g-computation** (OLS for continuous outcomes and logistic regression for binary outcomes). The default baseline is the observed mean treatment value. The estimator requires explicit single-regime confirmation and checks marginal and heuristic conditional treatment support. Those support checks do not prove positivity. A non-estimated result remains an abstention, not a numeric estimate.
- **Structural models and simulation are separate from identification.** `PartialSCM` preserves discovery and graph provenance; it does not itself fit physical structural equations. The model-based simulation providers fit supported OLS/logistic mechanisms from observational data and propagate them over supported directed graphs. Engineer-declared graph predictions remain conditional on those declarations. These predictions are not formal identification results or simulator measurements.
- **Offline synthetic benchmark:** [`scripts/benchmark_discovery.py`](scripts/benchmark_discovery.py) defaults to three repetitions and a 400-row discovery cap. The committed [`results/discovery_benchmark.json`](results/discovery_benchmark.json) records FCI/KCI on the eight observable variables and PC/Fisher-Z on seven continuous variables, evaluated on separate 5,000-row pre- and post-shift windows from the default 10,000-row simulator. Uniform random subsampling does not establish IID observations. These benchmark results measure this synthetic setup only.
- **Regime-specific graph recovery:** [`scripts/evaluate_regime_discovery.py`](scripts/evaluate_regime_discovery.py) evaluates pre-shift, post-shift, and full-transition windows with recorded simulator/discovery seeds. It reports adjacency recovery, fully resolved directed-edge recovery, PAG ambiguity, incorrect orientations, conditional SHD, temperature/failure direct-edge claims, and runtime. Each algorithm is scored against its own variable-matched latent projection. FCI/KCI includes binary `failure`; PC/Fisher-Z excludes it and assumes causal sufficiency, so the tracks are not treated as directly comparable graph-accuracy scores. The simulator DAG is structurally invariant across its regimes, although the coolant-to-temperature coefficient changes.
- **Effect estimation:** [`scripts/evaluate_effects.py`](scripts/evaluate_effects.py) exports two separate tracks. `end_to_end` runs real FCI/KCI discovery for pre-shift, post-shift, and full-transition windows, preserves the discovered edges/limitations, and mirrors production preflight: identification, possible-path, and stationarity blocks skip estimation rather than being reported as estimator abstentions. `gate_isolation` uses explicitly labelled hand-constructed PAG fixtures to demonstrate a numerical estimate, an out-of-support estimator abstention, and a stationarity-preflight skip; these fixtures are not evidence that FCI/KCI recovered those graphs. Both tracks use matched simulator `do()` contrasts only as offline references. MAE, RMSE, and confidence-interval coverage are computed only for numerical estimates with aligned estimands; abstentions and skipped cases contribute no numerical error, and unscored expected-gate cases remain unscored.

  Case-level `case_status` is `ESTIMATED` when a numerical effect is returned and `ABSTAINED` when a required stage blocks it. `estimation_status` is `ESTIMATED` for a returned estimate, `ABSTAINED` only when the estimator ran and returned no estimate, `SKIPPED` when a production preflight prevented the estimator call, and `NOT_REACHED` when an earlier data-quality gate prevented discovery. Every blocked case records `first_blocking_stage` and `first_blocking_reason`; stage results are separately recorded in `stages`. These offline oracle values are never exposed through MCP/runtime reports and synthetic results do not establish real-world industrial validity.

The committed default report records 10/12 end-to-end estimates: 11 cases stopped at the missing-possible-path preflight and one at identification because endpoint orientation was insufficient. All 12 estimator calls were skipped, so end-to-end MAE, RMSE, and confidence-interval coverage are null; six expected support/stationarity cases remain unscored because their designated gates were masked upstream. The separate gate-isolation track produced one estimate (machine-load-setpoint to temperature; absolute error 0.1190) and two correctly labelled abstentions: coolant-setpoint support and withheld stationarity confirmation. The single gate estimate is a fixture check, not evidence that the telemetry discovery recovered that graph.

## 10. Synthetic simulator

The default [`configs/simulator.yaml`](configs/simulator.yaml) generates 10,000 observations and changes the coolant-to-temperature coefficient at row 5,000, from `0.85` to `0.45`. This represents reduced cooling effectiveness after a simulated coolant-pump degradation.

The eight observable variables are `machine_load_setpoint`, `machine_load`, `coolant_setpoint`, `coolant_flow`, `temperature`, `vibration`, `pressure`, and `failure`. Hidden simulator state includes `internal_stress`, failure probability, the coolant coefficient, regime, and timestep; it is not part of the observable telemetry exposed by the MCP tools.

The causal trap is that temperature and failure can be associated without temperature being a direct cause of failure. In the simulator, machine load contributes to temperature and to vibration/pressure, while hidden mechanical stress driven by load, vibration, and pressure drives failure. A sensor correlation alone therefore does not identify a physical failure mechanism.

The simulator's `do()` API can replace the equations for `machine_load_setpoint` and `coolant_setpoint` in synthetic runs. Those interventions are simulator-only. The MCP server does not operate equipment or execute real-world interventions; its effect estimator analyzes registered observational data.

`simulate_intervention` requires a simulator-backed dataset registered in the current MCP session. The optional `dataset_id` selects a specific scenario; otherwise the current dataset must have simulator context. The returned `scenario_id` identifies that simulator-backed dataset. It accepts only the simulator's actionable controls, `machine_load_setpoint` and `coolant_setpoint`, and rejects values outside configured operating limits. Baseline and intervention runs use the same simulator configuration, observation count, seed, and stage-specific random streams. The response's `baseline_control_value` is the mean setpoint observed in the unmodified baseline run. All reported metrics are simulator-measured synthetic outcomes, kept separate from observational causal estimates and simulator ground-truth structures.

`investigate_failure` can opt in by supplying `simulator_interventions` as an explicit mapping, for example `{"coolant_setpoint": 38.0, "machine_load_setpoint": 0.25}`. Omission leaves the simulation stage `NOT_REQUESTED`; values are never selected automatically. Experiments use the selected dataset's simulator scenario and remain labelled exploratory even if identification abstains. Missing simulator context and per-control validation or execution failures are reported in the simulation stage without discarding completed causal results.

## 11. Testing

Install the development extra, then run:

```bash
pytest tests/test_mcp_server.py -v
pytest tests/test_regime_evaluation.py -v
pytest -q
```

For CSV ingestion, FastAPI, and local startup regression checks, use the project environment and test module directly:

```powershell
.\.venv\Scripts\python.exe -m pytest -q tests/test_api.py
```

For frontend checks:

```powershell
cd frontend
npm run check
npm run build
```

The pre/post discovery benchmark can be run separately with:

```bash
python scripts/benchmark_discovery.py --repeats 3 --samples 400
```

It writes `results/discovery_benchmark.json` by default and can overwrite that report. The script's supported options are defined in [`scripts/benchmark_discovery.py`](scripts/benchmark_discovery.py).

The reproducible three-window evaluation can be run with:

```bash
python scripts/evaluate_regime_discovery.py --seeds 42 43 44 --samples 400
```

It writes strict JSON to `results/regime_discovery_evaluation.json` by default. The report records half-open row windows, simulator and discovery seeds, sample counts, variable sets, endpoint-preserving edges, metrics, and runtime. Reported runtime varies by machine; graph discovery remains deterministic for fixed data and seeds. The evaluation is offline and does not tune discovery settings against ground truth.

The effect-estimation evaluation is run with:

```bash
python scripts/evaluate_effects.py --obs-seed 42 --max-samples 400 --oracle-repeats 10 --bootstrap 200
```

It writes strict JSON to `results/effect_evaluation.json` by default. Each case records its intervention, outcome, selected half-open window, seeds, oracle contrast, estimate or abstention, confidence interval, and runtime. Aggregate error metrics exclude abstentions and are `null` when no comparable estimate exists. The oracle uses deterministic paired simulator runs; runtime fields are excluded from exact reproducibility comparisons. This benchmark evaluates the synthetic configuration only and does not establish real-world causal validity.

## 12. Repository layout and licensing

- `src/causaltwin/`: simulator, monitoring, discovery, SCM, estimation, evaluation, and MCP implementation.
- `api/`: FastAPI routes used by the local web application.
- `frontend/`: React/TypeScript/Vite client and lockfile.
- `tests/`: backend tests.
- `configs/` and `src/causaltwin/configs/`: project and packaged simulator configuration copies.
- `results/`: canonical evidence and precomputed offline evaluation outputs.
- `scripts/`: maintained benchmark, validation, sweep, and local demo utilities.

The exploratory [`scripts/demo_e2e.py`](scripts/demo_e2e.py) and [`scripts/demo_inspection.py`](scripts/demo_inspection.py) scripts run offline simulator diagnostics and print simulator ground-truth information; they are not application runtime paths. [`scripts/generate_diagnostic_report.py`](scripts/generate_diagnostic_report.py) is an offline report generator that overwrites `results/diagnostic_report.json` when run. Do not run it unless intentionally regenerating that canonical artifact.

## License

CausalTwin is released under the [MIT License](LICENSE).

## 13. Limitations

- Finite-sample conditional-independence tests can be unstable; rare binary failures, collinearity, numeric encoding, and temporal dependence can affect discovery.
- Regime-monitor thresholds are heuristic effect-size cutoffs, not significance tests. The monitor compares supplied windows and does not confirm homogeneity. Discovery does not automatically detect or split regimes; known-boundary evidence is limited to positions explicitly supplied by the caller and is distinct from monitoring and causal discovery results.
- A discovered PAG represents uncertainty and ancestry under assumptions, not a verified physical mechanism or a real-world causal graph. The PC baseline additionally assumes causal sufficiency.
- Effect estimation relies on an additive regression model and heuristic support diagnostics. The support heuristic does not establish positivity, and data-dependent or temporal assumptions may be violated.
- Validation and benchmark results are synthetic only. No real industrial deployment or validation is claimed.
- The MCP server does not execute interventions on industrial equipment. Real-world intervention execution and equipment recommendations are outside this project's capabilities.
- `UNSUPPORTED` is not proof of non-identifiability, and not every investigation will yield an identified effect or an estimate.

## 14. Local web application

The React + TypeScript client separates the local factory presentation from the API-backed Generic datasets and Saved investigations workspaces. Overview & Data accepts a CSV as presentation input and displays its filename and size; the selected file's contents do not drive the factory scenario. The bundled `frontend/public/data/factory-sample.csv` supplies the local sample preview, while the Investigation scenario model and recorded simulator evidence remain the same for every selected CSV. Use Generic datasets for actual API-backed CSV ingestion and analysis.

Development mode uses two terminals. Install the Python development extra, which includes Uvicorn, then start the API from the repository root:

```powershell
.\.venv\Scripts\python.exe -m uvicorn api.server:app --host 127.0.0.1 --port 8000
```

In a second terminal:

```powershell
cd frontend
npm run dev
```

Open the Vite URL, normally `http://127.0.0.1:5173`; Vite proxies `/api` requests to FastAPI.

For a single-process judge/demo mode, build the frontend and start the API with:

```powershell
.\scripts\start_demo.ps1
```

On Linux or macOS, use the equivalent launcher:

```bash
bash scripts/start_demo.sh
```

This runs the production build and starts FastAPI at `http://127.0.0.1:8000`. When `frontend/dist` exists, FastAPI serves it after API routes. Stop the server with Ctrl+C. Without a production build, use the two-terminal Vite workflow.

On **Overview & Data**, choose a CSV to see its filename, size, and accepted state. This is a frontend presentation flow: it loads the bundled local factory sample for the preview, and the selected CSV does not alter Investigation or Test & verify results. The local preview contains 1,000 rows. For real CSV ingestion, open **Generic datasets**, where the API-backed specification and validation workflow is available.

The supported variables are `machine_load_setpoint`, `machine_load`, `coolant_setpoint`, `coolant_flow`, `temperature`, `vibration`, `pressure`, and `failure`. The current data-quality and discovery pipeline requires all eight; extra CSV columns may remain unmapped. Upload accepts UTF-8 `.csv` files up to 10 MB and 100,000 data rows, with at least 30 rows. Headers and mappings must be unique, and mappings must be one-to-one. Values must be finite and numeric with no blanks or missing values; the system does not impute. `failure` must use 0/1 coding. Passing these format checks means data can enter the pipeline; it does not prove the data supports a causal conclusion.

The factory presentation's CSV picker uses a frontend asset and does not call the factory data API. Separately, `POST /api/data/preview` parses a bounded CSV and `POST /api/data/upload` validates and registers observations for the API-backed workflows. `POST /api/investigations` calls the existing orchestration. Uploaded datasets have no simulator configuration, so `POST /api/interventions/simulate` is only available for the built-in simulator dataset. `GET /api/health` reports API availability. `GET /api/evidence` reads the canonical precomputed JSON artifacts under `results/`, labels them as synthetic simulator evidence, and reports source-declared seeds where present; missing or invalid evidence returns HTTP 503. API validation errors use HTTP 422, missing datasets use 404, and `/docs` exposes the generated OpenAPI reference. MCP remains a separate stdio process.

### Specification-driven CSV ingestion

`POST /api/datasets/ingest` accepts a UTF-8 CSV plus a JSON `specification_json` multipart field. It validates declared continuous, binary, categorical, and integer/count variables; retains the declared timestamp and all extra columns; and registers the dataset in the local session. Files are limited to 10 MB, 100,000 data rows, 256 columns, and at least 30 observations. A declared event schema can be uploaded separately to `POST /api/datasets/{dataset_id}/events/ingest`; events remain outside the measurement table and are not automatically included in causal discovery.

For example, a water-process dataset can declare `flow_rate` and `tank_level` without factory columns. Save this as `water-spec.json`:

```json
{
  "identifier": "water_process",
  "version": "1",
  "domain_identifier": "water_treatment",
  "variables": [
    {"identifier": "flow_rate", "display_name": "Flow rate", "roles": ["observed", "actionable"], "data_type": "continuous", "unit": "L/min", "discovery_eligible": true, "estimation_eligible": true, "intervention_eligible": true},
    {"identifier": "tank_level", "display_name": "Tank level", "roles": ["observed", "outcome"], "data_type": "continuous", "unit": "%", "discovery_eligible": true, "estimation_eligible": true}
  ],
  "time": {"timestamp_column": "recorded_at", "timezone": "UTC", "ordering_policy": "require_monotonic", "duplicate_timestamp_policy": "reject", "gap_handling_policy": "warn"}
}
```

With matching CSV headers and at least 30 rows, upload it from PowerShell:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/datasets/ingest `
  -F "file=@water.csv;type=text/csv" `
  -F "specification_json=<water-spec.json" `
  -F "selected_outcome=tank_level" `
  -F "selected_treatment=flow_rate"
```

The response includes validation, declared roles/types, timestamp availability, preserved unmapped columns, and structural capability results. To run discovery on the registered generic dataset, send a second request using its returned dataset ID:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/datasets/<dataset-id>/investigations `
  -H "Content-Type: application/json" `
  -d '{"method":"pc_fisherz","selected_variables":["flow_rate","tank_level"],"alpha":0.05,"max_samples":400,"seed":42}'
```

The sample contains at least 30 rows. A half-open row window can be supplied when the specification declares an ordered time axis, and its end row must not exceed the row count. `fci_kci` supports declared continuous and binary variables (binary values use numeric 0/1 encoding and may have limited calibration). `pc_fisherz` supports declared continuous variables only. Categorical and integer/count variables can be ingested but are explicitly unsupported for these discovery tracks; they are never silently encoded. The response retains graph endpoint marks, dataset fingerprint, specification version, selected-variable metadata, window, method, and discovery configuration. Passing validation or receiving a graph does not establish causal identifiability, estimator eligibility, or intervention prediction. Event records remain separate and are not ingested by this measurement endpoint.

If the discovered graph formally identifies a total effect, the observational estimator can be requested separately:

```powershell
curl.exe -X POST http://127.0.0.1:8000/api/datasets/<dataset-id>/effects `
  -H "Content-Type: application/json" `
  -d '{"investigation_id":"<investigation-id>","treatment":"flow_rate","outcome":"tank_level","target_value":20,"baseline_value":15,"single_regime_confirmed":true}'
```

Only declare the selected treatment as actionable/intervention-eligible in the specification when that claim is justified, and confirm one consistent regime only when you have evidence for it. The endpoint may return an identification failure or estimation abstention; it does not execute an intervention, and an observational estimate is not a simulator measurement or proof of real-world causal validity.

Benchmark results in `results/` are precomputed offline evidence, not live dashboard results. The default discovery report records FCI/KCI adjacency F1 of 0.532 pre-shift and 0.634 post-shift; PC/Fisher-Z records 0.800 and 0.800 on its seven-variable continuous track. The variable sets and assumptions differ, so these scores do not support a direct ranking. Both tracks report zero directed-edge F1 and zero false direct temperature-to-failure claims in the committed three-repeat report. The committed end-to-end effect evaluation reports 10/12 numeric estimates, with 11 cases blocked by a missing possible path and one by insufficient graph orientation. Its separate gate-isolation track contains one estimate from a hand-constructed fixture; that fixture is not evidence of graph recovery. These results describe this synthetic simulator only.

For the current judge-facing UI sequence, see [`JUDGE_DEMO.md`](JUDGE_DEMO.md): problem statement, proposed model, association-versus-intervention explanation, frontend scenario estimate, recommendation, recorded simulator comparison, and then the separate dataset-discovery/MCP evidence. The Investigation page's proposed graph and calculations are frontend scenario content, not FCI/KCI discoveries. **Test & verify** reads committed paired simulator evidence for listed settings; opening the page does not run a new simulation. These synthetic measurements remain separate from the frontend estimates and from uploaded observations.

### Graph snapshot history

Generic graph snapshots are stored in a local SQLite database. By default, CausalTwin uses the per-user application data directory:

- Windows: `%LOCALAPPDATA%\CausalTwin\graph-snapshots.sqlite3`
- macOS: `~/Library/Application Support/CausalTwin/graph-snapshots.sqlite3`
- Linux: `${XDG_DATA_HOME:-~/.local/share}/causaltwin/graph-snapshots.sqlite3`

Set `CAUSALTWIN_GRAPH_SNAPSHOT_DB` before starting FastAPI to select another filesystem path. The database and schema are initialized at application startup. Writes are transactional; snapshots are append-only, and failed window records are retained. Snapshot retrieval and comparison continue to work after restart without the original in-memory investigation report. Creating new snapshots still requires the source dataset in the current session.

The four snapshot routes are `POST /api/datasets/{dataset_id}/graph-snapshots`, `GET /api/datasets/{dataset_id}/graph-snapshots`, `GET /api/datasets/{dataset_id}/graph-snapshots/{snapshot_id}`, and `POST /api/datasets/{dataset_id}/graph-snapshots/compare`. Comparison requires matching dataset fingerprint, specification version, method, selected variables, and discovery configuration. It reports graph representation changes and does not establish causal changes.

Back up the configured database like other local SQLite data. For a consistent copy while the API is running, use SQLite's online backup API; alternatively stop FastAPI cleanly before copying the database file. Do not remove the database to clear snapshots: no automatic deletion or reset operation is provided. If a still-running process has in-memory snapshots when storage is attached during startup, the registry migrates those records into SQLite and fails explicitly on conflicting IDs rather than dropping them.

### Uploaded dataset persistence

Datasets uploaded through the FastAPI application are stored in a local SQLite database so the returned dataset ID remains usable after an API process restart. The default paths are `%LOCALAPPDATA%\\CausalTwin\\datasets.sqlite3` on Windows, `~/Library/Application Support/CausalTwin/datasets.sqlite3` on macOS, and `${XDG_DATA_HOME:-~/.local/share}/causaltwin/datasets.sqlite3` on Linux. Set `CAUSALTWIN_DATASET_DB` to choose a different database file. The upload path retains the existing 10 MB file and 100,000-row limits; stored rows are loaded for a request rather than kept indefinitely in the in-memory session registry.

Render's default filesystem is ephemeral. By default, the backend refuses to start unless all five SQLite paths are explicitly configured under the mounted `/var/data` disk; the checked-in `render.yaml` supplies these values. Persistent disks require a paid Render web service. The service keeps the single Uvicorn worker and must remain one instance because Render disks cannot scale out. Disk-backed deploys stop the old instance before starting the replacement, so expect brief downtime. `/api/health` reports process liveness; `/api/ready` verifies that the configured databases can be opened.

For an intentionally non-durable Render deployment, set `CAUSALTWIN_ALLOW_EPHEMERAL_SQLITE=true` and leave all five `CAUSALTWIN_*_DB` path variables unset. CausalTwin then creates five separate SQLite files under a dedicated temporary directory on that instance. Readiness reports `persistence: ephemeral` so this mode is not represented as durable. **Data in this mode can be lost on restart, redeployment, or instance replacement.** Do not use it for investigations or results that must be retained. Partial path configuration does not activate ephemeral mode. Back up persistent databases with SQLite's online backup API or after stopping the service cleanly.

The Render paths are `CAUSALTWIN_DATASET_DB=/var/data/datasets.sqlite3`, `CAUSALTWIN_GRAPH_SNAPSHOT_DB=/var/data/graph-snapshots.sqlite3`, `CAUSALTWIN_ENGINEER_GRAPH_DB=/var/data/engineer-graphs.sqlite3`, `CAUSALTWIN_INVESTIGATION_DB=/var/data/investigations.sqlite3`, and `CAUSALTWIN_PREDICTION_RUN_DB=/var/data/prediction-runs.sqlite3`. The observational and engineer-declared prediction tables share the last database file while remaining separate tables. Do not reuse one path for the other stores.
