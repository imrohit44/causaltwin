# Judge demo guide

CausalTwin is a local investigation prototype. The built-in factory telemetry and the sample upload file are synthetic; simulator measurements are not predictions for real equipment.

## Start the built demo

Install the Python environment and frontend packages once using the README instructions. Then, from the repository root in PowerShell:

```powershell
.\scripts\start_demo.ps1
```

Open `http://127.0.0.1:8000`. The script builds the frontend and starts FastAPI, which serves the built application. Stop it with Ctrl+C. The app's session registry is in memory and clears on server restart.

The separate development workflow remains available: run `python -m uvicorn api.server:app --reload` from the root and `npm run dev` from `frontend/`.

## Recommended presentation sequence (about 3 minutes)

1. **Problem statement.** Start on the landing page: several industrial readings can move together, and the first suspicious signal is not necessarily the cause.
2. **Causal model.** Open **Overview & Data** and select a CSV presentation input. The selected filename and size appear, while the bundled local factory sample supplies the preview. Open **Investigation**. Its graph is a frontend proposed scenario model, not a graph discovered from the selected file. It distinguishes observed variables from latent Internal Stress.
3. **Correlation versus causation.** Explain the scenario's causal trap: Machine Load can raise both Temperature and the modeled failure pathways. Temperature and Failure may therefore move together even though this model does not include Temperature as a cause of Failure. Coolant can lower Temperature without changing the modeled failure risk.
4. **Intervention prediction.** In Investigation, adjust Machine Load and Coolant Setpoint. The page recalculates downstream Temperature, Vibration and a scenario failure-risk estimate from one transparent frontend model. These values are neither causal-engine output nor simulator measurements.
5. **Recommendation.** The scenario recommends reducing Machine Load from its baseline setting. It explains that load affects modeled vibration, latent Internal Stress and Pressure pathways; it does not recommend temperature reduction alone as the failure-risk intervention.
6. **Simulator measurement and verification.** Open **Test & verify**. Choose Coolant Setpoint at 40 and Machine Load at 0.25 from the recorded settings. The page places the frontend scenario estimate beside the existing paired synthetic simulator measurements. In the seed-42, 10,000-row evidence, coolant 40 lowers mean temperature from about 69.74 °C to 57.99 °C while measured failure rate remains 14.01%; load 0.25 changes measured failure rate from 14.01% to 0.07%. These are synthetic simulator measurements, not results from the selected CSV or real equipment.
7. **Technical evidence.** Use **Generic datasets** and **Saved investigations** for the separate API-backed discovery and persisted workflow. Show actual returned statuses, including abstentions and insufficient-data results. MCP tools are available through the local stdio server; they are not a browser page or hosted endpoint.

The recommendation is a scenario-model result, not an optimality claim or operational command. The simulator comparison is an explicit test and does not validate the frontend scenario model.

## Screenshots

The files in `demo_screenshots/` are archived captures from earlier interface versions. Use the running app for the presentation; do not treat those images as screenshots of the current Investigation or Test & verify pages.

## Likely judge questions

**Does the temperature association prove Temperature causes Failure?** No. Association alone does not establish causation. In the proposed frontend model, upstream Machine Load can affect both Temperature and failure pathways; Temperature itself does not point to Internal Stress or Failure.

**Why can coolant lower Temperature without reducing failure risk?** The proposed scenario model routes Coolant Setpoint through Coolant Flow to Temperature only. Its failure-risk calculation uses latent Internal Stress and Pressure, so a coolant-only change leaves that risk estimate unchanged.

**What does the recommendation mean?** It is the adjustment selected by the explicit frontend scenario rules. Reducing Machine Load changes the model's vibration, stress and pressure pathways. It is not a backend recommendation, a verified causal effect, or permission to change physical equipment.

**Are the Test & verify values from the uploaded dataset?** No. They are measured by executing interventions in the separate synthetic factory simulator with its registered seed and sample count. Uploaded observations cannot be replayed through that simulator.

**Does the Investigation graph show discovered edges?** No. It is a proposed scenario model. For dataset-based discovery, use Generic datasets and report the actual graph and status returned by the API. PAG uncertainty and abstentions must remain visible.

**What does a failed or abstained uploaded-data analysis mean?** It means the requested analysis did not return a supported result. It is not a zero effect, and it must not be described as a successful causal investigation.

## Limitations to state

- The built-in factory dataset and simulator outcomes are synthetic; real industrial performance has not been established.
- The Investigation scenario model is frontend-only, uncalibrated and not an output of causal discovery.
- Scenario failure-risk values are not statistical estimates and have no confidence interval or quantified uncertainty.
- Simulator measurements are separate from observational estimates and uploaded datasets.
- Causal discovery and effect estimation remain assumption- and data-dependent; unsupported and abstained results should be presented as such.
- The MCP server uses local stdio. It is not a hosted browser-facing MCP service.
- Dataset/session memory behavior and persistence depend on the configured backend deployment; do not promise that a local session survives restart.
