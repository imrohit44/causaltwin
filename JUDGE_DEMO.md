# Judge demo guide

CausalTwin is a local investigation prototype. The built-in factory telemetry and the sample upload file are synthetic; simulator measurements are not predictions for real equipment.

## Start the built demo

Install the Python environment and frontend packages once using the README instructions. Then, from the repository root in PowerShell:

```powershell
.\scripts\start_demo.ps1
```

Open `http://127.0.0.1:8000`. The script builds the frontend and starts FastAPI, which serves the built application. Stop it with Ctrl+C. The app's session registry is in memory and clears on server restart.

The separate development workflow remains available: run `python -m uvicorn api.server:app --reload` from the root and `npm run dev` from `frontend/`.

## Spoken demo (about 2–3 minutes)

1. **Load the demo.** Click **Load Factory Demo**. Point out the 10,000 rows, seed 42, synthetic source, and observable columns.
2. **Show monitoring.** Open **What the data shows**. The app reports the observed quality and operating-condition comparison. Row 5,000 is configured simulator metadata; a detected shift does not show that a causal mechanism changed.
3. **Separate association from cause.** Open **Investigation**. The precomputed evidence is explicitly labelled; its temperature/failure stages are observational diagnostics. Explain that the learned graph preserves unresolved circle endpoints and does not establish temperature as a direct cause.
4. **Show the estimate safeguards.** Leave the numeric target empty and the single-regime confirmation unchecked for the first run. Read the actual identification and estimation statuses separately. “Not run” is not a zero estimate. If entering a target, treat the confirmation as an assumption about the selected window, not proof that it is homogeneous.
5. **Compare simulator measurements.** Open **Test a change**. Run the coolant test at 35, then **Run other control** for machine load at 0.3. In the seed-42, 10,000-row run, coolant changed mean temperature from 69.74 °C to 61.17 °C while measured failure rate stayed at 14.01%; machine load changed measured failure rate from 14.01% to 0.15%. These are measurements from this synthetic simulator run, not observational estimates or real-world predictions.
6. **Show an external upload path.** Back in **Overview & Data**, upload [`demo_assets/upload_sample_synthetic.csv`](demo_assets/upload_sample_synthetic.csv), review the mapping, and confirm it. This 1,000-row sample has all eight required observable fields; it is synthetic simulator output sent through the CSV path, not a real factory dataset. Run an investigation and show the user-uploaded source label. Simulator comparison is correctly unavailable for uploaded data.

A live FCI/KCI investigation took about 13–21 seconds in the measured local runs below. Leave time for it to finish rather than narrating before the result appears.

## Backup screenshots

Captured from the running production build in headless Chrome at 1440 × 1000. The screens show real API responses and contain no fabricated investigation fixtures.

- `demo_screenshots/01-overview-demo.png`
- `demo_screenshots/02-monitoring.png`
- `demo_screenshots/03-investigation-controls.png`
- `demo_screenshots/04-investigation-result.png`
- `demo_screenshots/05-simulator-result.png`
- `demo_screenshots/05b-simulator-both-controls.png`
- `demo_screenshots/06-upload-active.png`
- `demo_screenshots/07-upload-simulator-unavailable.png`
- `demo_screenshots/08-upload-investigation.png`
- `demo_screenshots/09-precomputed-evidence.png`
- `demo_screenshots/10-upload-validation-error.png`

## Likely judge questions

**Does the temperature association prove temperature causes failure?** No. It is an observational pattern. The graph and identification stages preserve their own uncertainty; a skipped or abstained estimate does not prove a zero effect.

**Why can the app decline to estimate?** The existing estimator requires formal identification, a target value, explicit single-regime confirmation, and its support and stationarity checks. A failed prerequisite leads to a skip or abstention rather than a manufactured number. Confirmation records the user's assumption; it does not verify it.

**Does the row-5,000 shift prove a mechanism changed?** No. It is configured simulator metadata, alongside observed monitoring evidence. Neither alone establishes a causal mechanism change.

**Are the intervention results causal predictions?** They are outcomes measured by running controlled settings through the synthetic simulator with its recorded seed and observation count. They are not real-world predictions, equipment commands, or estimates from observational data.

**Which edges came from known rules?** The constrained experiment labels its two constrained orientations as background-knowledge-oriented. They are system-rule inputs, not directions learned from observations. The live investigation graph uses the actual discovery response and preserves unresolved endpoints.

**What CSVs are supported?** Headers are mapped to the eight canonical telemetry variables: machine-load setpoint, machine load, coolant setpoint, coolant flow, temperature, vibration, pressure, and binary failure. All eight are required. Values must be finite numeric data (failure must be 0/1), with 30–100,000 usable rows and a 10 MiB file limit. Missing values are rejected rather than filled. Passing validation is not a guarantee of causal sufficiency or estimate support.

## Limitations to state

- The built-in dataset and included upload sample are synthetic; real industrial accuracy has not been established.
- Causal discovery is assumption- and sample-dependent. PAG uncertainty is retained; the graph is not a verified physical mechanism.
- Regime comparison and a known boundary do not prove mechanism stability or change.
- Uploads require the fixed eight-variable schema and cannot run simulator comparisons.
- The registry is in memory and clears on backend restart.
- Runtime verification was performed on Python 3.13.2; Python 3.11 was unavailable on this machine.
- The frontend build retains Vite's large-chunk advisory (594.57 kB minified JavaScript, 170.35 kB gzip). No dependency upgrade or chunking redesign was made.
