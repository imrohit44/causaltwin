# Fixed-dataset FCI/KCI resampling stability

Dataset seed 42, 10000 rows; 5 uniform subsamples per regime, cap 400; seeds 100, 101, 102, 103, 104.
Mean skeleton Jaccard, post-shift minus pre-shift: +0.025.

## Pre Shift
Window rows 0-5000 (n=5000); mean pairwise skeleton Jaccard 0.730.
Adjacencies present in every repetition: machine_load -- vibration, machine_load -- pressure, coolant_setpoint -- coolant_flow
Adjacencies present in some but not all repetitions: machine_load_setpoint -- machine_load, coolant_flow -- temperature, vibration -- pressure
Observed states containing circle endpoints: machine_load_setpoint -- machine_load: CIRCLE-CIRCLE 1/5; machine_load -- vibration: CIRCLE-CIRCLE 5/5; machine_load -- pressure: CIRCLE-CIRCLE 5/5; coolant_setpoint -- coolant_flow: CIRCLE-CIRCLE 5/5; coolant_flow -- temperature: CIRCLE-CIRCLE 1/5; vibration -- pressure: CIRCLE-CIRCLE 1/5
Pairs with varying edge states: none
Runtime per run: median 14.98s (min 12.94s, max 16.08s).

## Post Shift
Window rows 5000-10000 (n=5000); mean pairwise skeleton Jaccard 0.755.
Adjacencies present in every repetition: machine_load -- vibration, machine_load -- pressure, coolant_setpoint -- coolant_flow
Adjacencies present in some but not all repetitions: machine_load_setpoint -- vibration, coolant_setpoint -- temperature, coolant_flow -- temperature
Observed states containing circle endpoints: machine_load_setpoint -- vibration: CIRCLE-ARROW 1/5; machine_load -- vibration: CIRCLE-ARROW 1/5, CIRCLE-CIRCLE 4/5; machine_load -- pressure: CIRCLE-CIRCLE 5/5; coolant_setpoint -- coolant_flow: CIRCLE-CIRCLE 5/5; coolant_setpoint -- temperature: CIRCLE-CIRCLE 1/5; coolant_flow -- temperature: CIRCLE-CIRCLE 1/5
Pairs with varying edge states: machine_load -- vibration: CIRCLE-ARROW 1/5, CIRCLE-CIRCLE 4/5
Runtime per run: median 15.73s (min 10.53s, max 18.96s).

## Interpretation limits
Endpoint and adjacency frequencies are empirical recurrence counts under uniform row subsampling, not causal probabilities. Uniform sampling does not account for temporal dependence. The windows are descriptive and recurrence does not establish that an edge is correct, causal, or invariant in real equipment.
