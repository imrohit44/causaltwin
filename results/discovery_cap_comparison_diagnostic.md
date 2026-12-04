# Matched nested FCI/KCI sample-cap comparison

Fixed dataset seed 42, 10000 rows; caps 200, 400; resampling seeds 100, 101, 102, 103, 104.
Samples are nested prefixes of one per-window, per-seed ordering. The 400-row set matches the existing stability sampler's selected membership; no setpoint background constraints are applied.

## Post Shift window [5000, 10000]
Cap 200: mean skeleton Jaccard 0.840; mean edges 3.40; mean unresolved edges 3.40; runtime median 1.86s (min 1.82s, max 2.56s).
Cap 400: mean skeleton Jaccard 0.755; mean edges 3.60; mean unresolved edges 3.60; runtime median 16.26s (min 11.32s, max 18.93s).
Cap 800: NOT_COMPLETED (An 800-row FCI/KCI run was interrupted after prolonged CPU-bound execution. The interrupted run did not persist its regime window or seed; no 800-row graph result is claimed.).
Cap 200 -> 400: Jaccard change -0.085; unresolved-edge change +0.20; mean runtime ratio 7.48x; pairs with changed adjacency/edge-state recurrence 2.

## Pre Shift window [0, 5000]
Cap 200: mean skeleton Jaccard 0.900; mean edges 3.20; mean unresolved edges 3.20; runtime median 2.27s (min 2.21s, max 2.46s).
Cap 400: mean skeleton Jaccard 0.730; mean edges 3.60; mean unresolved edges 3.60; runtime median 14.97s (min 14.49s, max 16.80s).
Cap 800: NOT_COMPLETED (An 800-row FCI/KCI run was interrupted after prolonged CPU-bound execution. The interrupted run did not persist its regime window or seed; no 800-row graph result is claimed.).
Cap 200 -> 400: Jaccard change -0.170; unresolved-edge change +0.40; mean runtime ratio 6.68x; pairs with changed adjacency/edge-state recurrence 2.

## Interpretation limits
A larger cap is not automatically better; changes may affect adjacency and endpoint marks differently. PAG circles and partial arrows are preserved and are not converted to directed edges. Frequencies are recurrence under this resampling design, not causal probabilities. Uniform row sampling does not account for temporal dependence. Peak memory was not measured reliably.
The experiment alone does not justify changing the production 400-row default; retain it pending broader accuracy/runtime assessment.
