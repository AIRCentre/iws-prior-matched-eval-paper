# Findings — prior-aware retrain (iws-1)

Backward-looking record of what each run taught us. This file holds **reasoning and
conclusions only**; every number lives in a `results/` artefact and is referenced,
never transcribed here. If a figure appears in prose below, it is a mistake — replace
it with a pointer to the artefact that holds it. The design these findings test is in
`PLAN.md`; the implementation status is in `TRACKER.md`.

Each entry: what was run, which artefact holds the numbers, what it means for H1/H2
and the decision rule, and what it changes downstream.

---

## Spatial structure (S3)
Artefacts: `results/positives_nn_*`, `_cluster_sweep`, `_footprint_*`, `_region_sweep`,
`_blobs_*`, `_hotspot_*`. Decision trail: D19 → D20.
The leakage unit took one reversal. The first cut grouped positives by a centroid link
radius (D19); but the WV footprint is far larger than that radius, so scenes sharing
most of their pixels were split into different hotspots — near-twins that could
straddle the train/test boundary and be scored by recognition rather than
generalisation. Re-grouping on true footprint interior overlap fixes that. Extending
the components sweep from footprint scale out to basin scale then showed the structure
is scale-continuous — no plateau — so no single radius both isolates near-twins and
counts regions: single-linkage chains the dense coastal smears while leaving diffuse
basins fragmented. Hence the two-instrument resolution (D20): the leakage/interpolation
unit is true footprint overlap (the per-positive `hotspot_id`), and the
extrapolation/region read is an explicit cell or basin scheme decided separately in S4
— not a radius. This grouping feeds both S4's near-twin clusters (× the 2b time window)
and the dev/lockbox sizing; the drop in independent units versus the radius grouping is
the deliberate, leakage-safe direction, and the positive budget — not the unit count —
remains the binding constraint on lockbox CIs.

## Arm A — same-snapshot 1:1 baseline (S7)
_Pending._ Artefact: `results/…`. The number to beat, at the operational prior.

## Arm B — calibrated baseline (S9)
_Pending._ Artefact: `results/…`. What post-hoc prior correction alone recovers
(the H1 share).

## Arm C — combined treatment (S8)
_Pending._ Artefact: `results/…`. Variety + operational ratio together.

## Attribution and decision (S10)
_Pending._ Artefacts: the S7–S9 results. The AUC delta (H2), Arm B − Arm A (H1),
Arm C − Arm B (H2 at the operating point), read together; which decision-rule branch
the iteration resolved to, and why.

## Headline / next move (S11)
_Pending._ Either the single lockbox read (artefact + the new model's three-number
row) or the calibration-only finding or the factorial trigger.
