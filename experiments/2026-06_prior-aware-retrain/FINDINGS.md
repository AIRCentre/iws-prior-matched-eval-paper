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

## Iteration-1 factorial (S7) and attribution (S9)
Artefacts: `results/factorial_summary.md`, `factorial_cellmeans.csv`,
`factorial_contrasts.csv`, `factorial_d07.csv`, `figures/factorial_interaction.*`.
Decision trail: D25, D26, D31.

The twenty-run 2×2 (variety {narrow, wide} × ratio {balanced, operational}, five seeds)
separates the two data levers cleanly, read by the seed-paired contrasts on dev at the
operational prior. Negative variety is the precision lever: widening the negative pool from
the 1:1 recipe's downsample to the full pool lifts prior-matched precision at recall 0.80
over the same-snapshot baseline, the gain clear of the five-seed CI and corroborated by a
matching lift in ROC-AUC — the prior-free ranking metric, the H2 fingerprint. Training at
the operational class ratio is not: it yields no operating-point precision gain and
slightly lowers AUC, so H1 — the leading diagnosis, that the over-firing was a
training-prior mismatch — is refuted at the recall-pinned operating point. The over-firing
is a calibration/score-shift effect, not a curve property: the operational-ratio cells
reach the recall floor only at a much lower threshold, the signature of scores shifted by
the loss weighting rather than of a better-separated curve. The combined cell sits within
the seed scatter, variety's gain partly cancelled by the prior's drag; the interaction is
null. Best cell is D (wide, balanced).

The D07 axis (partial) makes the headline gap concrete: per cell, the balanced-test
precision far overstates the operational-prior precision — the cautionary half of the
contribution. Its real-operational column and the old-model row await deployment and
iws-10 respectively. The data levers alone do not reach the 0.90 interim operational bar —
established here, not assumed — so the network architecture is the confirmed next lever
(D32); iteration-1 is reported dev-only, with the single lockbox read reserved for the
strongest post-architecture model.

## Calibration cross-check (S8) — Arm B
_Pending._ Artefact: `results/…`. Saerens prior-correction over Arm A's scores, no retrain.
Reframed (D31) from a precision contender — calibration is monotone, so it cannot move
precision at a recall-pinned operating point — to corroboration of the H1 refutation
(honest probabilities, operating-point precision unchanged) plus the calibrated leg of the
D07 axis.

## Headline lockbox read or null (S10)
_Pending._ Artefacts: the S7–S9 results and the post-architecture model. Reserved for the
strongest model after the architecture iteration (D32); the new model's three-number row
follows its deployment. Touched once.
