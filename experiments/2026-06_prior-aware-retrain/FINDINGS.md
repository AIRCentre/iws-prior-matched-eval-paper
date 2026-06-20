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
_Pending._ Artefact: `results/…`. Conclusion: what the hotspot distribution implies
for the near-twin cluster definition and the dev/lockbox sizing.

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
