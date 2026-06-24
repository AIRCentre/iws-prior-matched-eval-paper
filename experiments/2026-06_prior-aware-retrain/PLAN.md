# Prior-aware retrain — experimental design (iws-1)

Iteration 1 of the prior-aware retrain. This is the design document for local
issue iws-1; the experimental-design issue closes on this doc plus the adversarial
critique at the end. Implementation is decomposed in `TRACKER.md`; results land as
artefacts in `results/` and are interpreted in `FINDINGS.md` (which points at the
artefacts and holds no numbers of its own).

Canonical for goals/status is the project's `GOALS.md` and `issues.yaml`; durable
rationale is in `decisions.md` (D01–D22). This doc states the design at the
big-picture level and names what it deliberately defers to iws-3 (the test-set
construction). It does not invent values that the data has not yet answered.

## Objective

Lift precision at a fixed recall floor on the operational stream by correcting the
training/deployment prior mismatch, measured at the operational (~5%) prior.
Precision-first: a false positive lands on a validator's desk, a stochastic miss is
recovered on the next reprocessing pass, so precision leads and recall is held at a
floor while it climbs. The recall floor is 0.80 (D08, settled at iws-2). The
project destination is F1 ≥ 0.95 at the operational prior on a frozen, leakage-free
test set, with operational F1 ≥ 0.90 the interim bar; this iteration is one step
toward it, not the whole distance.

The deployed June model (`20260602-01`) over-fires: operational precision 0.194 at
recall 0.962 on the confidently-adjudicated subset (optimistic versus the full
stream — the subset is what validators chose to review). The diagnosed cause is the
prior mismatch, not threshold placement: the model trains at 1:1 and deploys against
a ~5%-positive stream (D01). This iteration tests that diagnosis and tries to lift
the curve, not slide along it.

## Hypotheses

The data lever decomposes into two separable effects (D02):

- **H1 — class ratio.** The prior the model trains under. The current recipe trains
  at 1:1; deployment is ~5% positive. A balanced-prior model applied to a heavily
  negative stream systematically over-predicts the positive class. Correcting the
  training prior (or correcting it post-hoc) should shift the score distribution and
  recover precision at the operating point. H1 mostly *moves the operating point*; it
  need not improve discrimination.
- **H2 — negative variety.** The number of distinct verified negatives the model
  sees. The 1:1 recipe downsamples negatives to the positive count and discards the
  rest — roughly 95% of the verified-negative pool. Showing the model far more
  distinct negatives, especially the hard near-ISW patterns it currently never
  trains against, should improve discrimination — *lift the curve*, not merely move
  along it.

The two have different costs and different fixes, which is why the design credits
them apart rather than moving them together blindly.

## Independent variable and levels

The independent variable is the training-set composition, decomposed into two
orthogonal levers (D02, D26): **variety** — the number of distinct verified
negatives the model trains against — and **ratio** — the effective class prior the
loss optimises. Iteration 1 runs the **full 2x2 factorial** over these levers at
five seeds per cell (twenty runs), not the diagonal-plus-calibration of the first
draft. Compute is cheap and preparation is the binding cost, so the factorial is
built in by default rather than held in reserve: it separates ratio from variety by
construction instead of inferring the split through metrics.

The two levers are realised by *separate mechanisms* so they stay independent (D26).
Variety is set by the pool of distinct negatives drawn — narrow = a per-seed nested
subset sized to the train positives, wide = the full train-negative pool. Ratio is
set *only* by a class-weighted loss, never by the negative draw, on top of a minibatch
composition held fixed at 1:1 in every cell. Realising the prior by reweighting rather
than by resampling is what keeps it from collapsing back onto variety; fixing the batch
composition is what keeps BatchNorm comparable across cells (the architecture carries
BatchNorm in every block, D25).

| ratio (rows) / variety (cols) | narrow (subset = train-positive count) | wide (full negative pool) |
|---|---|---|
| **balanced (1:1)**      | **A** — deployed-recipe baseline | **D** — variety isolated   |
| **operational (~1:18)** | **E** — prior isolated           | **C** — combined treatment |

The four cells, each trained five times under distinct seeds:

- **A — deployed-recipe baseline.** Narrow, balanced: a same-snapshot retrain of the
  deployed recipe (D04, D25), negatives a positive-count subset, effective prior 1:1.
  The thing to beat. Not the deployed June model — reusing it would confound method
  with data vintage, and its training snapshot is unrecoverable from the database
  anyway. The June model is the natural-experiment reference (D12), not a controlled arm.
- **C — combined treatment.** Wide, operational: the full verified-negative pool,
  effective prior at the train split's natural operational end (~1:18). Both levers at
  their treatment setting.
- **D — variety isolated.** Wide, balanced: the full negative pool reweighted to a 1:1
  effective prior. **D - A** is the variety effect (H2) at a fixed prior — same prior,
  more distinct negatives.
- **E — prior isolated.** Narrow, operational: the positive-count negative subset
  reweighted to the operational prior. **E - A** is the prior effect (H1) at minimal
  variety — same negatives, different prior.

Each main effect is thus estimated twice (variety: D - A and C - E; ratio: E - A and
C - D), with the interaction available as A - D - E + C, and the five seeds give the
within-cell variance these contrasts are tested against.

A fifth condition, not a training run: **Arm B — calibrated baseline.** Arm A's trained
model with post-hoc prior correction over its scores (Saerens-style adjustment toward
the operational prior; saerens2002, heiser2021 = key 05). No retrain. In the first draft
Arm B was load-bearing for attribution; with the factorial it is demoted to a
**corroborating overlay** — it answers the cheap-fix question (what would calibrating the
old model alone have bought?) but attribution now rests on the factorial contrasts.

Augmentation is held **off** across all cells (D15; rationale corrected by D25 — the
deployed recipe augments both classes then balances, so it never moved the ratio, and
aug-off is justified by clean lever isolation, not by ratio reachability). The
operational ratio is reached by loss weighting, not by the achievable data proportion,
so the negative pool's natural ceiling does not constrain it.

## Controls

Held identical across all four cells so the data composition is the only thing that
moves. The values are the **deployed `ml_trainer` recipe** (D25), read from the code
that produced the operational model — not the GMD draft, which describes a different
network (iws-10):

- **Preprocessing.** Greyscale -> resize 256x256 -> single-channel Float32 in **[0,1]**
  (the `Images` N0f8 -> [0,1] chain), reproducing `ml_classifier` exactly. No z-score
  (D25 supersedes D13's z-score assumption).
- **Architecture.** SAR_CNN v2, the byte-identical Lux struct shared with
  `ml_classifier`'s `model_defs.jl`: three Conv->BatchNorm->ReLU(->MaxPool) blocks
  (channels 1->16->32->64), global-average aggregation, a 64->32->1 head with dropout
  0.3. Types resolve as `Main.SAR_CNN` (the data contract, iws-6). Held fixed as the
  substrate for the whole factorial (D25); a better architecture is a sequenced later
  intervention, not a change inside iteration 1.
- **Optimiser.** Plain Adam, no weight decay (deployed; not AdamW), peak learning rate
  4e-4 (the deployed value, anchored not re-tuned).
- **Schedule and length.** A single step-defined schedule applied identically to every
  run: cosine decay with a short linear warmup. Training length is one fixed step budget,
  equal across all twenty runs, set by a convergence probe (D26) — not carried over from
  the deployed "100 epochs, step-decay" recipe, which is defined in the epoch/1:1 regime
  the factorial leaves. Equalising on steps rather than epochs keeps the wide cells from
  receiving more gradient updates than the narrow ones.
- **Batch.** 128, minibatch composition fixed at 1:1 in every cell so BatchNorm sees the
  same per-batch class mix regardless of pool size (D26).
- **Loss.** Plain BCE (deployed; no label smoothing), with class weighting as the sole
  instrument that sets the effective prior per cell (D26).
- **Augmentation — OFF** across all cells (D15, rationale per D25).
- **Snapshot, split, and scoring.** The same pinned snapshot (D09), the same leakage-safe
  split (below), evaluation at the operational prior (D05) for every cell.

## Leakage-safe split

All splits are drawn from the **locked dataset** (D17): 6,868 positives and 126,742
negatives, admitted only on a unanimous committed human verdict — any
`inconclusive`/`invalid` touch or cross-class disagreement disqualifies, and ML never
bears on membership. Pinned at `2026-06-21T12:05:57Z`. The unvalidated archive has no
ground truth and is out of scope as labelled data.

Three-way split: **train / dev / lockbox**. Dev is evaluated against as often as
iteration needs; the lockbox is sealed and touched exactly once, for the headline
number. This three-way discipline replaces the project's earlier two-way habit
precisely because many iterations are planned — more experiments mean more pressure
on holdout integrity, not less (D06).

Two leakage vectors are controlled, both present in the published methodology we
deepen beneath (the GMD draft's test partition includes rotated copies and uses a
stratified, class-balanced split with no spatial or temporal grouping):

- **Rotation leakage.** A scene's rotated copies must never straddle the split. Moot
  in iteration 1 (augmentation is off) but stated so it binds whenever augmentation
  returns.
- **Spatial near-duplication.** ISW recur at fixed bathymetric hotspots, and scenes
  whose Sentinel-1 WV footprints overlap share most of their pixels. The spatial
  leakage unit is therefore the **footprint-overlap hotspot** — a connected component
  of true footprint interior overlap on the stored `metadata` polygons (PostGIS
  `ST_Intersects AND NOT ST_Touches`), 2,195 of them over the positives (D20). The
  footprint is a *split-time key* from `metadata` used to group likely near-duplicates,
  never a model input. This supersedes the earlier centroid-radius grouping (D19),
  which split scenes that share most of their pixels.

The holdout unit is **not** the whole hotspot (that measures extrapolation, below) and
**not** a within-hotspot temporal sub-cluster. The within-hotspot nearest-in-time
structure proved to be an orbit-repeat ladder, not duplication: a footprint re-imaged a
day or more later is a different sea state — an independent observation, with no
physical channel from the earlier pass to the later one — and genuine pixel
near-duplicates are confined to a sub-day, few-dozen-scene population (D21). There is
thus no clean temporal window to cut on, and the near-twin-cluster unit of the original
design is dissolved.

**Interpolation is the default operational read.** A multi-acquisition hotspot
contributes acquisitions to *both* train and test — which is exactly the operational
task, since the live system mostly re-sees known hotspots at new times. The only
leakage glue is that sub-day (≲ 1 day) footprint-overlapping pairs, the genuine pixel
near-duplicates, are kept wholly on one side of the split; everything coarser is
independent recurrence and may straddle. Negatives follow D22: co-located negatives
(footprint overlaps a positive hotspot) are unconstrained in this read, off-hotspot
negatives are an unattached pool allocated to hit the operational prior, and the same
sub-day glue applies. The within-hotspot recurrence structure — the orbit-repeat
ladder, the seasonal mode — is handed to site-productivity weighting, not used as a
partition instrument (D21).

An **extrapolation read** — whole footprint-overlap hotspots, or region cells, held out
of training entirely, with their co-located negatives travelling with them — is an
optional, separately reported number that serves as an early warning for performance as
the stream pushes into never-trained regions (the spatial counterpart to temporal
archive drift). Its region unit is an explicit cell scheme, not a link radius (D20, D22).

Settled in iws-3 since this design was first drafted: the spatial unit (footprint
overlap, D20), the no-temporal-sub-cut acquisition split with sub-day glue (D21),
negative attachment (D22), and the dev/lockbox sizing — the positive partitions are
sized by the recall confidence-interval half-width (h=0.02; the binding metric, since
precision's interval is carried by the abundant negatives at the fixed prior), the
lockbox at the 0.80 recall floor (1,537) and the dev at the expected 0.90 operating
recall (865) (D23),
with singletons admitted to test and tagged so the interpolation number is reportable
with and without them, drawn under a fixed recorded seed. Still open: the concrete
equal-area cell scheme for the extrapolation region key. On evaluation weighting there
remains a real choice the split is built to support both ways — an operationally-
weighted aggregate (prolific hotspots dominate, the true validator burden) and a
per-hotspot macro view (even-handed, the weak-spot detector). Report both.

## Instrumentation and attribution

Scored on the frozen test set at the operational prior. The headline metrics are
precision, recall, and F1 at recall >= 0.80. Energy is not an experiment metric — it is an operational
property of the deployed service, with no bearing on training or the factorial, and
is not measured here (D30). Measurement is built into the scripts — timing, row counts, batch throughput —
never noted by hand (technical rule 7).

With the full factorial (D26) the levers are separated by construction rather than
inferred, each main effect estimated twice with a within-cell variance from the five
seeds:

- **Variety (H2):** D - A and C - E (precision at recall 0.80, operational prior),
  corroborated by the **ROC-AUC delta**, which is prior-invariant and so reads genuine
  discrimination gain from negative variety independent of any prior or threshold.
- **Ratio (H1):** E - A and C - D, the operating-point shift attributable to the
  effective prior at fixed variety.
- **Interaction:** A - D - E + C — whether variety's benefit depends on the prior.

**Arm B** (post-hoc calibration of A) is retained as a corroborating overlay: it isolates
the cheap-fix prior correction achievable with no retrain, a cross-check on the H1
estimate, but is no longer the sole instrument for it. References for the
imbalance/decoupling logic: kang2020 (04); for evaluation under prior/covariate shift,
dockes2021 (06) and heiser2021 (05).

## Decision rule

Pre-registered so the outcome is not argued after the fact (D26). Measured on the **dev**
set, at the operational prior, at recall >= 0.80; the lockbox is not touched here.

Across the five seeds per cell, the winning cell is the one with the best mean dev
precision at recall >= 0.80. It is promoted only if it beats both **A** (raw baseline) and
**B** (calibrated baseline) by a margin exceeding the replication confidence interval — a
bare "precision went up" does not qualify, and the five-seed variance is what the margin is
measured against. The factorial contrasts then attribute the win:

1. **A treatment cell beats both, with margin, and the AUC delta corroborates variety.** A
   real discrimination gain. Pin the model, take the single lockbox read, proceed to
   promotion consideration.
2. **The gain is the prior only (E/C beat A but not B; AUC flat).** Post-hoc calibration of
   the existing model reaches the same operating point with no retrain — a useful
   operational finding, but variety added no discrimination, so do not promote a retrain on
   that basis.
3. **No cell beats the baselines with margin.** The levers did not earn a creditable gain at
   this snapshot; record the null result and revisit (architecture is the next lever,
   sequenced after, D25).

The margin-beyond-CI clause, the replication variance, and the single-touch lockbox together
guard against the multiple-testing pressure the four-cell grid and repeated dev looks
introduce.

## Reporting — the three-number axis

For both the existing and the new model, report precision/recall/F1 in each cell
(D07, GOALS Reporting). The contrast between the cells is the methodological
contribution:

1. **Balanced-test** — scored on a 1:1 set. The misleading number. For the June
   model this is the GMD draft's reported figure (~F1 0.95).
2. **Operational-prior test** — scored on our frozen test set at ~5%. The honest
   predictor. Computable for the June checkpoint by running it over our test set, and
   for the new model directly.
3. **Real operational** — from validator adjudication on the live stream. For the
   June model this is the 0.194 / 0.962 motivating observation (confidently-
   adjudicated subset, optimistic). For the new model it is a *post-deployment*
   measurement the test set cannot stand in for.

The existing-model story is that (1) diverges hard from (3) — the cautionary half.
The new-model claim is that (2) tracks (3) — the fix half. Framing (publication
angle): the contribution is not that balanced test sets are wrong in general, but
that naive balanced evaluation silently misrepresents operational behaviour for a
**newly operational classifier whose deployment prior is skewed and not yet
characterised** — the regime where 1:1 was a sound bootstrapping convention that
became a trap once the ~5% rate was known (D12). The work deepens beneath the GMD
paper, it does not attack it.

## References

By bibliography key (`reference/bibliography/`): 00 pinelo2026 (the SAR_CNN v2
recipe and the methodology deepened beneath); 03 kattenborn2022 (spatial
autocorrelation inflates CNN evaluation; near-duplication leakage); 04 kang2020
(decoupling representation and classifier under long-tailed class priors — the H1/H2
separation template); 05 heiser2021 and 06 dockes2021 (evaluation and calibration
under prior/covariate shift); 07 roberts2017 and valavi blockCV (spatial/temporal CV
blocking); saerens2002 (post-hoc prior adjustment — Arm B).

## Adversarial critique

What a hostile GMD reviewer attacks, and the design's answer:

1. **"The combined treatment confounds ratio and variety."** Correct that a single
   run cannot separate them by construction — which is why attribution runs through
   the AUC decomposition and the calibrated arm, and why the clean 2×2 factorial is
   pre-committed as the fallback (branch 3). The combined run buys a cheap steer; the
   factorial buys causal separation if the steer is unclear.
2. **"The precision@recall gain is calibration, not discrimination."** Exactly what
   Arm B tests. The gain is decomposed: Arm B − Arm A is calibration (H1), Arm C −
   Arm B is discrimination at the operating point (H2), and the prior-free AUC delta
   corroborates the latter.
3. **"The ~5% operational prior is an approximation, not a measured constant."**
   True. It has held at 4–5% over time and across the previous database; the test set
   need only be scored approximately there, and the design scores across a small
   range as a sensitivity check rather than asserting a point value. Training balance
   is a swept knob, not pinned to this number.
4. **"The test set is drawn from the verified pool, not the stream."** Acknowledged
   as a coverage limitation: verified negatives are the ones a human confirmed and may
   under-represent stream negative types, so the operational-prior test number can
   sit above the true operational number. This is precisely why number (3) is a
   post-deployment measurement and not stood in for by the test set.
5. **"Spatial leakage / the extrapolation-vs-interpolation choice rigs the
   headline."** The near-twin cluster holdout controls near-duplication without
   forcing extrapolation; the interpolation read is declared as the operational
   default and the extrapolation read is reported separately rather than blended in.
6. **"Dropping augmentation deviates from the deployed recipe."** Deliberate and
   documented: augmentation collides with the independent variable (it caps the
   reachable ratio short of operational). The baseline isolates the lever; a faithful
   augmentation-on arm is available separately.
7. **"The June model is not a controlled baseline."** It is not used as one — it is
   the natural-experiment reference (D12). The controlled 1:1 baseline is Arm A, a
   fresh same-snapshot retrain.
8. **"Many dev looks, one lockbox — multiple testing."** The decision rule is
   pre-registered, the lockbox is touched once, and the margin-beyond-CI clause
   blocks reading noise.
9. **"Label noise."** Positives are 6,868 admitted on the unanimous committed human verdict (abstentions and cross-class conflicts excluded, D17); ground
   truth comes from `verifications`, model-agnostic, so the `classifications`
   multi-model surfacing bug does not touch labels.
10. **"The no-preferred-orientation assumption."** Inherited from the GMD draft and
    physically argued (WV-mode ISW signatures have no preferred orientation relative
    to the look direction). It does not bear on the iteration-1 arms (augmentation
    off) but bears on any later augmentation-on arm.

## Definition of done

**Project DoD** (from GOALS, unchanged): the deployed model sustains F1 ≥ 0.95 on
the frozen, leakage-free lockbox scored at the operational prior, reached
precision-first with recall held at its 0.80 floor and the threshold and model
contributions credited separately; operational F1 ≥ 0.90 is the interim bar.

**Iteration-1 DoD:** Arms A, B, and C run on the pinned snapshot with identical
controls; AUC, precision@recall-0.80 at the operational prior, and the calibrated
arm computed and written as artefacts to `results/`; the H1/H2 attribution stated;
the decision rule resolved to one of its three branches; this critique addressed;
`FINDINGS.md` updated to point at the artefacts. The concrete split construction and
sizing are iws-3's done, not this iteration's.
