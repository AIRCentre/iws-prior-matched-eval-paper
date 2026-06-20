# Prior-aware retrain — experimental design (iws-1)

Iteration 1 of the prior-aware retrain. This is the design document for local
issue iws-1; the experimental-design issue closes on this doc plus the adversarial
critique at the end. Implementation is decomposed in `TRACKER.md`; results land as
artefacts in `results/` and are interpreted in `FINDINGS.md` (which points at the
artefacts and holds no numbers of its own).

Canonical for goals/status is the project's `GOALS.md` and `issues.yaml`; durable
rationale is in `decisions.md` (D01–D14). This doc states the design at the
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

The independent variable is the training-set composition. Iteration 1 runs a
**combined treatment** in which ratio and variety move together, against a
same-snapshot baseline, with attribution recovered through metrics rather than
through extra conditions (D03). The clean 2×2 factorial that would separate ratio
from variety by construction is held in reserve and spent only if the metric
attribution fails to give a clean steer (see Decision rule).

The 2×2 frame, for orientation:

| ratio \ variety | narrow (downsample to positive count) | wide (full verified-negative pool) |
|---|---|---|
| **1:1**  | **Arm A** — baseline (current recipe) | factorial cell (reserved) |
| **~1:19** | factorial cell (reserved)             | **Arm C** — combined treatment |

Iteration 1 runs the diagonal — Arm A and Arm C — plus a third arm that is not a
training condition at all:

- **Arm A — same-snapshot 1:1 baseline.** The current recipe, retrained on our own
  pinned snapshot (D04). Negatives downsampled to the positive count. This is the
  thing to beat. It is *not* the deployed June model: reusing the deployed model
  would confound method with data vintage, and the June training snapshot is
  unrecoverable from the database anyway (`training_runs` records outputs only). The
  June model is the natural-experiment reference (D12), not a controlled arm.
- **Arm C — combined treatment.** The full verified-negative pool against the
  positives, at a training ratio swept toward the operational ~1:19 end. Variety and
  ratio move together here by construction — which is exactly why a single run cannot
  separate H1 from H2 on its own, and why Arm B exists.
- **Arm B — calibrated baseline.** Arm A's *identical trained model* with post-hoc
  prior correction laid over its scores (Saerens-style prior adjustment toward the
  operational prior; saerens2002, heiser2021 = key 05). No retrain, no new negatives.
  It answers: what would simply fixing the prior mismatch on the old model have
  bought, without training on more data?

The training ratio is now reachable at the operational end because positive-rotation
augmentation is held **off** across all arms (see Controls) — with 4× augmentation
the negative pool caps the achievable ratio at roughly 1:5, well short of 1:19; with
augmentation off it reaches ~1:19.

## Controls

Held identical across Arm A and Arm C so the data composition is the only thing that
moves. The values are SAR_CNN v2's real recipe, confirmed against the GMD draft
(pinelo2026 = key 00), not assumed:

- **Preprocessing.** Greyscale → resize 256×256 → single-channel Float32 →
  z-score with μ = 0.380, σ = 0.156 (the statistics embedded in the checkpoint),
  reproducing the `Images` N0f8 → [0,1] → z-score chain exactly. Not plain [0,1]
  (D13).
- **Architecture.** SAR_CNN v2, the byte-identical Lux struct and forward pass
  shared with `ml_classifier`'s `model_defs.jl`; types must resolve as `Main.SAR_CNN`
  (the data contract, iws-6).
- **Optimiser and schedule.** AdamW, one-cycle 1e-4 → 5e-4, weight decay 0.01, 100
  epochs, batch 128 (micro-batch 64 with gradient accumulation), label smoothing
  α = 0.1, progressive spatial dropout, head dropout 0.40.
- **Augmentation — OFF across the iteration-1 arms.** A deliberate, documented
  deviation from the deployed recipe (D-augmentation decision, this session). The
  deployed recipe rotates positives 90°/180°/270° (4×). That quadruples the minority
  class and so pushes the training ratio away from the operational end — directly
  opposing H1 — and, given our negative pool, makes the operational ratio
  unreachable. The baseline's job is to isolate the data lever, not to replicate the
  deployed pipeline byte-for-byte; the deployed model is the natural-experiment
  reference, not the control. A faithful augmentation-on replication arm is available
  as a separate later question if we want to show augmentation is not where the win
  lives. Augmentation, if ever reintroduced, is train-partition only and never
  touches dev or lockbox.
- **Snapshot, split, and scoring.** The same pinned data snapshot (D09), the same
  leakage-safe split (below), and evaluation at the operational prior (D05) for both
  arms.

## Leakage-safe split

All splits are drawn from the **validated pool**: 6,735 unanimous positives (7
disputed, negligible) and ~125,580 verified negatives. Inconclusive and invalid
verdicts belong to neither class and are excluded (D10). The unvalidated archive has
no ground truth and is out of scope as labelled data.

Three-way split: **train / dev / lockbox**. Dev is evaluated against as often as
iteration needs; the lockbox is sealed and touched exactly once, for the headline
number. This three-way discipline replaces the project's earlier two-way habit
precisely because many iterations are planned — more experiments mean more pressure
on holdout integrity, not less (D06).

Two leakage vectors are controlled, both present in the published methodology we
deepen beneath (the GMD draft's test partition includes rotated copies and uses a
stratified, class-balanced split with no spatial or temporal grouping):

- **Rotation leakage.** A scene's rotated copies must never straddle the split.
  Moot in iteration 1 (augmentation is off) but stated so it binds whenever
  augmentation returns.
- **Spatial/temporal near-duplication.** ISW recur at fixed bathymetric hotspots, so
  scenes from one hotspot are visual near-twins in the pixels — same wavelength,
  curvature, crest count, background backscatter — regardless of the model never
  seeing coordinates. The coordinate is a *split-time key* drawn from `metadata`,
  used to detect likely near-twins, not a model input.

The holdout unit is therefore neither the scene (leaks) nor the whole hotspot
(measures extrapolation, see below) but the **near-twin cluster**: a hotspot within
a short time window — same pass / same day — across which the wave field and sea
state persist and the scenes are genuine near-duplicates. Whole clusters are held
out together. A prolific hotspot throws off many temporally separated clusters over
months, so it can legitimately appear in train *and* in dev/lockbox via different,
non-near-twin clusters. Isolated detections are clusters of size one, assigned
wholesale by the same rule.

**Interpolation is the default operational read.** Every hotspot is represented in
training (via its own clusters); evaluation clusters are known hotspots at new
acquisitions — which is the operational task, since the live system mostly re-sees
known hotspots at new times. An **extrapolation read** — some hotspots or a basin
held out of training entirely — is an optional, separately reported number that
serves as an early warning for performance as the stream pushes into never-trained
regions (the spatial counterpart to temporal archive drift).

Deferred to iws-3 (construction, not principle): the concrete time-window
definition, the region/cell scheme, the dev/lockbox sizing (size the positive
partition by the confidence interval needed on precision and recall, not a gut
number — positives are the binding constraint at 6,735), and the evaluation
weighting. On weighting there is a real choice the split must be built to support
both ways: an operationally-weighted aggregate (prolific hotspots dominate — the
true validator burden) and a per-region or macro view (even-handed across hotspots —
the weak-spot detector). Report both. The construction belongs to iws-3; the
discipline is fixed here.

## Instrumentation and attribution

Scored on the frozen test set at the operational prior. The headline metrics are
precision, recall, and F1 at recall ≥ 0.80; energy is tracked alongside (a GOALS
metric). Measurement is built into the scripts — timing, row counts, batch
throughput — never noted by hand (technical rule 7).

Attribution of the combined treatment to H1 versus H2 (the sharpening of D03):

- **ROC-AUC delta (Arm C vs Arm A)** fingerprints **H2**. AUC is prior-invariant by
  construction (built from within-class TPR and FPR), so an AUC lift is a genuine
  discrimination gain from negative variety, independent of any prior or threshold.
- **Arm B − Arm A** (precision at recall 0.80, operational prior) isolates **H1**:
  the share of the operating-point gain attributable purely to prior correction,
  achievable post-hoc with no retrain.
- **Arm C − Arm B** (same metric) is **H2's contribution at the operating point** —
  the residual the treatment buys over and above what calibration alone would have.

The AUC delta and the Arm C − Arm B residual are read together. If AUC barely moved,
the operating-point gain was mostly calibration even though we retrained; if AUC
rose, there is genuine new discrimination. precision@recall on its own does *not*
isolate H1 — it is confounded by H2's discrimination gain — which is the entire
reason Arm B is in the design. References for the imbalance/decoupling logic:
kang2020 (key 04, decoupling representation from classifier under long-tailed
priors); for evaluation under prior/covariate shift, dockes2021 (06) and heiser2021
(05).

## Decision rule

Pre-registered so the outcome is not argued after the fact. Measured on the **dev**
set, at the operational prior, at recall ≥ 0.80. The lockbox is not touched here.

Arm C must beat **both** Arm A (raw baseline) and Arm B (calibrated baseline) on
precision (hence F1), by a margin exceeding the dev-set confidence interval — a bare
"precision went up" does not qualify. Three branches:

1. **Beats both, with margin.** The retrain earned a real discrimination gain
   (corroborated by the AUC delta). Pin the model, take the single lockbox read,
   proceed to promotion consideration.
2. **Beats Arm A but not Arm B.** The win was prior correction — post-hoc
   calibration of the existing model reaches the same operating point with no
   retrain. A genuinely useful operational finding (cheap fix), but H2/variety added
   no discrimination, so do not promote a retrain on this basis. Revisit.
3. **Beats neither.** The combined-but-instrumented run failed to give a creditable
   steer. Spend the reserved 2×2 factorial to separate ratio from variety cleanly.

The margin-beyond-CI clause and the sealed lockbox are the guard against the
multiple-testing pressure that repeated dev looks across iterations introduce; the
dev-set CI is why sizing (iws-3) matters.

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
9. **"Label noise."** Positives are 6,735 unanimous of 6,742 (7 disputed); ground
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
