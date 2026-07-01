# Iteration-3 — the aggregation-head lever

Lift precision at the pinned recall floor past the 0.90 interim bar by changing the
one part of the network the capacity ladder left untouched: how the spatial feature
map is collapsed before the classifier. Iteration-2's width ladder peaked at
p@recall-0.80 ≈ 0.868 (m=2, the promoted `width` net) and then plateaued — m=3 (at
the GMD draft net's parameter scale) and m=4 both tied it, AUC flat across the chain
(D42, A5b). Capacity is now *shown* not to close the gap. Per PLAN critique #4 a
plateau below the bar is the signal for a different *mechanism*, not more of the same
lever.

*Amendment 2026-06-29 (D44): "the 0.90 interim bar" in this plan's framing — both here and
the "0.868 → 0.90" climb under Power and the decision rule — is GOALS' F1 0.90, a distinct
metric from the precision@recall-0.80 ranking target the climb actually moves; F1 0.90 is
unreachable at the recall-0.80 floor and is assessed only at a promotion-time operating
point (D35). The pre-registered protocol below is unchanged.*

This iteration inherits iteration-1/-2's frozen split, prior-matched evaluation and
harness wholesale, and changes one thing: the aggregation op. Provenance and rationale
live in `decisions.md` (D42 governs and pre-registers this iteration); this file is the
design, the sibling `TRACKER.md` the stage status, `FINDINGS.md` the results as they
land.

## The principle that governs everything here

Precision at a pinned recall is a rank-order property (D31): it moves only if the model
separates true internal-solitary waves from the high-scoring confident-negative
look-alikes more cleanly. Iteration-1 found the variety lever and ruled the prior and
calibration out on exactly this ground (both monotone transforms of the score). Iteration-2
found the capacity lever (the width of the pooled representation) and then exhausted it.

The aggregation op is the indicated next mechanism because it is *where the discrimination
is thrown away*. The deployed `AggBlock` is a global average: it sums the whole spatial map
and divides by its area, so a diffuse banded confuser (the A4 target, D37) contributes to
the pooled vector on equal terms with a localised ISW signature. More channels could not
help because they were still averaged flat — which is exactly what A5b observed. A head that
weights *where* it looks attacks that failure mode directly. So the lever is the pooling
mechanism, and the rungs change only it.

## Inherited, not re-decided

- The frozen interpolation split, manifest pin `20260621T120557Z` (D24). No new dataset,
  no new manifest.
- Data composition pinned at **cell D** (wide negative pool, balanced effective prior
  realised by the class-weighted loss on fixed 1:1 batches, D26).
- The promoted **width net (m=2, 131,329 params)** is the baseline/anchor (D39). Its five
  per-seed dev score files are reused for the seed-pairing — no re-run, as iteration-2
  reused iteration-1's cell-D anchor.
- Operational-prior scoring, precision@recall-0.80 as the headline metric with the
  {0.70, 0.75, 0.80, 0.85} recall-floor band reported alongside (D35), five StableRNG
  seeds, dev-only until the single lockbox read (D32).
- The `src/` harness (sampler, weighted-BCE objective, schedule, eval) and its
  `train_cell(...; model_fn = …)` injection point (A3). No harness change is needed —
  the rungs are model constructors.

## No separate Phase-0 gate

Iteration-2 opened with a Phase-0 re-derivation because it had to test whether a new
network was warranted at all. Here the A5b capacity plateau *is* that gate, already paid:
capacity stopped moving the metric at m=2, and the residual cross-seed FP core is a
feature-extractor limit on unanimous expert negatives (D17, A2), not label noise. The
mechanism is named by the failure mode (global-average pooling discards the banded
spatial structure), not searched for. So this iteration goes straight to the pre-registered
head ladder.

## The head ladder

Architecture is the sole independent variable: the three conv blocks and the
`ClassifierBlock(128)` of the width net are held byte-identical; only `AggBlock` is
replaced. Constructors live in `models/candidates.jl`; the contract test
`scripts/test_models.jl` builds each, checks the 256×256×1 → (1, N) ∈ [0, 1] forward
contract, asserts near-capacity-neutrality against the 131,329-param backbone, and
round-trips each new head type through JLD2.

- **Anchor** — the promoted width net (m=2), the global-average `AggBlock`. The fixed
  comparison point; not re-run.
- **GeM** (`gem_net`) — generalised-mean pooling, one learnable exponent p (init 3.0,
  clamp to ε before the power). p = 1 recovers average pooling, p → ∞ approaches max
  pooling, so the head learns where on that continuum the separation is best. One
  parameter — the cheapest possible test that *any* non-uniform pooling helps.
- **Attention pooling** (`attn_net`) — a 1×1 conv scores each spatial location, softmax
  over the H·W map, weighted spatial sum. ~129 params. Lets the head down-weight the
  diffuse band and concentrate on packet-like structure.
- **2-layer spatial attention** (`attn2_net`) — 1×1 conv → ReLU → 1×1 conv (hidden 32)
  before the softmax; a more expressive score map. The within-ladder marginal (attn2 vs
  attn) reads whether the extra layer pays beyond single-layer attention.

All three are near-capacity-neutral against the 131k backbone (the heaviest, attn2, the
heaviest ~3% of params). Because A5b showed +160k params over the backbone bought nothing,
a lift from a head that adds ≲3% is attributable to the *mechanism*, not capacity — and at
the cheap end (GeM's single parameter, attn's 129) the point is airtight.

## Power and the decision rule

The comparison runs on the frozen dev split, seed-paired against width, so the limiting
noise is training stochasticity, not the finite-dev draw — the iteration-2 power result
(empirical paired SE ≈ 0.0076, resolvable gap ≈ 0.02; `results/power_check.md` in the
sibling iteration) transfers unchanged, same split, same pairing. The gap a head must
clear to the bar is ≈ 3.2 precision points (0.868 → 0.90), within reach if the mechanism
bites.

**Decision rule (pre-registered).** A head is promoted only if it beats the width baseline
by more than the dev seed-paired 95% CI, ≈ **0.02**, across five seeds. Heads within ~2
points of each other and of width are ties: escalate the shortlist to nine seeds, or
declare equivalence and pick on a secondary axis (parameters, latency, simplicity). The
0.80 floor is the fixed *ranking* bar; the band {0.70, 0.75, 0.80, 0.85} is reported as
a sensitivity axis (D35). This is the A5 rule, not a capacity stopping rule — there is no
"one rung past the knee" here; the three heads are a fixed set.

## Confuser-negative secondary read

The mechanism's whole reason to exist is the banded look-alike, so iteration-3 reports
whether a promoted head suppresses scores on the documented A4 confuser-negatives — the
banded look-alikes at footprints 152.84°E and 153.07°E, 152.84°E the headline with the
≥0.999 expert-negative fires (D37, `confuser_sites.md`). This is a secondary /
consolidation read, **not** the promotion gate (promotion is the aggregate seed-paired
precision@recall vs width). Prerequisite, to be verified or defined when the read is
built and **not assumed ready now**: a pinned set of confuser-negative dev `serial_id`s
derived from the confuser footprint geometry — objective, frozen before the read, not
cherry-picked from a gallery.

## Promotion and reporting

The single lockbox read (D32) lands on the strongest model. **It is never touched without
Jay's express consent** (recorded 2026-06-26); it is held for iteration-3's strongest model
— if the three heads all tie width, width is the strongest by default and the read lands on
it then, still only on consent. Reporting is the three-number axis (D07) on the promoted
model, gated on iws-10 for the cell-(1) correction. The operational operating point —
distinct from the ranking bar — is chosen at promotion from the recall-floor band and the
then-current cross-architecture FN core (D35). Promotion into the platform is a real
integration job (the verbatim `ml_trainer`/`ml_classifier` definitions and the contract
smoke test change), not a clean drop-in.

*Amendment 2026-06-30 (D48, iws-13 step 4): the cross-model FN core named here and at D35 is
built now, ahead of the operating-point choice (step 6), by `scripts/fn_core.jl`. The
systematic-miss estimate is read on three nested axes — cross-seed (gem's five seeds),
cross-architecture (gem, width, attn, attn2 on the cell-D recipe) and cross-recipe (the
iteration-1 factorial cells A/C/D/E on the deployed 34k architecture) — the headline core being
the intersection: positives missed persistently across every seed, architecture and recipe, the
FN mirror of the FP 40-core (D37). For the deploy model (gem, the `deploy_pin.json` seed and the
five-seed mean) the read reports, across the {0.70, 0.75, 0.80, 0.85} band, the forgone-positive
set split into systematic (core) and stochastic (recoverable) as set counts, not a transferred
percentage (D45 §4) — the step-6 input. The FN direction of the verified-pool caveat is
load-bearing and runs opposite to the FP ceiling: the dev positives are the verified-unanimous
pool, so the core under-states the operational systematic-miss rate, and the deployed model's
~4% sub-0.5 floor (baseline handover §6) stays a corroborating prior, not the number. Full
pre-registration and the adversarial critique are in the `fn_core.jl` header. The head-ladder
protocol above is unchanged.*

*Amendment 2026-06-30 (iws-13 step 5 — the lockbox read). Registers the single, consent-gated
lockbox read of the banked gem head before any number is seen (D32/D45; the unbiased read named
in critique #1). The read is ONE testmode forward pass of the normalized deploy bytes
(`gem_seed23`, `results/deploy/model.jld2`, sha pinned in `deploy_freeze.json`, the bytes that
deploy — D46) over the `:lockbox` split, scored at the operational ~5% prior the split is built
at (D05/D22). The raw per-scene scores are frozen to `results/lockbox/scores_lockbox.csv` BEFORE
any metric is computed; every reported figure — AUC, AP, the lockbox-internal p@recall-0.80 (the
`dev >= lockbox` ranking check, against gem's dev 0.9227), the {0.70, 0.75, 0.80, 0.85} band, and
the operational/balanced figures at the dev-FIXED threshold (`deploy_pin.json` `confidence_min`,
seed 23, handed in and never re-chosen on the lockbox per the eval.jl discipline) — derives off
that one frozen vector, so the model never sees the lockbox twice and the step-6 operating point
projects onto the same frozen scores afterward. Read-once is enforced in code: the generator
refuses without `--i-have-consent`, refuses on a deploy-bytes sha mismatch, and refuses if
`scores_lockbox.csv` already exists; CPU only, no CUDA. `--dry-run` exercises the whole apparatus
(sha gate, manifest/store asserts, a forward on a DEV tile) and stops before the lockbox is
scored. Report-regardless once taken (the lockbox is the central pre-deploy estimate of
operational precision; train >= dev >= lockbox >= prod, the gap expected small and downward —
D07/D45). Generator and synthetic-fixture test (`scripts/read_lockbox.jl`,
`scripts/test_read_lockbox.jl`) are committed at this pre-registration; the read runs at a later
commit, the same two-commit discipline as the FN core (D48). Reporting (the three-number axis) is
iws-14; this amendment registers method only.*

*Amendment 2026-06-30 (iws-13 step 6 — the operational operating point). Records the choice of
gem's operational operating point (D35/D45 §4/D50), the deployment dial distinct from the
recall-0.80 ranking pin. The point is chosen on DEV from the recall-floor band
{0.70, 0.75, 0.80, 0.85} against the cross-model FN core (`fn_core.json`, step 4) so the forgone
recall above the floor is dominantly stochastic (recoverable), and the dev-fixed threshold
(`deploy_pin.json` `confidence_min`, seed 23, cross-checked against the committed dev band) is
PROJECTED onto the frozen `scores_lockbox.csv` (the single read, D49) — no second read, no model,
no consent. The lockbox never selects its own operating point (the `eval.jl` discipline; the
generator only ever calls `confusion()` at a handed-in threshold, never `precision_at_recall` on
the lockbox). Decision (D50, confirmed): ship at the recall-0.80 dev-fixed threshold — the band
below 0.80 is a GOALS/D45 floor revision, not a step-6 call (D45 rejected lowering the floor to
flatter precision); 0.85 trades precision down for recall the floor does not require; 0.80 is the
recall-maximal point consistent with the floor guard, and the FP relief is already a per-session
`confidence_min` lever (iws-2/D45 §2), needing no default cut. This produces cell (2) of the
three-number axis (D07) at the chosen point. Generator and synthetic-fixture test
(`scripts/operating_point.jl`, `scripts/test_operating_point.jl`); the numbers live in
`results/operating_point.{md,json}`, this amendment registers method and the decision. Reporting
(the three-number axis) is iws-14.*

## Adversarial critique (the close gate)

Iteration-3's design is not final until these are answered (rule 3, the way iterations 1-2
were built).

1. **Selection on dev.** Choosing the head happens on dev; try enough and the best dev
   number is optimistically biased. Mitigation: a fixed, pre-registered three-head ladder
   (no open-ended search) and the seed-CI margin. The lockbox is the unbiased read; dev
   selection is bounded and declared.
2. **Power at the comparison stage.** Inherited from iteration-2 (~2-3 points resolvable),
   adequate for the ~3.2-point climb to the bar, with the ties-escalation remedy named.
   But the head-vs-width gap may be smaller than the variety effect that calibrated the SE;
   if the heads cluster inside the dev CI the honest output is "aggregation does not move
   the metric", escalate or declare equivalence — not a forced winner.
3. **Capacity-neutrality is the load-bearing claim.** If a head wins, is it the mechanism
   or the few extra params? A5b is the control: +160k (≈122%) over the backbone bought
   nothing, so ≲3% buying a real lift cannot plausibly be capacity. GeM (1 param) and attn
   (129) make it airtight at the cheap end; attn2's ~3% is read against the A5b null.
4. **Recipe interaction / convergence.** The apparatus is held fixed (architecture the sole
   IV) — total_steps 30000, batch 32, cosine schedule, class-weighted loss all inherited.
   Attention heads can need longer to settle, so convergence is checked from each rung's
   train_log when the run lands (not assumed); a visibly under-converged head at 30k is a
   reported finding, not silently ranked.
5. **No BatchNorm-composition confound.** Unlike iteration-1's ratio/BN care, the three
   conv blocks (hence all BatchNorm) are byte-identical to width(m=2); only the pooling op
   differs. So the cross-rung comparison carries no BN-composition artefact — stated here to
   pre-empt the reviewer who recalls the iteration-1 BN argument.
6. **The ceiling.** If all three heads tie width, the aggregation mechanism is not the
   missing ingredient and width (0.868) may sit near the data/architecture ceiling below
   0.90 — an honest finding that reopens the next-lever question (depth/residuals or a
   single-channel pretrained backbone, the deprecated last resorts; EVA02 a stated
   non-goal). Named so a null is a result, not a dead end.
7. **The confuser read's circularity.** The confuser-negative set is derived from the same
   dev data the heads are scored on, so it is a consolidation / interpretability read, not
   the promotion gate. Derived from footprint geometry and pinned before the read; not
   cherry-picked.
8. **iws-10 gate.** Reporting (the three-number axis, cell (1)) is gated on iws-10; the
   ladder and promotion are not. The lockbox read is held and consent-gated independent of
   iws-10.
9. **Inherited caveat (iteration-1 #4).** Dev negatives are the verified pool, not a stream
   sample — the false-positive set is the validator-burden population, not the live-stream
   error profile; the confuser read inherits this and is read with it in mind.

## Refs

decisions.md D07, D17, D24, D25, D26, D31, D32, D34, D35, D37, D39, D40, D41, **D42**;
GOALS.md (objective hierarchy, levers/route, definition of done); issues.yaml iws-10,
iws-11; iteration-2 `PLAN.md`, `FINDINGS.md` (A5, A5b), `results/`.

## Ladder — pre-registered candidates (2026-06-26)

Architecture is the sole independent variable: data pinned at cell D, the iteration-1/-2
apparatus otherwise unchanged (operational-prior scoring, precision@recall-0.80 with the
{0.70, 0.75, 0.80, 0.85} band per D35, five StableRNG seeds, dev-only until the lockbox).
Every rung is measured against the fixed width(m=2) baseline; the three conv blocks and
`ClassifierBlock(128)` are held identical, only `AggBlock` is replaced. Constructors in
`models/candidates.jl`; counts are the test's measured output, frozen into
`scripts/test_models.jl` (placeholders below until measured at AH1).

- **Anchor** — width net (m=2), `AggBlock` (global average), 131,329 params. Not re-run;
  scores reused.
- **gem_net** — GeM, learnable scalar exponent p (init 3.0, ε-clamp). One added parameter.
- **attn_net** — attention pooling: 1×1 conv 128→1, softmax over H·W, weighted sum. ~129
  added.
- **attn2_net** — 2-layer spatial attention: 1×1 conv 128→32, ReLU, 1×1 conv 32→1, softmax,
  weighted sum. ~4k added (heaviest, ~3% of the backbone).

Promotion only on beating width by more than ≈0.02 across five seeds; ties escalate to nine
seeds or decide on a secondary axis. The single lockbox read (D32) lands on the strongest
model, consent-gated; three-number reporting (D07) on the promoted one, under iws-10.

---

## PLAN amendment — fresh-holdout read (out-of-time cell 2), pre-registered 2026-07-01

**What.** An out-of-time cell-(2) read of the banked gem head: the normalized deploy bytes
(`results/deploy/model.jld2`, the same bytes and the same dev-fixed threshold as the lockbox read,
D46/D49) scored over a *fresh* held-out set — verified images whose latest verdict post-dates the
split-lock pin `20260621T120557Z` and which are not in the frozen split. Such data did not exist
when the split was frozen, so it cannot have leaked. It is a temporal-robustness check, **not**
cell (3): the population is still the verified/review-selected pool. True cell (3) is the
post-deployment validator-adjudicated number and is left to the ops window (iws-13 step 7).

**Why pre-registered.** The read is falsifiable — fresh data genuinely could show drift (an acquisition-
regime shift, a seasonal or geographic change in the banded confuser would drop the fresh precision),
and that would be a real finding, reported regardless. The generator + its synthetic-fixture test + this
amendment commit before any score is seen; scores hit disk before any metric; a re-run refuses to
overwrite the frozen vector without `--refresh`. This posture, not the parameter choices, is the answer
to the "too good to be true" reading of the lockbox result.

**How scored.** The fresh set is not composed at the operational prior (it is the raw verified pool), so
precision is not read off it directly. TPR/FPR at the dev-fixed threshold are prior-free; precision is
PROJECTED to pi = 0.05 via `project_metrics` — the same prior cell (2) is reported at — with the
realised-prior figure and a {0.04, 0.05, 0.06} sensitivity band riding along (the operational rate is a
4-5% approximation, not a constant). FPR rests on the full fresh-negative pool, so the projected precision
is tight. A **new-site subset** (footprint-disjoint from every split hotspot, flagged in the manifest by
the stage-2 builder) is read separately as the extrapolation-flavoured number, quoted only if its positive
count powers it; the full-set read is the honest primary claim (temporal robustness within the
interpolation regime).

**Sequence.** (1) this pre-registration commit — generator, test, amendment; (2) build and commit the
frozen fresh manifest (latest verdict after the pin, verdict in {positive, negative}, anti-joined against
the frozen split serial_ids, new-site tagged by footprint overlap); (3) materialise the fresh tiles into a
separate store; (4) score CPU-testmode, freeze `scores_fresh.csv`, derive and report. Reported beside the
lockbox cell (2) in the manuscript's lockbox-certification section (iws-14). Artefacts:
`results/fresh_holdout/{scores_fresh.csv, fresh_holdout_read.md, fresh_holdout_read.json}`; generator
`scripts/read_fresh_holdout.jl` (+ `test_read_fresh_holdout.jl`).
