# Iteration-2 — architecture lever

Lift precision at the pinned recall floor far enough to clear the F1 ≥ 0.90 interim
bar and move toward 0.95, by improving the model itself. The data levers
(iteration-1) capped at ≈ 0.83 precision@recall-0.80 on dev — a real, significant
lift over the same-snapshot baseline, but short of the bar, and the threshold cannot
close the rest (iws-2). Architecture is the confirmed next lever (D25 option A, D32,
D34).

This iteration inherits iteration-1's frozen split, prior-matched evaluation and
harness wholesale. It changes one thing: the network. Provenance and rationale live
in `decisions.md` (D34 governs this iteration); this file is the design, the sibling
`TRACKER.md` the stage status, `FINDINGS.md` the results as they land.

## The principle that governs everything here

Precision at a pinned recall is a rank-order property. It depends only on how cleanly
the model separates true internal-solitary waves from the high-scoring
confident-negative look-alikes, not on where the probabilities sit. That is why
iteration-1 found the variety lever (more distinct negatives taught better separation)
and why calibration and the training prior could not move the metric — both are
monotone transforms of the score (D31, D33). So the only architectural change worth
making is one that buys better *discrimination*. Loss reweighting, focal loss,
threshold moves and post-hoc calibration are excluded as levers for this metric; they
have already been shown inert on it. The lever is feature quality and capacity,
matched to the data.

## Inherited, not re-decided

- The frozen interpolation split, manifest pin `20260621T120557Z` (D24). No new
  dataset, no new manifest.
- Data composition pinned at **cell D** (wide negative pool, balanced effective prior
  realised by the class-weighted loss on fixed 1:1 batches, D26). Cell D is the
  iteration-1 winner and the anchor — subject to the Phase-0 audit below.
- Operational-prior scoring, precision@recall-0.80 as the headline metric, five
  StableRNG seeds, dev-only until the single lockbox read (D32). The lockbox stays
  sealed until the strongest post-architecture model.
- The `src/` harness (sampler, weighted-BCE objective, schedule, eval). The one
  change it needs is generalisation to accept a model constructor — see A3.

## Phase 0 — the gate (before any new network)

Iteration-2 does not assume it needs a new architecture. Phase 0 re-derives the
iteration-1 conclusions from the committed artefacts at the level of individual
images, and can falsify the need. It is nearly free (the twenty `scores_dev.csv`, no
training, no lockbox).

The aggregate S9 contrasts say variety helped, the prior did not, and D won. That is a
mean over seeds on `metrics.csv`. Phase 0 turns each claim into a set-level statement
the contrasts cannot make:

- **Error sets.** Per (cell, seed), derive the recall-0.80 threshold and the
  false-positive and false-negative image-id sets.
- **The irreducible core.** Intersect the false positives across all four cells. A
  stable core every cell fires on is, because the negative labels are unanimous expert
  verdicts (D17), a *feature-extractor* limit — not label noise and not intrinsic
  ambiguity. It is the concrete test of whether 0.90 is reachable on this data at all.
- **The variety-attributable set.** Narrow-cell false positives that the wide cells
  stop firing on. If the variety lever is real it should be a nameable class of
  look-alike, not an abstract delta.
- **The ratio effect, checked at image level.** The ratio pairs (A↔E narrow, D↔C
  wide) test whether the prior's precision-neutrality (H1 refuted) comes from
  rank-preservation or from reordering. The clean monotone invariance belongs to Arm B
  (post-hoc calibration, D33), excluded from this look; the *training* ratio may instead
  reorder the negatives while still landing precision-neutral at the operating point. The
  FP-set overlap and a score-shift scatter on shared scenes show which.
- **Seed-stability.** Jaccard overlap of each error set across the five seeds within a
  cell. If the errors wander with the seed, the attribution is shakier than the
  contrasts implied, and the D-baseline choice reopens.
- **Tile spot-check (integrity only).** A handful of images pulled to confirm the
  manifest labels, the score join and the tile bytes line up — that nothing was
  transposed between split build and scoring. The labels are expert-validated, so the
  tiles are not the unit of insight; the scores are.

**Verdict criteria.** Phase 0 confirms the iteration-2 premise iff D's win survives the
set-level look (not seed-fragile) and the residual error is dominated by a stable
confident-negative core (architectural, learnable). It denies it iff D's win is
seed-fragile (baseline reopens) or the residual is resolvable structure a data or
training-protocol move would catch (the carried-forward lesson is then not a new net).

## Power and the decision rule

Checked before the ladder, because an underpowered search is theatre (`scripts/
power_check.jl`, `results/power_check.md`). The comparison runs on the frozen dev
split, seed-paired, so the limiting noise is training stochasticity, not the finite-dev
draw. The empirical paired SE of a real lever comparison (variety D-A) is ≈ 0.0076,
giving a resolvable gap of ≈ 0.021 at bare significance and ≈ 0.028 at 80% power —
about two to three precision points, against a ≥ 7-point climb to the bar. The ladder
is adequately powered for the differences that matter.

**Decision rule (pre-registered).** A candidate is promoted only if it beats the anchor
by more than the dev seed-paired 95% CI, ≈ **0.02**, across five seeds. Candidates
within ~2 points of each other are ties: escalate the shortlist to more seeds (five →
nine tightens both the t-multiplier and the SE) or declare equivalence and pick on a
secondary axis (parameters, latency, simplicity). The absolute operational-precision CI
on the eventual headline model (≈ ±0.023 from the finite dev-negative count) governs
*reporting* the number, not *ranking* the models.

The 0.80 floor is the fixed *ranking* bar — held constant across all candidates and not
re-tuned mid-study, since it is wired into the frozen split's CI sizing (D23/D24). A5
additionally reports each candidate's precision across a recall-floor band
{0.70, 0.75, 0.80, 0.85}, read off the same dev scores, so the floor is a reported axis
rather than a single point (D35).

## The ladder

Architecture is the sole independent variable: data pinned at D, the apparatus
otherwise unchanged. The concrete rungs are pre-registered as a dated appendix to this
file *after* Phase 0, so they are motivated by the error analysis rather than chosen
ahead of it. The framework, cheapest-and-closest first:

- **Anchor** — the deployed 3-block SAR_CNN, the existing harness path.
- **Capacity** — a deeper or wider variant, to test whether plain capacity is the
  answer.
- **Inductive bias** — changes Phase 0 motivates: preserving more early spatial
  resolution (the deployed stride-2 7×7 first conv discards fine wave-packet texture),
  multi-scale via dilated convolutions, or a lightweight attention block.
- **The draft net** — the GMD draft's 4-block ≈ 283k-param network, tested at the
  *operational* prior (its current balanced number rests on a different network); gated
  on iws-10 recovering it.
- **Pretrained backbone** — single-channel-adapted, last resort if the above fall
  short, mindful that the EVA02 comparison is a stated non-goal.

If a bundled candidate wins (the draft net changes architecture *and* recipe at once),
its win is decoupled into architecture-only and recipe-only variants so the mechanism
is credited — otherwise we have a better number without knowing why, the confound that
retired the old-corpus comparison (iws-4).

## Promotion and reporting

The single lockbox read (D32) lands on the strongest model. Reporting is the
three-number axis (D07) on the promoted model. The *operational* operating point —
distinct from the ranking bar — is chosen here, at promotion, from the recall-floor band
and the then-current cross-architecture FN core, as a deliberate deployment choice rather
than an inherited constant (D35). Promotion into the platform is a real integration job —
the verbatim `ml_trainer`/`ml_classifier` model definitions and the contract smoke test
all change — not the clean drop-in the deployed net was.

## Adversarial critique (the close gate)

Iteration-2's design is not final until these are answered (rule 3, the way
iteration-1 was built).

1. **Selection on dev.** The lockbox protects the headline, but choosing the
   architecture happens on dev — try enough nets and the best dev number is
   optimistically biased. Mitigation: the bounded, pre-registered ladder and the
   seed-CI margin. Honest framing: lockbox is the unbiased read; dev selection is
   bounded and declared.
2. **Power at the comparison stage.** Resolved above: ~2-3 points, adequate for the
   climb on the table, with the ties-escalation remedy named.
3. **Capacity vs the positive budget.** 4,466 train positives is a hard constraint; a
   283k+ net on a scarce, subtle minority class risks overfitting. Capacity matched to
   the budget, not maximised.
4. **The ambiguity ceiling.** If Phase 0's irreducible core is large, no architecture
   closes the gap and the honest finding is a model ceiling below 0.90. Phase 0 leads
   precisely so this is known before any compute is spent. (And because the labels are
   unanimous, the core reads as a feature-extractor limit, not label noise — a
   directly architectural finding rather than a dead end, but still a finding that
   could redirect the whole iteration.)
5. **Architecture × data interaction.** Data is pinned at D; a higher-capacity net
   might exploit the variety lever differently. The data factorial is not re-run per
   architecture — declared, untested assumption.
6. **Promotion and operational cost.** A larger net costs more in ops (latency, the
   energy property D30 struck from the experiment but ops still pays), and the
   trainer/classifier verbatim contract makes a new architecture an integration job.
7. **The iws-10 gate.** Phases 0-3 need nothing from the recovered Arun model; the
   draft-net rung and the Phase-5 reporting do, so they fold in when iws-10 resolves.
   Arun's model was trained on a separate webtop (recovery deferred).
8. **The caveat that crosses from iteration-1.** Dev negatives are the verified pool,
   not a stream sample (iteration-1 critique #4) — the false-positive set is the
   validator-burden population, not the live-stream error profile; Phase 0's gallery is
   read with that in mind.

## Refs

decisions.md D07, D17, D24, D25, D26, D31, D32, **D34**; GOALS.md (objective hierarchy,
levers/route, definition of done); issues.yaml iws-1, iws-10, iws-11; iteration-1
`PLAN.md`, `FINDINGS.md`, `results/factorial_*`.


## Ladder — pre-registered candidates (2026-06-25)

Fixed after Phase 0 (A2) and the FP-core geography read (A4 input), so the rungs are
motivated by the error analysis rather than chosen ahead of it. Architecture is the sole
independent variable: data pinned at cell D, the iteration-1 apparatus otherwise unchanged
(operational-prior scoring, precision@recall-0.80 with the {0.70, 0.75, 0.80, 0.85} band
per D35, five StableRNG seeds, dev-only until the lockbox). Every rung is measured against
the fixed anchor — never rebased on a grown net, which would bundle capacity into the
directed rungs and rebuild the old-corpus confound (iws-4). Compute is not the binding
constraint, so the rungs run together rather than being sequenced to save it; ordering is
for attribution and the bounded-selection discipline (critique #1), not cost.

The target the geography read names is the recurring banded geophysical look-alike as a
global, spatially clustered class (D37) — the irreducible cross-seed FP core is 40 dev
negatives, not polar, strongly clustered — so the directed rungs aim at fine-texture and
receptive-field discrimination, not a high-latitude special case. Constructors live in
`models/candidates.jl`; the contract test `scripts/test_models.jl` builds each, checks the
256×256×1 → (1, N) ∈ [0, 1] forward contract, and asserts the param relationships below
(measured, not estimated — the counts here are the test's output).

- **Anchor** — the deployed 3-block SAR_CNN (`src/model.jl`), 34,465 params. The existing
  harness path and the fixed comparison point.
- **Width** (`width_net`) — uniform 2× channels, 1→32→64→128, pooled vector to 128;
  131,329 params. The capacity probe: does a larger pooled representation alone move
  precision@recall-0.80? The only param-adding rung, well short of the draft net's 283,329
  so capacity stays matched to the 4,466-positive budget (critique #3).
- **Dilation** (`dilated_net`) — block-2 and block-3 dilated ×2 (pad 4 and 2 to hold the
  feature-map sizing), block-1 unchanged; 34,465 params, identical to the anchor. A wider
  receptive field at unchanged resolution, so a win is multi-scale context, not capacity.
- **Stride** (`stride1_net`) — block-1 stride 2→1, preserving the early wave-packet texture
  the deployed stride-2 7×7 conv discards; 34,465 params, identical to the anchor (the
  global-average head absorbs the larger feature map). Memory-heavy at train time —
  gradient-checkpointed at A5 if it will not fit the L4 at batch 32 (the L40 is ops
  hardware, not the experiment box), with batch held fixed as a control.
- **Capacity escalation** (conditional; constructor deferred) — a deeper-and-wider net (a
  fourth block plus the width channels), authored and run only if none of width, dilation
  or stride beats the anchor by more than the 0.02 dev seed-CI margin. The trigger is
  pre-registered here; writing the constructor only when it fires keeps a fallback from
  being dead code while still committing to it in advance, not post hoc.

The draft net (the GMD 4-block ≈283k net scored at the operational prior) is A6, gated on
iws-10 recovering it, and a single-channel-adapted pretrained backbone stays the last
resort (EVA02 a stated non-goal) — both named in the framework above, neither part of this
first pre-registered set.

Promotion only on beating the anchor by more than ≈0.02 across five seeds (the decision
rule); ties escalate to nine seeds or are decided on a secondary axis. The single lockbox
read (D32) lands on the strongest model; three-number reporting (D07) on the promoted one.


## Capacity ladder — pre-registered (2026-06-26)

Supersedes the framework's "draft net" rung and the 2026-06-25 appendix's "draft net is
A6, gated on iws-10" line (D41): the GMD draft net is **not** a trained candidate. A5
found the capacity lever is the width of the global-average-pooled representation (D39),
so the ladder escalates that one axis — a uniform channel multiplier m on the deployed
3-block shape (`width_net(mult)`, `models/candidates.jl`), the lever the A5 width rung
(m=2) probed — not the draft net's 4-block depth, which A5's dilation and stride rungs
refuted. Architecture is the sole IV: cell-D data, the iteration-1 apparatus unchanged
(operational-prior scoring, precision@recall-0.80 with the {0.70, 0.75, 0.80, 0.85} band
per D35, five StableRNG seeds, dev-only until the lockbox). Measured counts
(`test_models.jl`):

- **width3** (`width3_net`, m=3) — 290,657 params, ≈ the draft net's 283,329, reached on
  the width axis. The draft net's *parameter scale* is therefore a point on our own
  recipe-controlled curve; the net itself is reported as a reference prototype (iws-10),
  annotated on the capacity curve, not trained.
- **width4** (`width4_net`, m=4) — 512,449 params, deliberately past the draft scale.
- **width5** (m=5, 796,705) — conditional, constructor deferred until the stopping rule
  fails to trip at m=4 (the A5 escalation-deferred precedent).

These exceed the draft scale on purpose: going past the budget-safe zone is how the knee
is *found*. Two pre-registered triggers set the top of the ladder; stop on the first.

1. **Diminishing returns.** Each rung is scored both against the fixed anchor (the A5
   promotion rule, ~0.02 dev seed-paired CI) and against its **predecessor** rung (the
   marginal gain). The knee is the first rung whose marginal gain falls inside the
   seed-paired CI; run exactly one rung past it to confirm the flattening, then stop.
2. **Overfitting onset.** With 4,466 train positives (critique #3), capacity eventually
   fits train while dev stalls. Read post-hoc by scoring a pinned train subsample from
   each saved checkpoint (no training-driver change) — the train–dev gap widening as dev
   precision@recall-0.80 plateaus.

Promote the best rung clearing the anchor margin; the **capacity curve** (precision band
vs m, the draft net annotated at its parameter scale) is the lineage deliverable (D40) — a
demonstrated diminishing-returns claim, not an asserted one. Driver
`scripts/run_capacity_ladder.jl` (rungs width3/width4, A5's resumable apparatus, eval
batch 128), gated by `test_run_capacity_ladder.jl`; the marginal-vs-predecessor contrast
and the train-subsample rescore are added to the consolidation after the runs land.
Pre-flight: GPU/CUDA re-verified on the box, and a mem-probe per rung at batch 32 — width4
may not fit the L4, in which case it is gradient-checkpointed at the fixed batch (D38), the
batch held as a cross-rung control (D27), decided on the probe, not assumed.

The single lockbox read (D32) lands on the strongest model; three-number reporting (D07)
on the promoted one. The draft net's role is the iws-10 reporting/reference correction; A6's
decoupling is vacuous for a width winner (architecture-only on the inherited recipe).
