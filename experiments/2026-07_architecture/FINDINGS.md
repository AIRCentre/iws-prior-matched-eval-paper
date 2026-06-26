# Iteration-2 findings — architecture lever

Results as they land, one section per stage. Reasoning and pointers, not transcribed
numbers — the numbers live in `results/`. Design: `PLAN.md`; rationale: decisions.md
D34.

## A1 — Power check

The frozen dev split is comparison-paired, so the limiting noise is training
stochasticity, not the finite-dev draw; the resolvable inter-architecture gap is ~2-3
precision points (promotion margin ~0.02), against a >=7-point climb to the bar — the
ladder is adequately powered. `results/power_check.md`.

## A2 — Phase 0 re-read

**Gate verdict: architecture confirmed; cell D holds as the anchor.** Integrity first —
all twenty runs reproduce metrics.csv's confusion exactly (zero wobble), so scores,
labels, ids and thresholds are correctly aligned; the tile spot-check is now a formality
rather than a real risk.

The irreducible cross-cell core (FP wrong in every cell at every seed) is small against
D's FP burden — most of D's false positives are non-universal, i.e. already separable by
some run. Driving them toward the core takes precision@recall-0.80 from D's ~0.83 toward
the low-0.94s: real headroom past the 0.90 bar, and the core itself is a target a stronger
extractor could break into. Because the negatives are unanimous expert calls (D17), the
core is a feature-extractor limit, not label noise — a directly architectural finding,
not a data-or-protocol redirect.

Variety confirms at image level: narrow->wide fixes a sizeable, nameable FP population
(A\D, E\C), the look-alike class to design against in A4. The ratio lever, by contrast,
**reorders** the negatives (FP-set overlap ~0.5 across a ratio pair, not ~1.0) yet stays
precision-neutral at the operating point — consistent with S9's AUC drop on the ratio
contrast, and a correction to the earlier 'monotone shift' framing (the clean monotone
invariance is Arm B's calibration, D33, kept out of this look).

Caveat for A4: FP *counts* are seed-stable but FP *identity* is only moderately so
(Jaccard D/C ~0.55, A/E ~0.40), so the look-alike target is the seed-stable portion of
the FP set, not one seed's gallery. The FN sets are computed too and feed the
recall-floor / permanent-miss question (D35). Numbers and figures in
`results/phase0_summary.{md,json}`, `results/figures/phase0_*`.

## Data integrity (dataset-wide)

The A2 spot-check expanded into a dataset-wide integrity audit (one site's repeats looked
uncannily alike). No byte-identical duplicates anywhere in the bucket; ~80% of dev and
lockbox scenes co-locate with a train scene (the designed interpolation split), but
same-site cross-split structural similarity sits at the different-site null (median ~0.05,
0/400 sampled pairs near-duplicate) — so the splits do not leak, and the dev/lockbox reads
measure generalisation, not site recognition. Method and verdict: `results/integrity.md`.

The error-analysis spin-off — the recurring banded geophysical look-alikes the extractor
mistakes for ISW packets, with a demonstrated persistent firing confuser at one Antarctic
site — is written up separately as the named A4 target: `results/confuser_sites.md` (evidence
PDF `results/confuser_sites.pdf`).

## A3 — Harness generalisation

Done. `train_cell(...; model_fn = SAR_CNN)` builds the net through the injected
constructor while the harness keeps seeding it, so the default path is the
iteration-1 anchor unchanged — the retained CPU-determinism test (same seed,
identical parameters) is what guards that, rather than a committed golden, which
would be fragile across machines and Julia versions. A throwaway `tiny_net` proves
a non-SAR_CNN constructor flows down the identical loop, passes a forward-shape
contract check (256x256x1 -> (1, N) in [0,1]), and round-trips through the generic
serialize. Candidate architectures live in `models/` and are pre-registered in A4 —
none run here. Harness tests green; commit 3d33e79, closes #1.

## FP-core geography (A4 input)

The cross-seed irreducible FP core is 40 dev negatives — false-positive in every
cell at every seed at recall 0.80 — the permanent-confuser population, small against
a single D run's ~140 FP (consistent with A2). Mapped against the dev-negative base
it is *not* polar-concentrated: its |lat| > 60° fraction matches the base (0.075 vs
0.07; Monte-Carlo null p ≈ 0.53), settling the confuser note's single-seed suspicion
at the cross-seed level — the core is not a polar phenomenon. It *is* strongly
clustered: mean nearest-neighbour 638 km against a 1398 km negative-draw null (0/2000
draws as tight), so the permanent confusers recur at specific sites, globally
distributed rather than at the poles. The three 152.84°E Antarctic confuser scenes
are all in the core — genuine permanent confusers — but they are 3 of 40 and not
representative of its geography. For A4 this widens the target: the discrimination
class is the recurring banded geophysical look-alike wherever it appears, not a
high-latitude sea-ice special case. The same null shares one coherent draw for both
tests; base is the dev negatives, not equal area, so WV sampling skew is not read as
a model effect. Numbers/figures: `results/fp_core_geography.{md,json}`,
`results/figures/fp_core_*`.

## A4 — Ladder pre-registration

Done. The candidate ladder is frozen in `models/candidates.jl` and pre-registered as the
dated appendix to `PLAN.md`; none have run. Three constructors plus a deferred conditional,
all measured against the fixed anchor: width (uniform 2× channels, 131,329 params) the
capacity probe; dilation (block-2/3 ×2) and reduced first-conv stride both
parameter-identical to the anchor (34,465), the directed fine-texture / receptive-field
rungs the FP-core target motivates; a deeper-and-wider escalation pre-registered by spec and
trigger, constructor deferred until it fires. `scripts/test_models.jl` (harness env, CPU)
holds the 256×256×1 → (1, N) ∈ [0, 1] forward contract, the two param-neutrality equalities,
the width inequality (< the draft's 283,329), and a JLD2 round-trip on the one new type
(DilConvBlock). Measured counts confirm the design: anchor 34,465, width 131,329, both
directed rungs 34,465.

## A5 — Ladder results

**width promotes; the directed rungs do not; the conditional escalation does not fire.**
The pre-registered ladder (D38) ran on dev at five seeds, each rung seed-paired against
the fixed anchor (iteration-1 cell D, not re-run, D38). The capacity probe — width,
uniform 2× channels — is the only rung that beats the anchor by more than the dev
seed-paired 95% CI at the 0.80 ranking floor, and it lifts the whole reported
recall-floor band (D35), not just that point, and AUC with it: a rank-order gain (D31),
so genuine discrimination rather than capacity for its own sake. The dilated canary ran
first — the novel `Chain`/`DilConvBlock` serialize path — and validated the
train→checkpoint→reload→score pipeline end-to-end before the batch committed.

The two parameter-neutral directed rungs fail: stride1 (reduced first-conv stride,
higher early resolution) is a clear no-lift, its paired-Δ interval wholly below zero;
dilated (wider receptive field) a formal tie, the interval straddling zero but with a
negative point estimate. Read against D37's clustered banded look-alike, that says
neither higher input resolution nor a wider receptive field is the missing ingredient —
capacity in the global-average-pooled representation is (D38's reasoning for width, not
depth, as the capacity flavour).

The conditional deeper-and-wider escalation (D38) does not fire — gated on no rung
clearing the margin, and width does. dilated's tie is not escalated to nine seeds (D39):
the point estimate is the wrong sign, so more seeds cannot make it overtake width. width
is the model A7's single lockbox read (D32) and A8's reporting (D07) land on; A6's
decoupling is vacuous for width (architecture-only on the inherited recipe), leaving the
draft-net rung under iws-10.

Numbers, the band table, the seed-paired contrasts and the figure:
`results/ladder_summary.md`, `results/ladder.json`, `results/ladder_band.csv`,
`results/ladder_contrasts.csv`, `results/figures/ladder.{pdf,png}`. Driver
`scripts/run_ladder.jl` (harness env, gated by `test_run_ladder.jl`); consolidation
`scripts/compare_ladder.jl` (analysis env, gated by `test_compare_ladder.jl`); per-rung
runs under `results/runs/{dilated,width,stride1}_seed*`. Lab 7cdaf53.

## A5b — Capacity ladder

The width multiplier was escalated past A5's m=2 promotion — width3 (m=3, 290,657) and
width4 (m=4, 512,449), five seeds, A5's apparatus on cell-D data (D41). The curve plateaus
at m=2: width3's marginal gain over width is a tie straddling zero, and width4 — the
pre-registered one-rung-past-the-knee confirmation — is also a tie, AUC flat across the
chain. The knee is at m=3 (find_knee), confirmed by width4; m=5 was not triggered (it was
conditional on the rule not tripping at m=4, and it tripped at m=3). The one capacity payoff
was m=1 to m=2 (A5). **width (m=2, 131,329) is the promoted architecture**, the precision
peak.

m=3 (290,657) sits at the draft net's parameter scale (283,329) and the curve is flat
there, so the GMD draft net's extra capacity would not have helped at the operating point —
its capacity is a point on our flat curve. The D40 lineage result is a demonstrated plateau,
not asserted, and it settles D41's demotion of the draft net to reference-only.

width peaks below the 0.90 interim bar, and capacity is now shown not to close the gap. Per
PLAN critique #4 a plateau below the bar is the signal for a different mechanism, not more of
the same lever — the indicated next lever is the aggregation head (iteration-3, pre-registered
in D42): a spatially-weighting pool to attack the banded A4 confuser that global-average
pooling discards. Trigger 2 of the stopping rule (overfitting onset, the train–dev gap) reads
from the saved checkpoints separately; width4's low train loss is the expected high-capacity
signature, to be quantified there.

Numbers, the band, both contrasts (vs-anchor and marginal) and the capacity curve:
`results/capacity_summary.md`, `results/capacity.json`, `results/capacity_band.csv`,
`results/capacity_contrasts.csv`, `results/figures/capacity_curve.{pdf,png}`. Per-rung runs
under `results/runs/{width3,width4}_seed*`; harness_sha per `results/runs/metrics.csv`.

## A6 — Winner decoupling

(pending)

## A7 — Lockbox read

(pending)

## A8 — Report + promotion

(pending)
