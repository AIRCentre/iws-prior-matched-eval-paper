# Iteration-3 findings — the aggregation-head lever

Results as they land, one section per stage. Reasoning and pointers, not transcribed
numbers — the numbers live in `results/`. Design: `PLAN.md`; rationale: decisions.md D42.

## AH1 — Scaffold + pre-registration

Done (lab ed50904). The experiment dir is committed and `test_models.jl` is green: the
three heads honour the 256×256×1 → (1, N) ∈ [0, 1] forward contract, sit just over the
width(m=2) backbone (gem 131,330, attn 131,458, attn2 135,490 — heaviest 3.2%, against
A5b's null that +160k bought nothing), and each new head type (GeMBlock, AttnPool,
AttnPool2) round-trips through JLD2. Counts are frozen in the test for pre-registration;
none have been trained. The aggregation op is the sole change from width — the rank-order
lever (D31) aimed at the banded confuser that global-average pooling discards (D37/D42).

## AH2 — Head ladder results

Done (lab 6187683; apparatus 09fb306). gem promotes: generalised-mean pooling lifts
precision at the recall floor over width's global-average pool, seed-paired and clearing the
pre-registered margin (D42) on every seed, where both attention heads sit clearly below
width and the second attention layer pays nothing (the attn2−attn marginal ties). AUC and AP
concur for gem but do not carry the decision — the operating-point precision does. The
aggregation lever (D42) is vindicated in the GeM form: the pooling op, not capacity (A5b),
moved the metric.

This is the outcome, and the dev-side mechanism is now identified. gem and the attention
heads share the identical frozen backbone and differ only in the aggregation op, yet
split in opposite directions: across all five seeds the attention heads reach training
loss roughly an order of magnitude below gem (`runs/*/train_log.csv`) while generalising
worse — saturating nearly all dev negatives toward zero, with lower AUC — so their
no-lift is overfitting on the limited positive budget (PLAN critique #3) at the
inherited recipe, not under-training. The recipe is held fixed (architecture the sole
IV), so whether a regularised attention head would close the gap is untested. AH3's
remaining question is narrower: whether gem's gain lands specifically on the banded A4
confuser-negatives (D37) the lever exists to suppress. The numbers, band, PR/ROC and
score-distribution figures live in `results/` (`head_ladder_summary.md`,
`head_ladder.json`, `head_ladder_band.csv`, `head_ladder_contrasts.csv`, `figures/`);
the read carries the verified-pool caveat (PLAN critique #4) — dev negatives are the
validator-burden population, not the operational error mix. One artefact caveat from the
audit: the per-run `metrics.csv` records eval-time AUC/AP from full-precision scores,
whereas the summary recomputes them from the 6-dp `scores_dev.csv`; for the saturating
attention heads these diverge — the saved-scores recompute is authoritative, and
precision@recall-0.80 and the gem verdict are unaffected, the operating point lying away
from the saturated tail. gem is the designated model for the single lockbox read
(D32/AH4), held and consent-gated. Rationale: D43.

## AH3 — Confuser-negative read

Done. The set is `build_confuser_set.jl` → `confuser_set_20260621T120557Z.csv`: dev
negatives within 5 km great-circle of the two documented confuser-site centres (152.84°E,
153.07°E, D37) — sub-vignette, well inside the 17.5 km between the sites and the 72 km to
the nearest other negative, so every 12-day-repeat pass at a site is taken and no other
scene's centroid is reached; the three 152.84°E firing serials anchor it (asserted
recovered), site B is its single documented dev pass, and the 40-scene irreducible core is
enumerated alongside (FP-reproduction wobble 0). The read is `confuser_read.jl` and
`residual_geography.jl`, gem vs the width(m=2) baseline at each model's own recall-0.80
operating point, scores off disk.

Mechanism: gem's learned GeM exponent is ≈4.9 on every seed (`gem_p.json`), well off
average pooling (p=1) toward max-like pooling — it weights the peak response, the localised
structure global-average pooling dilutes against a diffuse banded confuser. The lever works
by emphasising the peak, not by learning where to attend; the attention heads can attend
and overfit instead (D43) — two findings, not one mechanism.

Suppression is strong at the class level and partial at the demonstrated site. Across the
40-scene core, persistent (all-five-seed) firing falls from width's 30 to gem's 12, gem
clearing 20 of width's 30; but on the three 152.84°E fires gem lowers every score and
clears none — the stubborn one (1380174) is the scene the confuser story was built on. So
gem suppresses the banded *class* while the most-demonstrated site persists, and the result
rests on the population, not the three scenes.

Geography does not separate what gem fixes from what it keeps: the 20 cleared and the
residual are both clustered banded look-alikes (`residual_geography.md`) — cleared
decisively (null p < 0.001), the residual clustered too once its lone polar outlier
(1380174) is dropped (leave-one-out mean nearest-neighbour 1966 → 1399 km, null p 0.045 →
0.001). The residue is harder *instances of the same class*, not a separable sub-region, so
the next-lever question is left to the precision-ceiling read.

On the bar: gem's 0.924 precision at the recall-0.80 floor (AH2) clears the
precision@recall-0.80 ranking target of 0.90; its max dev F1 ≈ 0.88 (`gem_f1.json`) is
short of the F1 0.90 interim bar (GOALS), which is arithmetically unreachable at the
recall-0.80 floor and lives only at a promotion-time operating point (D35). Distinct 0.90s
— see D44.

Caveats: dev negatives are the verified pool, not a stream sample (critique #4); the
footprint sites carry single-expert labels (confuser_sites.md); and the core is defined
from the factorial cells' errors, so gem clearing it partly restates its overall precision
gain — interpretability, not a gate (critique #7). gem's residual 12 is the
precision-ceiling input.

## AH3b — Precision-ceiling read

Done. `ceiling_read.jl` (gated by `test_ceiling_read.jl`) reports the precision/F1 ceiling
gem's false-positive floor imposes, as a spectrum over the irreducibility criterion rather than
one chosen floor (the D29 sensitivity discipline). For each floor S the ceiling is exact: the
dev PR curve re-swept on (all positives + S), every negative outside S taken as perfectly
rejected. Floors run from the strictest — the 12 residual scenes gem fires on across all five
seeds that also sit in the factorial 40-core — through negatives firing in ≥5/4/3/2/1 of the
five seeds at the recall-0.80 operating point, to the full negative set, which recovers gem's
actual curve. Numbers in `results/ceiling_read.{md,json}`; figure `results/figures/precision_ceiling`.

No hard ceiling. The irreducible core does not bind near the destination: the 12-core ceiling is
max-F1 0.993, and the 25 always-firing negatives leave it at 0.986. F1 0.95 is reachable in
principle — the ceiling crosses it between the ≥2/5 floor (70 negatives, ceiling 0.961, clears)
and the ≥1/5 floor (107 negatives, 0.942, misses). At full recall F1 0.95 needs precision ≈
0.905, i.e. ≲ 91 false positives against the 865 dev positives, so the binding constraint is the
size of the FP mass, not an irreducible architectural wall.

The FP mass is two populations. Of ~58 false positives per seed at recall 0.80 (range 51–62), 25
fire in all five seeds — the systematic core, 12 of them the factorial-irreducible residual the
aggregation lever already halved (AH3) — while the rest is a seed-variable tail (37 negatives
fire in exactly one seed, 19 in two, 16 in three, 10 in four). The headroom between gem's actual
max-F1 ≈ 0.88 and the strict-floor ceilings is that variable tail together with the same-class
systematic rump, not a fresh separable target.

Bound, not verdict. Dev negatives are the verified pool, harder than the live stream (critique
#4), so the operational ceiling is at least this high; the strict floors derive from the
factorial cells' errors, so they are interpretability, not a gate (critique #7); footprint labels
are single-expert. A ceiling above F1 0.95 says the destination is reachable on this data and
architecture if the reducible FP mass is removed — it does not assert that a cheap lever removes
it. The timing decision — push a further lever now, or bank gem and feed the proven variety
lever (D31) with more data — rests on this read but is not closed here.

## FN core — the systematic-miss floor (iws-13 step 4)

Done. `fn_core.jl` (gated by `test_fn_core.jl`) builds the cross-model false-negative core — the
systematic-miss estimate the operational operating point (step 6, D35/D45 §4) is set against, the
FN mirror of the FP 40-core (D37). A positive is missed by a (model, seed) when it scores below
that run's recall-0.80 threshold (recomputed from the scores, cross-checked against `metrics.csv`);
the core is read on three nested axes, persistent (all five seeds) on each — cross-seed (gem alone),
cross-architecture (gem, width, attn, attn2 on cell D), cross-recipe (the iteration-1 factorial
cells A/C/D/E on the deployed 34k net). Numbers in `results/fn_core.{md,json}`; figure
`results/figures/fn_core`.

The systematic floor is ~34 positives and flat across the band. The funnel narrows gem-persistent
106 → architecture-systematic 38 → all-axes core 34 (recipe-systematic 88); the headline FN core is
the 34 missed by every seed, every architecture and every recipe. At the deploy seed (23) the
recall-floor band {0.70, 0.75, 0.80, 0.85} forgoes 259 / 209 / 173 / 128 positives, of which the
systematic core is 34 at every point — so the operating-point choice within the band trades
precision against *stochastic*, recoverable recall only (139 of the 173 forgone at recall 0.80),
while the systematic loss is fixed wherever it lands. That is the step-6 input: the band is a
recoverable-recall dial above a ~34-scene floor the operating point cannot move.

The floor corroborates the deployed prior. 34/865 ≈ 3.9% sits on the deployed `20260602-01` model's
242/6435 ≈ 3.8% sub-0.5 floor (baseline handover §6) — two different models, two different
populations, the same few-percent systematic-miss floor. Read as "a few percent", not an equality:
the deployed figure is the operational adjudicated set at a 0.5 cut, gem's is the dev pool at the
recall-0.80 operating point.

Secondary, interpretive: architecture diversity recovers more hard positives than recipe diversity.
All-architectures-persistent collapses to 38 where all-recipes-persistent only reaches 88, and the
attention heads miss fewer positives than gem or width (per-family persistent: attn 73, attn2 68,
gem 106, width 125; recipes A/C/D/E 102–127) — swapping the head catches more of the hard positives
than swapping the training recipe. The FN-side echo of AH2/AH3, where the aggregation op carried the
discrimination.

Bound, not verdict, and the caveat runs opposite to the FP ceiling. The dev positives are the
verified-unanimous pool, so the fainter, ambiguous true positives (adjudicated inconclusive) are
absent — the core UNDER-states the operational systematic-miss rate, where the AH3b FP ceiling
over-stated precision by holding hard dev negatives. Seed-persistence is the within-model
recoverability proxy and cross-architecture/recipe persistence the between-model one; neither is
production reprocessing exactly, so "systematic" is scoped to this model family and this data, not
"permanent". The cross-architecture/recipe axes are what keep a gem-defined core from being circular
(critique #7): a miss shared by models that never saw the same training data is not a gem quirk. The
operating point (step 6) is the next step; the lockbox (AH4) stays held and consent-gated.

## AH4 — Lockbox read

Done (lab 853233a; pre-reg ba20917; read env feedffd). The single lockbox read (D32/AH4/D49), spent
on gem this cycle on Jay's express consent: one CPU testmode forward of the normalized deploy bytes
(the bytes that deploy, D46) over the 30,740-scene lockbox at the operational prior, under the
committed JLD2-0.6.4 read env, `read_lockbox.jl` gated by `test_read_lockbox.jl`. The per-scene score
vector froze to `results/lockbox/scores_lockbox.csv` before any metric; AUC, AP, the lockbox-internal
p@recall-0.80, the {0.70,0.75,0.80,0.85} band, and the operational/balanced figures at the dev-fixed
threshold (seed 23, handed in, never re-chosen — the eval.jl headline-set discipline) all derive off
that frozen vector, so the model does not touch the lockbox again. Numbers in
`results/lockbox/lockbox_read.{md,json}`; rationale D49.

gem is certified. Discrimination is statistically identical to dev (AUC essentially unchanged), and —
the load-bearing read — the dev-chosen operating point, applied untouched to held-out data, still
clears the 0.80 recall floor at the dev precision level: no optimism penalty, the operating point
transfers. The lockbox-internal p@recall-0.80 sits at or above dev's.

The one caveat for the writeup: the lockbox slightly EXCEEDS dev (both p@recall-0.80 and AP),
inverting the expected small downward gap. With AUC near-identical this is sampling at the same ~5%
prior on a larger independent draw and PR-curve shape, not the model being better on held-out data
and not leakage — the split is sealed and quarantined (D06), preprocessing is per-tile, the bytes are
sha-gated, the model never trained on it. A GMD reviewer will see lockbox > dev, so the framing is
that the lockbox confirms dev with no optimism penalty. Report-regardless (D07): this is the
pre-deploy operational-precision estimate, paper-2 cell (2) (iws-14), and it feeds the AH5/step-6
operating point and the op-validation gate (D45 §7) — a major input, not a deploy green light.

## Fresh-holdout — out-of-time cell (2) (iws-14 / D53 / D55)

Done (build pre-reg 46162e1, read pre-reg 2166cee; read env feedffd). The temporal-robustness
companion to the lockbox certification (AH4): the same normalized deploy bytes (sha 9183ed…) and the
same dev-fixed threshold (seed 23, 0.935449), scored over a fresh held-out set — 11,843 verified
images whose last verdict post-dates the split-lock pin and which are anti-joined off every split
member, so the data did not exist when the split was frozen and cannot have leaked (D53). Materialised
by `build_fresh_tilestore.jl` into `tilestore_fresh` — byte-identical store layout under the
iteration-1 harness recipe env (Images 0.26.2 / ImageTransformations 0.10.2 / FileIO 1.19.0), so
preprocessing cannot drift and the read measures temporal robustness, not a preprocessing delta — and
read by the pre-registered `read_fresh_holdout.jl`. Scores froze to `results/fresh_holdout/scores_fresh.csv`
before any metric; numbers in `fresh_holdout_read.{md,json}`, store provenance in `fresh_tilestore_build.json`.

Discrimination transfers; the fixed operating point does not. Out-of-time AUC is 0.987, essentially the
lockbox/dev level (0.993) — the model separates the classes as well on data a fortnight past the freeze.
But at the fixed dev threshold precision falls from the lockbox's 0.927 to 0.810 at π=0.05, recall about
steady (0.827 → 0.810). The whole of the precision drop is the false-positive rate roughly tripling at
that threshold (lockbox 0.0034 → fresh 0.0100 — about 112 false positives over the 11,164 fresh
negatives): the post-pin negative population puts more mass above 0.935449 than dev did, so the
dev-fixed cut admits more of it. This is not a composition artefact — the projection already corrects to
π=0.05, the {0.04, 0.05, 0.06} band keeps fresh precision (0.771 / 0.810 / 0.837) well below the lockbox
even at π=0.06, and AP falls (0.944 → 0.890) despite the higher realised prior (5.7%), which would have
lifted it — so the PR curve genuinely degraded out-of-time, localised entirely to negative-side
precision at the cut.

Two tiers of caveat, deliberately not one. The full read is not thin — 679 positives / 11,164 negatives
is a real estimate, the FPR especially tight on the 11k negatives — but it is a single ~10-day
out-of-time window on the review-selected verified pool (cell (2)'s standing caveat), one snapshot of
drift, not a trend. The new-site subset IS underpowered: 736 scenes but only 20 positives, so its AUC
(0.986, carried by the 716 negatives) is worth quoting while its precision/recall (0.720 / 0.750) are
not — reported as underpowered, not as an extrapolation number. The model is not blind to new geography;
there are simply too few new-site positives in this window to claim a figure.

For the paper this strengthens rather than dents the thesis (D56): discrimination is robust out-of-time
while a fixed dev-set operating point is not, and a balanced evaluation would have surfaced none of it —
the instrument catching real degradation is the argument for prior-matched, out-of-time evaluation, not
a hole in it. Reported in §5.3 as exploratory and caveated. The deployment consequence is tracked
separately under iws-13: the fixed threshold (step 6) decayed materially over ~10 days, so step 7's
op-validation gate must validate the operating point against a current slice rather than inherit the dev
point.

## AH5 — Report + promotion

(pending)
