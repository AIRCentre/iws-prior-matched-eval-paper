# Iteration-3 tracker — the aggregation-head lever

Stages in execution order. Status: `planned` / `active` / `done`. Design and
rationale: `PLAN.md`, decisions.md D42. The baseline is the iteration-2 promoted
width net (m=2); its per-seed dev scores are reused, not re-run.

## AH1 — Scaffold + pre-registration · done

This dir, `PLAN.md` (design + the adversarial critique as the close gate),
`TRACKER.md`, `FINDINGS.md`; the three head constructors in `models/candidates.jl`
(GeMBlock, AttnPool, AttnPool2 + gem_net/attn_net/attn2_net) and the CPU contract test
`scripts/test_models.jl`. Harness env only; no analysis env yet (declared at AH2 with
the comparison, as iteration-2 deferred it to A2). **Done when:** the tree is committed,
the adversarial critique is in `PLAN.md`, and `test_models.jl` is green with the measured
param counts frozen.

**Done 2026-06-26 (lab ed50904).** Tree committed; the adversarial critique is in
`PLAN.md`; `test_models.jl` green — forward contract, near-neutrality, frozen exact
counts (131,330 / 131,458 / 135,490), and a JLD2 round-trip per head type (GeMBlock,
AttnPool, AttnPool2).

## AH2 — Run the head ladder · done

Webtop GPU, the inherited apparatus, dev-only, five seeds per rung, each rung seed-paired
against the fixed width baseline (scores reused). Precision reported across the band
{0.70, 0.75, 0.80, 0.85} (D35), not only at 0.80. Needs the per-experiment analysis env
(declared and resolved here). **Done when:** per-rung dev metrics (with the band) committed
and compared under the decision rule (~0.02 seed-paired CI vs width), and the
within-ladder marginal (attn2 vs attn) read.

**Done 2026-06-27 (lab 6187683; apparatus 09fb306).** All 15 runs (attn2/gem/attn × 5
seeds, cell D, 30000 steps) committed with the band, the analysis env resolved, and compared
under the decision rule; the attn2−attn marginal read. **gem promotes**; attn and attn2
no-lift; the marginal ties (the second attention layer pays nothing). gem is the designated
lockbox model (D32/AH4), held. Numbers in `results/head_ladder_summary.md`; rationale D43;
FINDINGS AH2.

## AH3 — Confuser-negative secondary read · done

Define and pin the confuser-negative dev `serial_id` set from the confuser footprint
geometry (152.84°E / 153.07°E, D37) — verified or defined here, not assumed ready — then
report whether the promoted head suppresses scores there. Secondary / consolidation, not
the promotion gate. **Done when:** the pinned set and the score-suppression read are
committed.

**Done 2026-06-29.** Set pinned (`build_confuser_set.jl` →
`confuser_set_20260621T120557Z.csv`: the four footprint serials plus the 40-scene core,
wobble 0) and read (`confuser_read.jl`, `residual_geography.jl`, gem vs width). Mechanism:
GeM exponent ≈4.9 (`gem_p.json`), peak-emphasising pooling. Class-level suppression strong —
core persistent firing 30 → 12, gem clears 20 of width's 30 — the demonstrated 152.84°E site
partial (all three scores fall, none clears; 1380174 persists). Cleared and residual are the
same clustered banded class (`residual_geography.md`). Numbers in `results/`; rationale D44.

## AH3b — Precision-ceiling read · done

The precision/F1 ceiling gem's false-positive floor imposes, reported as a spectrum over the
irreducibility criterion (the D29 sensitivity discipline), not one chosen floor; the hinge for
the timing decision. Cheap — dev scores off disk, CPU, nothing re-run. **Done when:** the
ceiling spectrum and the FP-mass structure are committed and the F1-0.95 reachability is stated
as a bound against the verified-pool caveat.

**Done 2026-06-29.** `ceiling_read.jl` (gated by `test_ceiling_read.jl`). No hard ceiling: the
12-core ceiling is max-F1 0.993 and F1 0.95 is reachable in principle, the ceiling crossing it
between the ≥2/5 floor (70 negatives) and the ≥1/5 floor (107) — ≲ 91 false positives against
865 dev positives. The FP mass is a 25-scene systematic same-class core (12 of them the
factorial-irreducible residual, AH3) plus a seed-variable tail. Bound, not verdict
(verified-pool #4; core from factorial errors #7). Numbers in `results/ceiling_read.{md,json}`,
figure `results/figures/precision_ceiling`; FINDINGS AH3b. The timing decision rests on this
read, not closed here.

## AH4 — Lockbox read · done

Single touch (D32) on the strongest model. **Never touched without Jay's express consent**
(2026-06-26). Held for iteration-3's strongest model; if the heads tie width, the read
lands on width, still only on consent. **Done when:** the one lockbox read is recorded.

**Done 2026-06-30 (lab 853233a; pre-reg ba20917; read env feedffd).** The single read
(D32/AH4/D49), on Jay's express consent: one CPU testmode forward of the normalized deploy bytes
(sha 9183ed…, the bytes that deploy) over the 30,740-scene lockbox at the operational prior, under
the committed JLD2-0.6.4 read env. `read_lockbox.jl` (gated by `test_read_lockbox.jl`) froze
`results/lockbox/scores_lockbox.csv` first, then derived AUC/AP, the lockbox-internal p@recall-0.80,
the {0.70,0.75,0.80,0.85} band, and the operational/balanced figures at the dev-fixed threshold
(seed 23, handed in, never re-chosen) — all off the frozen vector, the model untouched thereafter.
**gem is certified:** AUC ≈ dev, lockbox p@recall-0.80 ≥ dev, the dev operating point transfers above
the 0.80 floor, no optimism penalty; the slight excess over dev is sampling on a larger draw at the
same prior, not leakage. Numbers in `results/lockbox/lockbox_read.{md,json}`; rationale D49.
Report-regardless; feeds the AH5 operating-point and op-validation gate, not a deploy green light.

## AH5 — Report + promote · planned

Three-number axis (D07) on the promoted model; the operational operating point chosen here
from the band and the then-current cross-architecture FN core (D35), separate from the
fixed ranking floor; integration into `ml_trainer`/`ml_classifier` with the contract smoke
test. Reporting gated on iws-10. **Done when:** the model is promoted, the operating point
chosen, and the reporting axis filled.

**AH5 input — FN core built 2026-06-30 (iws-13 step 4).** The cross-model systematic-miss floor
the operating-point choice is set against (D35/D45 §4) is now read: ~34/865 (~4%), flat across the
{0.70, 0.75, 0.80, 0.85} band, so the band is a recoverable-recall dial above a fixed floor.
`results/fn_core.{md,json}`, FINDINGS. The operating-point choice it feeds, the lockbox read (AH4)
and the three-number reporting remain.
