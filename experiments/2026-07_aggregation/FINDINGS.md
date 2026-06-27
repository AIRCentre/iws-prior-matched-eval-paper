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

This is the outcome, not the mechanism. gem and the attention heads share the identical
frozen backbone and differ only in the aggregation op, yet split in opposite directions —
why soft generalised-mean pooling helps where learned spatial attention hurts is AH3's
question, on the banded A4 confuser (D37) the lever exists to suppress. The numbers, band,
PR/ROC and score-distribution figures live in `results/` (`head_ladder_summary.md`,
`head_ladder.json`, `head_ladder_band.csv`, `head_ladder_contrasts.csv`, `figures/`); the
read carries the verified-pool caveat (PLAN critique #4) — dev negatives are the
validator-burden population, not the operational error mix. gem is the designated model for
the single lockbox read (D32/AH4), held and consent-gated. Rationale: D43.

## AH3 — Confuser-negative read

(pending)

## AH4 — Lockbox read

(pending)

## AH5 — Report + promotion

(pending)
