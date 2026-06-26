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

(pending)

## AH3 — Confuser-negative read

(pending)

## AH4 — Lockbox read

(pending)

## AH5 — Report + promotion

(pending)
