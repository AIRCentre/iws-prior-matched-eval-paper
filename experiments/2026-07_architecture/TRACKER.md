# Iteration-2 tracker — architecture lever

Stages in execution order. Status: `planned` / `active` / `done`. The gate is A2 —
A3 onward only matter if Phase 0 confirms the iteration needs a new network.
Design and rationale: `PLAN.md`, decisions.md D34.

## A1 — Scaffold + power check · done

Folder, this tracker, `PLAN.md`, `FINDINGS.md`; the power check as the first committed
artefact (`scripts/power_check.jl` → `results/power_check.md`), fixing the promotion
margin off iteration-1's committed contrasts. Stdlib only, no analysis env.
**Done when:** the tree is committed and `power_check.md` carries the resolvable gap
(~0.02) and the margin.

## A2 — Phase 0 re-read (the gate) · done

Set-level re-derivation of the iteration-1 conclusions from the twenty
`scores_dev.csv`: error sets per (cell, seed), the cross-cell irreducible core, the
variety-attributable set, the ratio-pair effect check, seed-stability, and the
small integrity tile spot-check. Needs the analysis env (declared and resolved here,
not in A1). **Done when:** a Phase-0 findings note + figures land and the gate verdict
is recorded — D survives as anchor / reopens, architecture confirmed / lesson is
data-or-protocol.

## A3 — Generalise the harness · done

`train_cell(…; model_fn = SAR_CNN)` accepts a model constructor; default stays
`SAR_CNN` so iteration-1 reproduces byte-for-byte. Extend `test_train.jl`: a second
tiny architecture trains a few steps, the SAR_CNN path stays identical. Lab GitHub
issue, `Closes #N`. **Done when:** tests green and the anchor run is unchanged.

## A4 — Pre-register the ladder · done

The concrete rungs, fixed and dated as an appendix to `PLAN.md`, informed by A2.
Anchor + the framework rungs that the error analysis motivates. **Done when:** the
appendix is committed before any candidate runs.

## A5 — Run the ladder · done

Webtop GPU, same apparatus, dev-only, five seeds per rung, seed-paired against the
anchor. Each rung's precision is reported across the recall-floor band
{0.70, 0.75, 0.80, 0.85} (D35), not only at 0.80. **Done when:** per-rung dev metrics
(with the band) committed and compared under the decision rule.

**Done 2026-06-26 (lab 7cdaf53, D39).** width promotes — beats the anchor beyond the
seed-paired CI across the recall-floor band; stride1 a clear no-lift, dilated a
wrong-sign tie, neither escalated; the conditional deeper-and-wider escalation does
not fire. width is the promoted architecture. See FINDINGS A5; `results/ladder_*`,
`results/figures/ladder.{pdf,png}`.

## A5b — Capacity ladder (width escalation) · planned

The width multiplier escalated past the A5 m=2 probe (D41): width3 (m=3, 290,657 params,
at the draft net's scale), width4 (m=4, 512,449), conditional width5. Architecture the
sole IV, A5's apparatus and cell-D data unchanged, dev-only, five seeds, seed-paired both
against the fixed anchor and against the predecessor rung. A two-trigger stopping rule
(diminishing marginal gain within the ~0.02 dev CI; overfitting onset via a
checkpoint-rescored train–dev gap) sets the top — the curve and the 4,466-positive budget,
not a fixed large net. Pre-registered in the PLAN appendix (2026-06-26). Driver
`run_capacity_ladder.jl` + gating test; mem-probe + GPU re-verify pre-flights, width4
gradient-checkpointed at fixed batch if it will not fit the L4 (D38/D27). **Done 2026-06-26 (D42).** width (m=2, 131,329) is the promoted architecture and the
precision peak; the curve plateaus at m=2 — width3 ties it, width4 (the one-rung-past
confirmation) ties it, AUC flat — so the knee is at m=3 and m=5 is not triggered. See
FINDINGS A5b; `results/capacity_*`, `results/figures/capacity_curve.{pdf,png}`.

## A6 — Decouple any bundled winner · planned (vacuous for width)

Reduced by D41: width is architecture-only on the inherited recipe, so there is nothing to
decouple. The GMD draft net is no longer a trained candidate, so its architecture-vs-recipe
decoupling collapses into the iws-10 reporting/reference correction (re-source or strike the
draft-sourced cell-(1) metric, caption Table 1 / §4.3 as a reference prototype). **Done
when:** iws-10's reporting correction is recorded; no training work remains here.

## A7 — Lockbox read · planned

Single touch (D32) on the strongest model. Gated on iws-10 for reporting. **Done
when:** the one lockbox read is recorded.

## A8 — Report + promote · planned

Three-number axis (D07) on the promoted model; integration into
`ml_trainer`/`ml_classifier` with the contract smoke test. The operational operating
point is chosen here from the recall-floor band and the then-current cross-architecture
FN core (D35), separate from the fixed ranking floor. **Done when:** the model is
promoted, the operating point chosen, and the reporting axis filled.
