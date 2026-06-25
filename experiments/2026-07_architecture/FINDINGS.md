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

## A4 — Ladder pre-registration

(pending)

## A5 — Ladder results

(pending)

## A6 — Winner decoupling

(pending)

## A7 — Lockbox read

(pending)

## A8 — Report + promotion

(pending)
