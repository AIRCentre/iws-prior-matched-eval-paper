# Tracker — prior-aware retrain (iws-1)

Ordered implementation steps for the iteration-1 design in `PLAN.md`, sequenced by
execution order, not category. This file is the forward-looking status thread: it
says what is next and where each step stands, and it updates as results arrive.
Backward-looking conclusions live in `FINDINGS.md`. Numbers live in the `results/`
artefacts and nowhere else — a step that feeds a value into the next one references
the artefact (e.g. "set the swept ratio from `results/<artefact>.json`"), it does
not transcribe the number here.

Status keys: `todo` · `blocked` · `in-progress` · `done`. Local issues are
`iws-N` (project `issues.yaml`); GitHub `#N` are lab-repo model-code issues.

---

## S1 — Lab repo build-out · done
Pinned `Project.toml` + `Manifest.toml` resolved under Julia 1.10.11 to the deployed
platform versions (Lux 1.31.4, LuxCore 1.5.3, NNlib 0.9.34, JLD2 0.5.15, Images
0.26.2), the three verbatim contract sources (`src/model.jl`, `src/preprocess.jl`,
`src/serialize.jl`), and `scripts/smoke_contract.jl`. The smoke test passes against
real artefacts from the `iws` bucket: the June checkpoint reconstructs as
`Main.SAR_CNN`, a real WV vignette runs the verbatim N0f8→[0,1] preprocess + forward,
and `serialize_model` round-trips identically. The two inference-grade points are
closed; JLD2 here is 0.5.15-reads-0.5.15, the deployed 0.5→0.6 pairing stays
prod-proven. Manifest committed after un-ignoring it (D11). Unblocks S2 onward.

## S2 — Pinned data manifest · done · depends S1
Done 2026-06-21. Validated-pool manifest pinned at 2026-06-21T12:05:57Z (6,868
positives / 126,742 negatives), membership rule D17, generator
`scripts/build_dataset_manifest.sh` (lab 28acb1e), CSV archived to `s3ac` (D09).
Original task below.
Scripted manifest of the validated pool at a fixed timestamp (`serial_id` / `esa_id`
+ verdict-derived label), archived as the run's data pin (D09). Replaces the
unrecoverable platform training snapshot. Artefact → `manifest/`.

## S3 — Spatial structure of positives · done · iws-3
Stage 2a done 2026-06-21, then reopened and redone: the centroid-radius grouping
(D19) was superseded by **true-footprint-overlap** (D20). The WV footprint proved far
larger than the link radius — so scenes sharing most of their pixels were split into
different hotspots — and the components sweep, extended past footprint scale, showed
no scale-invariant grouping (scale-continuous structure), so one radius cannot serve
both the leakage and the region unit. The spatial leakage unit is now connected
components of true footprint interior overlap (PostGIS), emitted as a per-positive
`hotspot_id` table carrying `start_time_utc` (`results/positives_hotspot_id_*`, with
summary and maps); the region/extrapolation unit is explicitly cell-based, not a
radius (D20), and is built in S4. Stage 2b done: the within-hotspot gap distribution proved an orbit-repeat ladder,
not duplication, so there is no temporal sub-cut and the near-twin-cluster sub-unit is
dissolved — only sub-day pairs (under a day) are glued, and the recurrence structure is
handed to S4 site weighting (D21). Original task below.
Query `metadata` lat/lon for the verified positives; characterise the hotspot
distribution (recurrence, dominance, isolated detections). This is the empirical
input that fixes the near-twin cluster definition — it is *not* assumed in `PLAN.md`.
Artefact → `results/`; read into the split design.

## S4 — Leakage-safe split · done · iws-3
Done 2026-06-23. The interpolation split is built and committed
(`scripts/build_split_manifest.jl`, `manifest/split_manifest_*`,
`results/split_sizing_basis_*`; lab 84db165). The near-twin-cluster unit was dissolved
(D21): the leakage unit is the footprint-overlap hotspot (D20), the split is a
within-hotspot acquisition split with only sub-day pairs glued, negatives attach per
D22, and the positive partitions are CI-sized at h=0.02 — lockbox at the 0.80 recall
floor (1,537), dev at the expected 0.90 (865) — per D23/D24. Both evaluation weightings
remain computable from the manifest's `hotspot_id`. Residual (non-blocking): seal the
lockbox to S3 (membership already frozen by the commit) and build the
separately-reported extrapolation read once the equal-area cell scheme is set (open
since D20/D22). Original task below.
Build train / dev / lockbox on the near-twin cluster unit (hotspot × short time
window). Interpolation default; optional held-out-region extrapolation partition.
Size the positive partition by the CI needed on precision/recall (from S3's counts).
Dedup any future augmentation against the split. Freeze the lockbox to S3 storage
(`wws-jpinelo`) as a durable per-artefact put. Build the split so both evaluation
weightings (operationally-weighted; macro across hotspots) are computable.
Artefacts → `manifest/` (split assignment) + `results/` (CI sizing basis).

## S5 — Arm config + shared controls · done · depends S2,S4
`config/controls.jl` + `config/arms.jl`: the shared control block (deployed recipe per
D25 — Adam/no-wd, plain BCE, [0,1], head dropout 0.3, peak lr 4e-4, cosine+warmup, fixed
1:1 batch composition, prior by loss weight, augmentation off; step budget set by the S6
probe) and the four factorial cells A/C/D/E over (variety, ratio) at five seeds (D26).
Composition expressed as a rule the harness resolves against split_manifest — counts stay
in the manifest (single source of truth). Declarative :symbol config, dependency-free;
structural self-check in arms.jl. Done when both files are committed and check_config
passes; the behavioural realisation tests are S6.

## S6 — Training + evaluation harness · done · depends S1,S5 · shared src/
Shared harness in the lab repo `src/`: data loading reproducing the Images N0f8 -> [0,1]
chain (no z-score, D25); the two decoupled knobs of D26 — a fixed-1:1 class-balanced
minibatch sampler over a per-cell negative pool, and a class-weighted BCE realising the
configured effective prior; training loop on the pinned controls (Adam/no-wd,
cosine+warmup, fixed step budget); evaluation at the operational prior; ROC-AUC;
precision@recall-0.80; post-hoc prior calibration for Arm B. Measurement built in (timing,
row counts, throughput). Gating tests before any run is trusted (technical rule 8):
the preprocessing chain; the prior-scoring; the calibration; **the weighted loss actually
realises the configured effective prior per cell** (a miswired class weight silently
confounds the factorial); and **the wide cells traverse their full negative pool** within
the step budget (else "wide" is nominal). A convergence probe (baseline + one wide cell)
sets CONTROLS.total_steps before the twenty runs.

## S7 — Run the 2×2 factorial · done · depends S6
Twenty runs on the L4: the four cells A/C/D/E (D26) at seeds 11, 23, 41, 59, 83, under
the fixed step budget the S6 probe sets. Variety is the negative pool (narrow = per-seed
nested subset, wide = full pool); ratio is the loss-weighted effective prior on a fixed
1:1 batch composition; the deployed recipe and frozen architecture are the controls
(D25). Per-run scores + metrics (ROC-AUC, average precision, precision@recall-0.80 at
the operational prior) → `results/` artefacts.

## S8 — Arm B calibrated overlay · done · depends S9
Done 2026-06-25. Saerens closed-form prior correction over the balanced cells' dev scores —
Arm A (baseline) and Arm D (winner, for the D07 honest leg) — from the effective training
prior to the operational prior, no retrain. Primitive `src/calibrate.jl` gated by
`scripts/test_calibrate.jl`; driver `scripts/arm_b_calibration.jl`; artefacts
`results/arm_b_calibration.csv`, `arm_b_summary.md`, `arm_b_priors.json`,
`figures/arm_b_reliability.{pdf,png}`. The monotone invariance — precision@recall-0.80, AUC and
the operating-point confusion unchanged — is asserted per seed, discharging the decision rule's
beats-Arm-B clause by computation (D31); the correction makes the probabilities honest and the
EM-recovered prior corroborates the operational prior. Original task below.
Saerens post-hoc prior correction over Arm A's scores; no retrain. Corroborating, not
load-bearing — it answers the cheap-fix question (what calibrating the old model alone
would buy), with attribution resting on the factorial contrasts (D26). Metrics →
`results/` artefact.

## S9 — Attribution + decision rule · done · depends S7
Done 2026-06-25 (attribution artefacts and FINDINGS committed earlier; flipped to done once S8
supplied the Arm-B cross-check, so the S8-depends-S9 edge is consistent). Branch resolved per
D31/D32 — H2 (variety) confirmed, H1 (prior) refuted, promote D, lockbox reserved for the
post-architecture model. Artefacts `results/factorial_*`; reasoning in `FINDINGS.md`. Original
task below.
On dev at the operational prior, recall ≥ 0.80: the paired contrasts — variety (D−A,
C−E) corroborated by the prior-free ROC-AUC delta, ratio (E−A, C−D), interaction
(A−D−E+C) — read against the five-seed within-cell variance, with Arm B a cross-check
on the prior effect. Resolve the pre-registered decision rule to one of its three
branches; write the reasoning to `FINDINGS.md`, pointing at the S7/S8 artefacts.

## S10 — Headline lockbox read or null · todo · depends S9
Branch 1 → the single lockbox touch → artefact + the new model's three-number row.
Branch 2 → record the calibration-only finding; no retrain promotion. Branch 3 → null
result; architecture is the next lever, sequenced after (D25).
