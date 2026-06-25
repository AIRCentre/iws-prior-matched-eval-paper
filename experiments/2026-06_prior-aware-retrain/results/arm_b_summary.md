# Arm B - calibration cross-check (S8, iws-1)

Saerens post-hoc prior correction over the balanced cells' dev scores, from the
effective training prior π_src = 0.5 to the operational prior
π_tgt = 0.05. No retrain. Generated 2026-06-25T06:38:16 at source 27996b9,
data pin 20260621T120557Z. Per-seed numbers in `arm_b_calibration.csv`; recovered priors in
`arm_b_priors.json`; reliability curves in `figures/arm_b_reliability.{pdf,png}`.

Calibration is a monotone transform, so precision@recall-0.80, ROC-AUC and the
operating-point confusion are unchanged by construction - asserted to 1e-9 in the
driver, per (cell, seed). Arm B therefore moves no headline number; it makes the
probabilities honest (the D07 leg) and discharges the decision rule's beats-Arm-B
clause by computation (D31).

| cell | ECE raw->cal | Brier raw->cal | NLL raw->cal | p@r0.80 (fixed) | EM prior |
|---|---|---|---|---|---|
| A | 0.0698 -> 0.0124 | 0.0448 -> 0.0178 | 0.1788 -> 0.0756 | 0.7870 ± 0.0164 | 0.0640 |
| D | 0.0587 -> 0.0021 | 0.0327 -> 0.0139 | 0.1231 -> 0.0524 | 0.8316 ± 0.0135 | 0.0510 |

Reading: the raw scores are over-confident on the 5% dev set (the balanced-training
score-shift, S9); the correction lowers ECE/Brier/NLL while leaving precision@recall
fixed. The EM-recovered prior, blind to labels, lands near the operational ~5%.
Coverage caveat (PLAN critique #4): dev negatives are verified-pool, not stream.
Refs: saerens2002 (adjustment + EM), heiser2021 / dockes2021 (evaluation under shift).
