# Factorial attribution (S9)

Generated 2026-06-24T21:53:40Z · metrics `metrics.csv` · harness `c207b28` · manifest pin `20260621T120557Z`. Dev split, operational prior, recall ≥ 0.80. 5 seeds per cell; CIs are 95% one-sample t (df 4) on the seed-paired values.

## Per-cell means (95% CI)

| cell | variety | ratio | op P\@0.80 | AUC | op recall | op F1 | AP |
|---|---|---|---|---|---|---|---|
| A | narrow | balanced | 0.7870 [0.7666, 0.8074] | 0.9852 | 0.8000 | 0.7934 | 0.8642 |
| C | wide | operational | 0.8051 [0.7975, 0.8127] | 0.9846 | 0.8002 | 0.8027 | 0.8806 |
| D | wide | balanced | 0.8316 [0.8149, 0.8483] | 0.9878 | 0.8007 | 0.8158 | 0.8913 |
| E | narrow | operational | 0.7669 [0.7406, 0.7932] | 0.9828 | 0.8005 | 0.7832 | 0.8611 |

## Seed-paired contrasts

| contrast | metric | mean | 95% CI | t | p |
|---|---|---|---|---|---|
| variety D-A (balanced) | op_precision | +0.0446 | [+0.0234, +0.0658] | +5.85 | 0.004 |
| variety D-A (balanced) | auc | +0.0027 | [+0.0021, +0.0032] | +13.41 | 0.000 |
| variety C-E (operational) | op_precision | +0.0382 | [+0.0165, +0.0599] | +4.89 | 0.008 |
| variety C-E (operational) | auc | +0.0018 | [+0.0004, +0.0033] | +3.44 | 0.026 |
| ratio E-A (narrow) | op_precision | -0.0201 | [-0.0577, +0.0175] | -1.48 | 0.212 |
| ratio E-A (narrow) | auc | -0.0024 | [-0.0033, -0.0014] | -6.98 | 0.002 |
| ratio C-D (wide) | op_precision | -0.0265 | [-0.0466, -0.0065] | -3.68 | 0.021 |
| ratio C-D (wide) | auc | -0.0032 | [-0.0041, -0.0023] | -10.07 | 0.001 |
| combined C-A | op_precision | +0.0181 | [-0.0089, +0.0451] | +1.86 | 0.136 |
| combined C-A | auc | -0.0005 | [-0.0015, +0.0004] | -1.66 | 0.173 |
| interaction A-D-E+C | op_precision | -0.0064 | [-0.0331, +0.0203] | -0.67 | 0.540 |
| interaction A-D-E+C | auc | -0.0008 | [-0.0021, +0.0005] | -1.74 | 0.158 |

## D07 reporting axis (partial)

Balanced-test against operational-prior-test, per cell. The real-operational column is a post-deployment measurement (pending) and the old-model row is blocked on iws-10 — its balanced figure currently comes from the GMD draft, a different network (D25) — so neither is filled here.

| cell | scoring | precision | recall | F1 |
|---|---|---|---|---|
| A | balanced | 0.9859 [0.9843, 0.9876] | 0.8000 | 0.8833 |
| A | operational | 0.7870 [0.7666, 0.8074] | 0.8000 | 0.7934 |
| C | balanced | 0.9874 [0.9868, 0.9880] | 0.8002 | 0.8840 |
| C | operational | 0.8051 [0.7975, 0.8127] | 0.8002 | 0.8027 |
| D | balanced | 0.9894 [0.9882, 0.9907] | 0.8007 | 0.8851 |
| D | operational | 0.8316 [0.8149, 0.8483] | 0.8007 | 0.8158 |
| E | balanced | 0.9842 [0.9819, 0.9865] | 0.8005 | 0.8829 |
| E | operational | 0.7669 [0.7406, 0.7932] | 0.8005 | 0.7832 |

## Read

Best cell on op precision\@r0.80 is **D** (0.8316). Variety D-A is +0.0446, CI [+0.0234, +0.0658] — clears zero, variety helps. Combined C-A is +0.0181, CI [-0.0089, +0.0451] — includes zero.

Arm B (S8) is the remaining cross-check on the prior effect. Calibration is a monotone transform of the score, so it cannot move precision at a recall-pinned operating point: it ties Arm A on this metric by construction, and the decision rule's "beats Arm B" clause therefore reduces to "beats Arm A". The lockbox stays sealed (S10). The branch decision and its reasoning belong in FINDINGS.md.
