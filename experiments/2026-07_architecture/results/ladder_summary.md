# Architecture ladder (A5)

Generated 2026-06-26T07:15:24Z · dev split, operational prior · anchor = iteration-1 cell D (D38) · manifest pin `20260621T120557Z`. Five seeds; CIs are 95% one-sample t (df 4). Promotion margin 0.02 (seed-paired 95% CI half-width, power_check).

## Per-model precision band (mean)

| model | p@0.70 | p@0.75 | p@0.80 (95% CI) | p@0.85 | AUC |
|---|---|---|---|---|---|
| anchor | 0.9022 | 0.8739 | 0.8316 [0.8149, 0.8483] | 0.7663 | 0.9878 |
| dilated | 0.8921 | 0.8596 | 0.8105 [0.7979, 0.8231] | 0.7337 | 0.9873 |
| width | 0.9253 | 0.9012 | 0.8676 [0.8513, 0.8840] | 0.8133 | 0.9905 |
| stride1 | 0.8806 | 0.8470 | 0.7968 [0.7801, 0.8135] | 0.7157 | 0.9861 |

## Seed-paired contrasts vs anchor (precision @ recall 0.80)

| rung | Δ mean | 95% CI | verdict |
|---|---|---|---|
| dilated | -0.0211 | [-0.0490, +0.0067] | tie |
| width | +0.0360 | [+0.0256, +0.0464] | promote |
| stride1 | -0.0348 | [-0.0625, -0.0072] | no_lift |

## Read

Clears the margin: width. Strongest is **width** (Δ +0.0360). A rung beats the anchor, so the conditional capacity escalation does not fire. The other rungs are not contenders at the operating point: dilated (Δ -0.0211, tie); stride1 (Δ -0.0348, no_lift).
