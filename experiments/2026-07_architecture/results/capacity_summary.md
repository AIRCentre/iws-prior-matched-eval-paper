# Capacity ladder (A5b)

Generated 2026-06-26T17:18:53Z · dev split, operational prior · anchor = iteration-1 cell D (D38) · manifest pin `20260621T120557Z`. Five seeds; CIs are 95% one-sample t (df 4). Margin 0.02 (seed-paired 95% CI half-width, power_check). Draft net (reference, D41): 283329 params.

## Per-model precision band (mean)

| model | params | p@0.70 | p@0.75 | p@0.80 (95% CI) | p@0.85 | AUC |
|---|---|---|---|---|---|---|
| anchor | 34465 | 0.9022 | 0.8739 | 0.8316 [0.8149, 0.8483] | 0.7663 | 0.9878 |
| width | 131329 | 0.9253 | 0.9012 | 0.8676 [0.8513, 0.8840] | 0.8133 | 0.9905 |
| width3 | 290657 | 0.9293 | 0.9055 | 0.8618 [0.8481, 0.8755] | 0.7980 | 0.9900 |
| width4 | 512449 | 0.9282 | 0.9066 | 0.8675 [0.8515, 0.8835] | 0.8133 | 0.9903 |

## Promotion contrasts vs anchor (precision @ recall 0.80)

| rung | Δ mean | 95% CI | verdict |
|---|---|---|---|
| width | +0.0360 | [+0.0256, +0.0464] | promote |
| width3 | +0.0302 | [+0.0071, +0.0532] | promote |
| width4 | +0.0359 | [+0.0123, +0.0595] | promote |

## Marginal contrasts, rung vs predecessor (the diminishing-returns read)

| step | Δ mean | 95% CI | verdict |
|---|---|---|---|
| anchor → width | +0.0360 | [+0.0256, +0.0464] | promote |
| width → width3 | -0.0058 | [-0.0218, +0.0101] | tie |
| width3 → width4 | +0.0057 | [-0.0138, +0.0252] | tie |

## Read

Clears the anchor margin: width, width3, width4. Strongest **width** (Δ +0.0360 vs anchor).

Knee at **width3**: the first step whose marginal gain does not clear the margin. The rule — one rung past the knee confirms the flattening, then stop. The promoted model is the strongest rung that cleared the anchor margin, not necessarily the largest.

Trigger 2 of the stopping rule (overfitting onset, the train–dev gap) is read separately from the checkpoint train-subsample rescore, not from this dev-only summary.
