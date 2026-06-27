# Aggregation-head ladder (AH2)

Generated 2026-06-27T04:51:08Z * dev split, operational prior * baseline = iteration-2 width m=2 (D39/D42) * manifest pin `20260621T120557Z`. Five seeds; CIs are 95% one-sample t (df 4). Promotion margin 0.02 (seed-paired 95% CI half-width, power_check).

## Per-model precision band (mean)

| model | p@0.70 | p@0.75 | p@0.80 (95% CI) | p@0.85 | AUC | AP |
|---|---|---|---|---|---|---|
| width | 0.9253 | 0.9012 | 0.8676 [0.8513, 0.8840] | 0.8133 | 0.9905 | 0.9106 |
| attn2 | 0.8552 | 0.8230 | 0.7721 [0.7305, 0.8137] | 0.6848 | 0.9623 | 0.8275 |
| gem | 0.9560 | 0.9419 | 0.9236 [0.9173, 0.9300] | 0.8980 | 0.9936 | 0.9405 |
| attn | 0.8543 | 0.8213 | 0.7770 [0.7592, 0.7947] | 0.6887 | 0.9652 | 0.8314 |

## Seed-paired contrasts vs width (precision @ recall 0.80)

| head | delta mean | 95% CI | verdict |
|---|---|---|---|
| attn2 | -0.0955 | [-0.1494, -0.0417] | no_lift |
| gem | +0.0560 | [+0.0408, +0.0712] | promote |
| attn | -0.0907 | [-0.1237, -0.0577] | no_lift |

## Within-ladder marginal (precision @ recall 0.80)

| pair | delta mean | 95% CI | verdict |
|---|---|---|---|
| attn2 - attn | -0.0049 | [-0.0320, +0.0223] | tie |

## Read

Clears the margin: gem. Strongest is **gem** (delta +0.0560 vs width). The aggregation mechanism lifts precision at the recall floor over width's global-average pool - the metric that carries the decision; AUC and AP concur but do not decide it. The single lockbox read (D32/AH4) lands on the strongest model, consent-gated.

## Caveat

Dev negatives are the verified pool, not a live-stream sample (PLAN critique #4): the score distributions and PR/ROC curves describe the validator-burden population, not the operational error mix. The confuser-negative read (AH3) is the targeted follow-up on the banded look-alikes the mechanism is meant to suppress.
