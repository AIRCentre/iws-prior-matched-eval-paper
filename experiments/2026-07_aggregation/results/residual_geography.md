# Residual-core geography (AH3 follow-on)

Generated 2026-06-29T09:33:45Z * gem's residual-12 (still fired all five seeds) vs the 20 gem cleared, off `confuser_read.json`. Clustering = mean nearest-neighbour great-circle distance vs 2000 same-size draws from the dev negatives (MersenneTwister 11); polar = |lat| > 60deg. Interpretability and the ceiling input, not a statistic: small-n, doubly conditioned (gem's all-five cut on a 40-set already conditioned on the factorial errors).

| set | n | mean-NN km | null km | NN p | polar | polar p |
|---|---|---|---|---|---|---|
| residual | 12 | 1965.6 | 2838.5 | 0.045 | 0.08 | 0.577 |
| cleared | 20 | 1047.5 | 2091.9 | 0.000 | 0.10 | 0.421 |

## Residual leave-one-out (single-point leverage)

- Full mean-NN 1965.6 km; leave-one-out range [1399.2, 2477.8] km.
- Most influential scene 1380174; dropping it gives mean-NN 1399.2 km over the remaining 11, null p=0.001.

## 152.84E anchors

- residual: 1380174
- cleared: 321996, 1489100
