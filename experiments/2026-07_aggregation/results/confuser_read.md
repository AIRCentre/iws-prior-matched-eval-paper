# Confuser-negative read (AH3)

Generated 2026-06-29T08:47:36Z * gem (this iteration) vs width m=2 baseline (D39) * frozen set `confuser_set_20260621T120557Z.csv` * dev, each model at its own per-seed recall-0.80 operating point. Descriptive (where the gain lands), not a hypothesis test.

## Demonstrated footprints (152.84E firing confuser, 153.07E control)

| site | serial | in core | width mean | width fires | gem mean | gem fires |
|---|---|---|---|---|---|---|
| 152.84E | 321996 | true | 0.9924 | 5/5 | 0.9375 | 4/5 |
| 152.84E | 1380174 | true | 0.9989 | 5/5 | 0.9825 | 5/5 |
| 152.84E | 1489100 | true | 0.9979 | 5/5 | 0.8484 | 4/5 |
| 153.07E | 811653 | false | 0.5454 | 0/5 | 0.0138 | 0/5 |

## Irreducible core (40 scenes)

- Persistent (fires all five seeds): width 30/40, gem 12/40.
- gem clears 20 of width's persistent core; gem's residual persistent core is 12.
- Mean scenes fired per seed: width 35.8, gem 21.2.

## Caveats

Dev negatives are the verified pool, not a live-stream sample (critique #4); the footprint sites carry single-expert labels (confuser_sites.md). The core read is interpretability, not a gate: the core is defined from the factorial cells' errors, so gem clearing it partly restates gem's overall precision gain (critique #7). gem's residual persistent core is the input to the precision-ceiling read.
