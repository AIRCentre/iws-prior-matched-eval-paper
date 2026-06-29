# Precision-ceiling read (AH3b)

Generated 2026-06-29T11:00:22Z * gem dev scores off disk * frozen set `confuser_set_20260621T120557Z.csv` (residual core from `confuser_read.json`). For each floor S the ceiling is the dev PR curve re-swept on (all positives + S), i.e. every negative outside S assumed perfectly rejected. Floors run strict to loose; the last row recovers gem's actual curve. Bound, not verdict.

## Ceiling spectrum (mean over five seeds)

| floor | n | ceiling P@recall-0.80 | ceiling max F1 | recall at max F1 | F1 >= 0.95 reachable |
|---|---|---|---|---|---|
| core12 (factorial + 5/5) | 12 | 0.986 | 0.993 | 1.000 | yes (all seeds) |
| fires >=5/5 | 25 | 0.972 | 0.986 | 1.000 | yes (all seeds) |
| fires >=4/5 | 35 | 0.961 | 0.980 | 1.000 | yes (all seeds) |
| fires >=3/5 | 51 | 0.945 | 0.971 | 1.000 | yes (all seeds) |
| fires >=2/5 | 70 | 0.933 | 0.961 | 1.000 | yes (all seeds) |
| fires >=1/5 | 107 | 0.924 | 0.942 | 1.000 | no |
| all negatives (gem actual) | 16435 | 0.924 | 0.878 | 0.873 | no |

## False-positive mass structure

- FP per seed at recall 0.80: mean 57.6, range 51-62.
- Negatives firing in exactly 0/1/2/3/4/5 seeds: 16328 / 37 / 19 / 16 / 10 / 25.

The split between the systematic tail (fires in most or all seeds - the same hard class the lever already worked on) and the seed-variable mass (fires in one or two seeds) is what says whether the headroom between the strict-floor ceiling and gem's actual curve is a stable target a further lever could take, or run-to-run noise no architecture removes systematically.

## Caveats

Dev negatives are the verified pool, not a live-stream sample (critique #4), so this ceiling runs conservative - the operational ceiling is at least this high. The 40-core is defined from the factorial cells' errors, so the strict floors are interpretability, not a promotion gate (critique #7); footprint labels are single-expert. A ceiling above F1 0.95 means the destination is reachable in principle on this data and architecture if the reducible FP mass is removed - it does not say a cheap lever exists to remove it.
