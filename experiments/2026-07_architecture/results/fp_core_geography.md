# FP-core geography (A4 input)

Irreducible core = the **40** dev negatives false-positive in every cell at every seed at recall 0.80 (all 20 runs; FP-reproduction wobble 0). Base for every comparison is the 16435 dev negatives. Monte-Carlo null: 2000 same-size draws without replacement from the dev negatives (MersenneTwister 11).

## Polar concentration (|lat| > 60°)

- Core 0.075 vs negative base 0.07; null P(≥ core) = 0.532.

## Clustering (mean nearest-neighbour great-circle distance)

- Core 637.5 km vs null mean 1398.1 km; null P(≤ core) = 0.0.

## 152.84°E confuser scenes in the cross-seed core?

- serial 321996: in core
- serial 1380174: in core
- serial 1489100: in core

## Latitude enrichment (core share / negative share)

- [-90, -75): core 0, neg 0, enrichment —
- [-75, -60): core 3, neg 1141, enrichment 1.08
- [-60, -45): core 0, neg 944, enrichment 0.0
- [-45, -30): core 2, neg 3224, enrichment 0.25
- [-30, -15): core 3, neg 3446, enrichment 0.36
- [-15, 0): core 18, neg 3067, enrichment 2.41
- [0, 15): core 13, neg 2250, enrichment 2.37
- [15, 30): core 1, neg 1308, enrichment 0.31
- [30, 45): core 0, neg 812, enrichment 0.0
- [45, 60): core 0, neg 239, enrichment 0.0
- [60, 75): core 0, neg 4, enrichment 0.0
- [75, 90): core 0, neg 0, enrichment —
