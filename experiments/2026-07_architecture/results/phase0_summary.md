# Phase 0 — set-level re-derivation (A2)

Source iteration-1 `results/runs` · manifest pin `20260621T120557Z` · harness `c207b28` · dev split, recall 0.80, each run's own recorded threshold.

Integrity: 20/20 runs reproduce metrics.csv confusion exactly; max |FP| wobble 0, max |FN| wobble 0 (6-dp rounding).

## Irreducible core

- FP wrong in every cell at every seed: **40**
- Mean per-seed 4-cell core: 90.2
- Mean |FP| per cell: A 187.6, C 167.6, D 140.4, E 211.0

## Variety-attributable FP (seed-paired)

- A∖D (balanced, variety fixes): [76.0, 57.0, 49.0, 70.0, 85.0]; reverse D∖A: [13.0, 20.0, 26.0, 24.0, 18.0]
- E∖C (operational, variety fixes): [72.0, 61.0, 97.0, 59.0, 96.0]; reverse C∖E: [38.0, 35.0, 39.0, 33.0, 23.0]

## Ratio-pair monotone check (seed-paired)

- FP Jaccard A vs E: [0.468, 0.504, 0.508, 0.511, 0.492]; D vs C: [0.578, 0.551, 0.592, 0.521, 0.562]
- Median score shift E-A (pos / neg): -0.004/-0.004, -0.007/-0.004, -0.006/-0.002, -0.003/-0.001, -0.003/-0.002
- Median score shift C-D (pos / neg): -0.069/-0.005, -0.074/-0.007, -0.055/-0.004, -0.062/-0.004, -0.077/-0.004

## Seed-stability (mean pairwise Jaccard of FP sets)

- A 0.401, C 0.575, D 0.544, E 0.419
