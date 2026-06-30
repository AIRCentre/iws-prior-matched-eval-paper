# Cross-model false-negative core (iws-13 step 4)

Generated 2026-06-30T12:23:47Z * `scripts/fn_core.jl` * frozen dev split `20260621T120557Z` (865 positives) * a miss is a positive scoring below that (model, seed)'s recall-0.8 threshold. The systematic-miss estimate the operating point (step 6) is set against. Descriptive, not a hypothesis test.

## The funnel (persistent misses, strict to loose)

| axis | families (all five seeds each) | persistent-miss set | n |
|---|---|---|---|
| cross-seed | gem | gem-persistent | 106 |
| cross-architecture | gem, width, attn, attn2 | architecture-systematic | 38 |
| cross-recipe | A, C, D, E | recipe-systematic | 88 |
| all axes | every family | **FN core** | **34** |

gem miss histogram (positives missed in exactly 0..5 of its seeds): 619 / 55 / 30 / 23 / 32 / 106.

## Step-6 feed: forgone recall split across the band (deploy seed 23)

| recall | threshold | forgone | systematic (core) | systematic (gem 5/5) | stochastic |
|---|---|---|---|---|---|
| 0.70 | 0.9906 | 259 | 34 | 106 | 225 |
| 0.75 | 0.9719 | 209 | 34 | 106 | 175 |
| 0.80 | 0.9354 | 173 | 34 | 106 | 139 |
| 0.85 | 0.8025 | 128 | 34 | 94 | 94 |

The operating point (step 6) is chosen so the forgone recall is dominantly stochastic - recoverable on a later reprocessing pass - rather than core (systematic). Counts are set membership, not a percentage assumed to transfer.

## Corroborating prior (not the number)

Deployed `20260602-01` floor: 242 of 6435 adjudicated positives scored below 0.5 (~3.8%), baseline handover sec 6 - deployed 20260602-01, confirmed positives scored below 0.5. corroborating prior, not load-bearing (different model, population and threshold).

## Caveats

The dev positives are the verified-unanimous pool, so the fainter, ambiguous true positives (adjudicated inconclusive) are absent - this core UNDER-states the operational systematic-miss rate, the opposite direction to the FP ceiling's conservatism (critique #4). Seed-persistence is the within-model recoverability proxy and cross-architecture/recipe persistence the between-model one; neither is the production reprocessing mechanism exactly, so 'systematic' is scoped to this model family and this data, not 'permanent'. The cross-architecture and cross-recipe axes are what keep a gem-defined core from being circular (critique #7): a miss shared by models that never saw the same training data is not a gem quirk. Footprint/label provenance as in AH3.
