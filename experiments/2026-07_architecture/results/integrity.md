# Data integrity — duplication and cross-split leakage

This check began as the Phase-0 tile spot-check (A2) and grew when one Southern-Ocean
site turned up several passes that looked, to the eye, near-identical. Two questions
follow from that, and they are different: are any scenes *byte-identical* duplicates
filed under separate serials (an ingestion fault), and do the *splits leak* — does the
interpolation split (D24) put near-duplicate acquisitions of one site into both training
and evaluation, so the dev and lockbox numbers measure site recognition rather than
generalisation? Both are answered below; both come back clean. Scripts and the figure
are pointed to at the end. Inputs (`dataset_keys`, the coordinate manifest) are webtop-
local working data, not committed.

## Method 1 — exact duplication, by content hash

`scripts/dup_scan.jl`. MinIO returns each object's ETag, which for these single-part
PNGs is the md5 (verified against a scene whose md5 we already held — `bff05f…`, the
2023-07-05 vignette — before trusting the shortcut). The scan lists every object in the
`iws` bucket, takes the hash of each, restricts to the validated dataset's keys, and
groups by hash; any hash carried by two distinct keys is a byte-identical duplicate.

Result: **0 duplicate groups.** All 1,636,037 bucket objects were listed, all 133,610
validated scenes were found (none missing), and no scene is byte-identical to another
under a different serial. No acquisition has been ingested twice. This is the right
exact test because SAR speckle re-randomises on every pass — two genuine acquisitions of
one site are never byte-identical — so a hash collision could only be a duplication, not
a repeating sea.

## Exposure — the coordinate census

`scripts/census.jl`. Clustering the validated scenes into ~6 km sites (robust across
2–11 km), **81% of dev scenes and 80% of lockbox scenes sit at a location that also
appears in training**; 87% of all scenes fall at sites that recur. This is the designed
behaviour of the interpolation split (D24, D16) — known hotspots, new acquisitions
allowed into evaluation — now quantified. On its own it is *exposure*, an upper bound on
leakage: co-location only inflates a metric where the co-located scenes are actually
near-duplicates.

## Method 2 — near-duplication, by sampled structural similarity

`scripts/sim_sample.jl`. Similarity has to be measured on a speckle-suppressed signal:
raw per-pixel correlation was 0.45 on a pair that is 0.98 in structure, because speckle
dominates the pixels. So each vignette is downsampled to a coarse grid (the averaging
removes speckle) and the two are Pearson-correlated. Three groups of 200 pairs: dev–train
and lockbox–train at the same site, and a control of different-site pairs (the null for
unrelated SAR vignettes). The near-duplicate threshold is read from the control rather
than assumed.

Result: **same-site cross-split similarity sits at the null.** Median 0.06 (dev–train)
and 0.05 (lockbox–train) against 0.00 for the control; **0 of 400 same-site pairs reach
0.5, let alone 0.8.** The time-gap breakdown is the clincher — even at ≤16 days, the
12-day-repeat regime where the outlier site sat at 0.98, the median is 0.04–0.05 with no
short-gap spike. Two acquisitions of the same patch of ocean are, as a rule,
structurally uncorrelated; the surface has moved on, and only speckle-free large-scale
structure could carry over, which for almost all sites is negligible. With 0/400 at
≥0.8, the 95% upper bound on the near-duplicate rate is under ~1%.

## Verdict and consequences

**80% exposure, ~0% leakage.** The interpolation split does not inflate the dev or
lockbox reads through recognition; iteration-1's precision and the reserved lockbox read
measure generalisation, not memorised sites. This pre-empts the obvious reviewer
objection to a hotspot-centric interpolation split.

The Southern-Ocean site that prompted the check is a genuine outlier, not the rule:
persistent-forcing sites do exist (the same-site tail reaches 0.64, well above the null),
but they are rare and even they fall short of near-duplicate in 200 draws. Two
consequences. The extrapolation read (held-out whole sites) is still scientifically
cleaner but is no longer validity-critical — the interpolation numbers are not leaking,
so it does not gate the paper's credibility. And the recurring-confuser story for A4
stands but sharpens: confuser *sites* recur (the false-positive core clusters spatially),
yet the individual acquisitions there are not duplicates — so a false positive at a
confuser site in dev is the model failing again on that feature-type, not regurgitating a
memorised training image.

## Scope

The near-duplicate result is a sampling estimate (200 pairs per group), not exhaustive;
the bound is on the *rate*, which is what matters here. An exhaustive per-eval-scene
maximum-similarity pass, and a targeted pass on the false-positive core, remain available
if the rate ever needs pinning beyond an upper bound. The structural metric is a coarse-
grid Pearson correlation; it is calibrated against the different-site control rather than
an absolute scale.

## Pointers

- `scripts/dup_scan.jl` — exact-duplicate scan (bucket ETag/md5).
- `scripts/census.jl` — coordinate exposure census.
- `scripts/sim_sample.jl` — near-duplicate sampling against a control null.
- `scripts/integrity_fig.jl` — the distribution figure generator.
- `results/figures/integrity_similarity.{png,pdf}` — the three-group distribution and
  the similarity-vs-time-gap panels.
- `results/sim_results.csv` — the sampled similarities (small; the figure's input).
