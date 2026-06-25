# Persistent confuser sites — recurring negative look-alikes

This is the error-analysis finding that fell out of the integrity scare, kept separate
from `integrity.md`: that note answered "are these duplicates / does the split leak?"
(no, and no). This one answers the question the scare actually raised — *why does the
model keep firing on these scenes?* — and names the failure mode for A4 to design against.

## What it is

Following the slot-025 thread to its end: the orbit+slot match that first read as "16
scenes of one spot" is four distinct locations (slot 025 recurs per datatake, not per
place — the earlier orbit+slot grouping was wrong). Clustered by position they are two
Antarctic-coast footprints ~15 km apart, one North Pacific site and one South Atlantic
site. Every pass at every one of the sixteen scenes is an expert **negative**. Model
behaviour is observable only on the four dev passes, and it splits: the three at the
152.84°E Antarctic site all fire at ≥0.999, well over the 0.935 threshold — a demonstrated
persistent firing confuser — while the single dev pass at the 153.07°E site scores 0.64
(below threshold) and the Pacific and Atlantic sites have no dev pass at all. So the firing
is demonstrated at the first Antarctic footprint; the other sites establish that the banded
look-alike structure recurs, not that the model fires on each.

The Antarctic footprints are strongly self-similar across passes — speckle-suppressed
32×32 structure correlation (the integrity-audit measure) of mean 0.81 / max 0.99 at the
153.07°E site and mean 0.61 / max 0.98 at the 152.84°E site, against a different-site
null of ~0.00 and a random same-site median of 0.05. The max ~0.99 is the 12-day orbit
repeat, where the surface forcing has barely evolved. (The integrity audit's random
200-pair sample topped out at 0.64 with nothing above 0.8; these targeted sites read
higher precisely because they are the extreme tail a random draw is unlikely to land on —
the two are consistent, not in tension.) The North Pacific site is
moderately persistent (0.42 / 0.46), the South Atlantic weakly so (0.24 / 0.60). So
these are not random co-locations: they are places where a banded, quasi-periodic surface
signature recurs, and that signature reads to the extractor as an internal-wave packet.

## Why it matters

The negatives here are genuine — but worth one honest caveat: these particular scenes
carry `n_experts = 1`, so the label rests on a single annotator rather than the
multi-expert agreement D17 leans on elsewhere. Taking the labels at face value, at the 152.84°E site the
model is being fooled by real geophysics, not by mislabelling: persistent banded surface
texture (high-latitude sea-ice and wind-banding signatures are the obvious candidates)
that mimics the along-crest periodicity of an ISW packet. That is a feature-extractor
discrimination limit — exactly the lever iteration-2 is pulling — not a data or protocol
problem.

These sites are a *thin, persistent tail* of the false-positive population, not its bulk —
a handful of recurring locations against the ~130 false positives a single D run carries.
They recur, which makes them visible and nameable. How representative they are of the
broader core is not settled here: a single-seed look suggested the core is not predominantly
polar, but that is preliminary, and the cross-seed FP-geography map (the next A4 input) is
what will characterise the core proper. Now done (`results/fp_core_geography.md`): the cross-seed core is 40 scenes, not polar (null p ≈ 0.53) but strongly clustered, and these three sites — though in the core — are a minor, non-representative part of it. The value of this finding for A4 is the named target: a
discriminator that has to separate true ISW packets from co-located, visually similar
banded surface signatures — explicitly including the high-latitude class shown here.

## Evidence

`results/confuser_sites.pdf` — a summary page plus one page per site, each pass shown with
its date, orbit, centre coordinate, expert count, label, split and (where in dev) the
model score, and the per-site structure-correlation statistics.

## Scope

Sixteen scenes from one vignette slot's recurrences, not an exhaustive confuser census —
a targeted pass over the cross-seed FP core would generalise it. Single-expert labels at
these sites (above). The structure metric is calibrated to the integrity-audit control,
not an absolute scale.
