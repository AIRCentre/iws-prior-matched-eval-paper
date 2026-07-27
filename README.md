# Prior-matched evaluation of operational Earth-observation classifiers

Code and evaluation artefacts accompanying the paper:

> **Prior-matched evaluation of operational Earth-observation classifiers: a
> three-number reporting method demonstrated on Sentinel-1 internal-wave
> detection.** João Pinelo, João Gonçalves, Arun Shukla, Adriana
> Santos-Ferreira (AIR Centre). Submitted to *Geoscientific Model Development*.
> Preprint: [arXiv:2607.07146](https://arxiv.org/abs/2607.07146).

This repository is a **frozen snapshot** that reproduces the paper's evaluation
instrument and development cycle. It is a citable artefact, not an actively
developed codebase; ongoing work on the Internal Waves Service classifier
continues elsewhere.

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.21626953.svg)](https://doi.org/10.5281/zenodo.21626953)

Archived at Zenodo: [10.5281/zenodo.21626953](https://doi.org/10.5281/zenodo.21626953) (concept DOI, resolves to the latest version).

## What this is

The paper argues that a single balanced-test score misrepresents an operational
classifier once its deployment stream is skewed away from the class balance it
was trained under, and proposes a three-number reporting method — balanced-test,
operational-prior, and real post-deployment performance — read through the
contrast among the three. The instrument is demonstrated on the Internal Waves
Service, which screens the Sentinel-1 Wave-mode archive for internal solitary
waves. This repository holds the model code, the leakage-controlled split
construction, the evaluation harness, the per-experiment generators and tests,
and the figure builders.

## Layout

- `src/` — the shared model and evaluation library: `model.jl` (SAR_CNN),
  `data.jl`, `preprocess.jl`, `train.jl`, `eval.jl`, `metrics.jl`, `losses.jl`,
  `calibrate.jl`, `serialize.jl`.
- `experiments/2026-06_prior-aware-retrain/` — iteration 1: the dataset lever
  (class ratio × negative variety), the frozen split construction, and the
  factorial. Carries its own `PLAN.md`, `TRACKER.md`, `FINDINGS.md`, pinned
  analysis/harness environments, `scripts/`, `manifest/`, and `results/`.
- `experiments/2026-07_architecture/` — iteration 2: the capacity (width) ladder
  and the data-integrity audit.
- `experiments/2026-07_aggregation/` — iteration 3: the aggregation-head lever
  (GeM vs attention), the sealed-lockbox read, the operating-point choice, the
  cross-model false-negative core, and the out-of-time fresh-holdout read.
- `figures_to_manuscript/` — the manuscript figure builders, each with a pinned
  environment and a test asserting the drawn values reproduce from the committed
  artefacts.
- Root `Project.toml` / `Manifest.toml` — the model-contract environment, pinned
  to the deployed platform versions so checkpoints load.

Each experiment directory is self-contained: pre-registration is recorded in the
commit history (the scoring script and its test are committed before any result
is read), and rationale is in each directory's `PLAN.md` / `FINDINGS.md`.

## Reproducibility map

Paper figures and Table 1 are produced from committed artefacts by the builders
below. Figures live under `figures_to_manuscript/`; the underlying reads live in
the experiment directories.

| Paper item | Produced by | Reads from |
|---|---|---|
| Fig. 1 — threshold sweep | `figures_to_manuscript/threshold_sweep_both-models.jl` | committed sweep CSV in `figures_to_manuscript/data/` |
| Fig. 2 — leakage-controlled split | `figures_to_manuscript/split_leakage.jl` | iteration-1 split manifest + negatives map |
| Fig. 3 — banded confuser | `figures_to_manuscript/confuser_sites/` (Python, own env) | committed chip bundle |
| Fig. 4 — development ladder | `figures_to_manuscript/development_ladder.jl` | iteration 1/2/3 ladder results |
| Fig. 5 — lockbox certification | `figures_to_manuscript/lockbox_certification.jl` | `2026-07_aggregation/results/lockbox/`, `.../fresh_holdout/`, `.../operating_point.*` |
| Fig. 6 — systematic FN core | `figures_to_manuscript/fn_core.jl` | `2026-07_aggregation/results/fn_core.json` |
| Table 1, cell (1) incumbent | `2026-07_aggregation/scripts/read_cell1_incumbent.jl` | `.../results/cell1/` |
| Table 1, cell (2) gem | `2026-07_aggregation/scripts/read_lockbox.jl`, `operating_point.jl` | `.../results/lockbox/`, `.../operating_point.*` |

## Environment

Julia 1.10.11 throughout. Each experiment and figure directory carries a pinned
`Project.toml` / `Manifest.toml`; instantiate the relevant one before running its
scripts. The root environment is the model contract (pinned to the deployed
platform versions so trained checkpoints load).

## Data and external services

The Sentinel-1 Wave-mode vignettes are ESA Copernicus products and are not
redistributed here; they are referenced by identifier in the manifests. The
validation database and object store were reachable only from the internal
processing host, so the data-generation scripts are provided as a record of how
the artefacts were produced rather than as a turnkey pipeline for an outside
reader. To run them, provide the connection details through the environment:

- `PGHOST` — the PostgreSQL host (required; scripts fail with a clear message if
  unset).
- `PGPASSWORD` — sourced from your own credential file, as in the scripts.
- `IWS_DATASET` — the local dataset directory, for the confuser-figure scripts
  (or pass `--dataset`).
- `MCLI` — path to the object-store client (defaults to `/usr/local/bin/mcli`).

Reproduction of the paper's reported figures does not require the database: the
frozen split manifests, per-scene score vectors, and results artefacts needed to
regenerate every figure and table are committed here and archived in the
accompanying data deposit.

## Citation

If you use this code, please cite the paper (see the arXiv preprint above; the
GMD reference and the Zenodo DOI will be added on publication).

## Licence

Apache License 2.0. See `LICENSE` and `NOTICE`.

Copyright 2026 Atlantic International Research Centre (AIR Centre).
