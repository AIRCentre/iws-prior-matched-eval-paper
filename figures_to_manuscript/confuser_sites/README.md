# confuser_sites — Fig 6

The persistent-confuser evidence figure for paper 2: the sixteen validated slot-025
recurrences that first read as "one spot", clustered by position into four sites. Every
pass is an expert negative; model behaviour shows only on the four dev passes, and the
three at the 152.84°E Antarctic footprint fire hard.

This is the one figure that stays Python/matplotlib rather than Julia/CairoMakie (D61):
a grayscale contact sheet is not a line or scatter plot, and it carries its own pinned
environment quarantined from the shared figure env.

## Bundle

The figure reads only what is committed here, never the full pixel store:

- `chips/<serial>.png` — the sixteen tiles, byte-identical grayscale copies of the
  dataset PNGs.
- `chips_metadata.csv` — one row per scene (split, label, s3 path, centre lon/lat,
  orbit, expert count, acquisition time, dev score), sourced from the dataset reference
  CSVs and the committed cell-D seed-11 dev scores.
- `bundle_meta.json` — the recall-0.80 operating threshold (derived from the dev
  positives, not hand-set) and the per-chip sha256.

The sixteen serials are pinned in `extract_chips.py`. They are the curated cluster from
the integrity thread (`experiments/2026-07_architecture/results/confuser_sites.md`), a
subset of the 1,501 slot-025 scenes in the dataset — the slot alone does not select
them, so the list is the record.

## Rebuilding

`extract_chips.py` rebuilds the bundle and needs the external dataset plus the committed
dev scores; it is not part of the figure's runtime. `confuser_sites.py` renders from the
bundle alone. `test_confuser_sites.py` must pass — it re-derives the clustering, the
per-site structure-correlation stats, the threshold and the chip hashes and checks them
against the published numbers.

    python3 -m venv .venv && . .venv/bin/activate
    pip install -r requirements.txt
    python3 extract_chips.py --dataset <dataset> --scores <D_seed11/scores_dev.csv>
    python3 confuser_sites.py
    python3 test_confuser_sites.py

Structure correlation is the speckle-suppressed 32×32 area-average measure from the
integrity audit (different-site null ~0.00, random same-site median 0.05), so the
per-site numbers are comparable to it.
