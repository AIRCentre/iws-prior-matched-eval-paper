#!/usr/bin/env python3
# confuser_fig.py — build the persistent-confuser evidence PDF.
#
# The sixteen scenes below are the validated dataset's occurrences of Sentinel-1 WV
# vignette slot 025 that first surfaced as an apparent "same spot" cluster. Slot 025
# recurs per datatake, not per place, so the sixteen actually fall at four locations;
# we recover those by distance-clustering the centre coordinates rather than trusting
# the slot. Structure similarity uses the same speckle-suppressed 32x32 area-average
# correlation as scripts/sim_sample.jl, so the numbers here are comparable to the
# integrity audit (different-site null ~0.00, random same-site median 0.05).
#
# Only four of the sixteen sit in the dev split, so model behaviour is observable on
# those four alone; their D-seed11 dev scores are recorded below. The rest are train or
# lockbox and carry no dev score.
#
# Reads the local dataset copy (pixels + reference CSVs); writes a multi-page PDF.

import argparse, csv, math, os, re
import numpy as np
from PIL import Image
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt

SERIALS = [321996, 322092, 412363, 888194, 1380174, 1380018, 1489100, 297514,
           297622, 1001300, 1117351, 1231061, 1459390, 358216, 702101, 811653]
DEV_SCORES = {321996: 0.9993, 811653: 0.6377, 1380174: 1.0, 1489100: 1.0}
THR = 0.934879  # D-seed11 operating threshold at recall 0.80

DEF_DATASET = "/Users/jpinelo/Documents/claude/iws-classifier/data/dataset_20260621T120557Z"
DEF_OUT = ("/Users/jpinelo/Documents/claude/iws-classifier/scratch/experiments/"
           "2026-07_architecture/results/confuser_sites.pdf")

def load_meta(dataset):
    ref = os.path.join(dataset, "reference")
    keys_csv = next(f for f in os.listdir(ref) if f.startswith("dataset_keys"))
    mani_csv = next(f for f in os.listdir(ref) if f.startswith("dataset_manifest"))
    want = set(SERIALS)
    keys = {}
    with open(os.path.join(ref, keys_csv)) as f:
        for r in csv.DictReader(f):
            s = int(r["serial_id"])
            if s in want:
                keys[s] = dict(split=r["split"], s3=r["s3_file"], label=int(r["label"]))
    mani = {}
    with open(os.path.join(ref, mani_csv)) as f:
        for r in csv.DictReader(f):
            s = int(r["serial_id"])
            if s in want:
                mani[s] = dict(lon=float(r["centre_lon"]), lat=float(r["centre_lat"]),
                               orbit=r["orbit"], nexp=r["n_experts"])
    missing = want - set(keys)
    if missing:
        raise SystemExit(f"missing {len(missing)} serials in keys: {sorted(missing)}")
    return keys, mani

def tile(dataset, s3):
    return np.asarray(Image.open(os.path.join(dataset, "pixels", s3)).convert("L"), float)

def fingerprint(arr):
    # 32x32 area average — averaging suppresses the per-acquisition speckle so what is
    # left is the large-scale surface structure
    return arr[:512, :512].reshape(32, 16, 32, 16).mean(axis=(1, 3)).ravel()

def corr(x, y):
    x = x - x.mean(); y = y - y.mean()
    return float((x @ y) / np.sqrt((x @ x) * (y @ y)))

def site_stats(fps):
    if len(fps) < 2:
        return float("nan"), float("nan")
    cs = [corr(fps[i], fps[j]) for i in range(len(fps)) for j in range(i + 1, len(fps))]
    return sum(cs) / len(cs), max(cs)

def km(lo1, la1, lo2, la2):
    return math.hypot((la2 - la1) * 111.32,
                      (lo2 - lo1) * 111.32 * math.cos(math.radians((la1 + la2) / 2)))

def cluster(serials, mani, radius_km=10.0):
    out = []
    for s in serials:
        lo, la = mani[s]["lon"], mani[s]["lat"]
        for c in out:
            if km(c["lon"], c["lat"], lo, la) <= radius_km:
                c["ss"].append(s); n = len(c["ss"])
                c["lon"] = (c["lon"] * (n - 1) + lo) / n
                c["lat"] = (c["lat"] * (n - 1) + la) / n
                break
        else:
            out.append(dict(lon=lo, lat=la, ss=[s]))
    out.sort(key=lambda c: -len(c["ss"]))
    return out

def region(lat, lon):
    if lat < -60: return "Antarctic coast"
    if -40 < lat < -30 and 0 < lon < 15: return "South Atlantic"
    if 25 < lat < 35: return "North Pacific"
    return "other"

date_of = lambda s3: re.search(r"-(\d{8})t", os.path.basename(s3)).group(1)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DEF_DATASET)
    ap.add_argument("--out", default=DEF_OUT)
    a = ap.parse_args()

    keys, mani = load_meta(a.dataset)
    order = sorted(SERIALS, key=lambda s: date_of(keys[s]["s3"]))
    clusters = cluster(order, mani)
    fps = {s: fingerprint(tile(a.dataset, keys[s]["s3"])) for s in SERIALS}

    with PdfPages(a.out) as pdf:
        fig = plt.figure(figsize=(11, 8.5))
        fig.text(0.5, 0.95, "Persistent confuser sites — the slot-025 recurrence",
                 ha="center", fontsize=15, weight="bold")
        L = ["The orbit+slot match that first looked like '16 scenes of one spot' is in fact FOUR distinct",
             "locations (vignette slot 025 recurs per datatake, not per place). Clustered by position (10 km):", ""]
        for c in clusters:
            mp, mx = site_stats([fps[s] for s in c["ss"]])
            ndev = sum(1 for s in c["ss"] if keys[s]["split"] == "dev")
            L.append(f"  {region(c['lat'], c['lon']):16s}  n={len(c['ss'])} ({ndev} in dev)  "
                     f"centre ({c['lon']:.2f}, {c['lat']:.2f})  all label=0  struct corr mean {mp:.2f}/max {mx:.2f}")
        L += ["", "Structure correlation is the speckle-suppressed 32x32 measure from the integrity audit, where the",
              "random different-site null is ~0.00 and the random same-site median is 0.05. These sites sit far",
              "above that: the two Antarctic footprints are strongly persistent (max ~1.0 at the 12-day orbit",
              "repeat), the North Pacific moderately, the South Atlantic weakly.", "",
              "Every pass at every site is an expert NEGATIVE. Model behaviour is visible only on dev passes:",
              "the three at the 152.84E Antarctic site all fire at >=0.999 — a demonstrated persistent firing",
              "confuser. The lone dev pass at 153.07E scores 0.64 (below the 0.935 threshold); the Pacific and",
              "Atlantic sites have no dev pass. So firing is demonstrated at the first Antarctic footprint, while",
              "the others establish that the banded look-alike structure itself recurs across the globe.", "",
              "These are persistent geophysical look-alikes — banded surface signatures, sea-ice at high latitude —",
              "NOT duplicates (integrity audit: 0 byte-identical scenes, ~0 cross-split leakage). The 152.84E case",
              "names the confuser class for A4 to design against. They are a thin recurring tail; how representative",
              "they are of the FP core is for the pending cross-seed map to settle, not this note."]
        fig.text(0.07, 0.86, "\n".join(L), ha="left", va="top", fontsize=9.5, family="monospace")
        pdf.savefig(fig); plt.close(fig)

        for c in clusters:
            ss = sorted(c["ss"], key=lambda s: date_of(keys[s]["s3"]))
            n = len(ss); mp, mx = site_stats([fps[s] for s in ss])
            ncol = min(n, 3); nrow = math.ceil(n / ncol)
            fig = plt.figure(figsize=(11, 8.5))
            fig.suptitle(f"{region(c['lat'], c['lon'])}  —  ({c['lon']:.2f}, {c['lat']:.2f})  —  "
                         f"{n} passes, all expert-negative  —  within-site corr mean {mp:.2f} / max {mx:.2f}",
                         fontsize=11, weight="bold", y=0.98)
            gs = fig.add_gridspec(nrow, ncol, hspace=0.55, wspace=0.15,
                                  top=0.90, bottom=0.05, left=0.05, right=0.95)
            for i, s in enumerate(ss):
                ax = fig.add_subplot(gs[i // ncol, i % ncol])
                ax.imshow(tile(a.dataset, keys[s]["s3"]), cmap="gray")
                ax.set_xticks([]); ax.set_yticks([])
                d = date_of(keys[s]["s3"]); m = mani[s]
                if s in DEV_SCORES:
                    v = DEV_SCORES[s]; sc = f"{v:.3f}{' fires+' if v >= THR else ''}"
                else:
                    sc = "— (not in dev)"
                ax.text(0, -0.04,
                        f"{d[:4]}-{d[4:6]}-{d[6:]}  orbit {m['orbit']}\n"
                        f"lat {m['lat']:.3f}  lon {m['lon']:.3f}\n"
                        f"experts {m['nexp']}  label 0  {keys[s]['split']}\n"
                        f"model score {sc}",
                        transform=ax.transAxes, va="top", ha="left", fontsize=7.5, family="monospace")
            pdf.savefig(fig); plt.close(fig)

    print("wrote", a.out)

if __name__ == "__main__":
    main()
