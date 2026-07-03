#!/usr/bin/env python3
# confuser_sites.py — the persistent-confuser evidence figure (paper 2, Fig 6).
#
# Reads only the committed bundle beside this script (chips/, chips_metadata.csv,
# bundle_meta.json) — no dataset, no pixel store. The sixteen slot-025 scenes fall at
# four locations once clustered by position; each is an expert negative. Model
# behaviour is visible only on the four dev passes, and it splits: the three at the
# 152.84E Antarctic footprint fire hard, the rest are train or lockbox. Structure
# similarity is the speckle-suppressed 32x32 area-average correlation from the
# integrity audit, so the per-site numbers are comparable to it.
#
# Narrative and caveats live in the manuscript caption (CAPTIONS.md), not on the image.

import argparse, csv, json, math, os
import numpy as np
from PIL import Image
import matplotlib as mpl
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))

OKABE = dict(vermillion="#D55E00", blue="#0072B2", green="#009E73", grey="#666666")


def load_bundle(bundle):
    with open(os.path.join(bundle, "bundle_meta.json")) as f:
        meta = json.load(f)
    rows = {}
    with open(os.path.join(bundle, "chips_metadata.csv")) as f:
        for r in csv.DictReader(f):
            s = int(r["serial_id"])
            r["serial_id"] = s
            r["lon"] = float(r["centre_lon"]); r["lat"] = float(r["centre_lat"])
            r["dev_score"] = float(r["dev_score"]) if r["dev_score"] != "" else None
            rows[s] = r
    return meta, rows


def tile(bundle, serial):
    return np.asarray(Image.open(os.path.join(bundle, "chips", f"{serial}.png")).convert("L"), float)


def fingerprint(arr):
    # 32x32 area average over the top-left 512x512 — averaging kills the per-acquisition
    # speckle so what is left is the large-scale surface structure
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


def cluster(serials, rows, radius_km=10.0):
    out = []
    for s in serials:
        lo, la = rows[s]["lon"], rows[s]["lat"]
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
    if lat < -60:
        return "Antarctic coast"
    if -40 < lat < -30 and 0 < lon < 15:
        return "South Atlantic"
    if 25 < lat < 35:
        return "North Pacific"
    return "other"


def fmt_lon(lon):
    return f"{abs(lon):.2f}\u00b0{'E' if lon >= 0 else 'W'}"


def fmt_lat(lat):
    return f"{abs(lat):.2f}\u00b0{'N' if lat >= 0 else 'S'}"


def theme():
    mpl.rcParams.update({
        "font.size": 8, "axes.titlesize": 9, "axes.labelsize": 7,
        "figure.dpi": 110, "savefig.dpi": 300,
    })


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=HERE)
    ap.add_argument("--outdir", default=HERE)
    a = ap.parse_args()

    meta, rows = load_bundle(a.bundle)
    thr = meta["threshold_recall080"]
    order = sorted(rows, key=lambda s: rows[s]["start_time_utc"])
    clusters = cluster(order, rows)
    fps = {s: fingerprint(tile(a.bundle, s)) for s in rows}
    ncol = 4
    site_rows = [math.ceil(len(c["ss"]) / ncol) for c in clusters]

    theme()
    # one thin header band per site, then that site's chips wrapped at ncol.
    # ratios drive a portrait page: chip rows count 1, headers about 0.6.
    hband = 0.45
    ratios = []
    for sr in site_rows:
        ratios.append(hband)
        ratios.extend([1.0] * sr)
    fig_w = 7.5
    fig_h = sum(ratios) * 1.60  # portrait, chips filling the column width
    fig = plt.figure(figsize=(fig_w, fig_h))
    gs = fig.add_gridspec(len(ratios), ncol, height_ratios=ratios,
                          hspace=0.30, wspace=0.06,
                          left=0.045, right=0.985, top=0.99, bottom=0.008)

    row = 0
    for idx, c in enumerate(clusters):
        ss = sorted(c["ss"], key=lambda s: rows[s]["start_time_utc"])
        mp, mx = site_stats([fps[s] for s in ss])
        ndev = sum(1 for s in ss if rows[s]["split"] == "dev")
        hax = fig.add_subplot(gs[row, :]); hax.axis("off")
        hax.text(0.0, 0.5,
                 f"{region(c['lat'], c['lon'])} \u2014 {fmt_lon(c['lon'])}, {fmt_lat(c['lat'])}\n"
                 f"{len(ss)} passes, all expert-negative ({ndev} in dev)"
                 f"   \u00b7   structure corr mean {mp:.2f} / max {mx:.2f}",
                 transform=hax.transAxes, va="center", ha="left",
                 fontsize=9, fontweight="bold", linespacing=1.3)
        row += 1
        for i, s in enumerate(ss):
            r = rows[s]
            ax = fig.add_subplot(gs[row + i // ncol, i % ncol])
            ax.set_xticks([]); ax.set_yticks([])
            ax.imshow(tile(a.bundle, s), cmap="gray")
            date = r["start_time_utc"][:10]
            if r["dev_score"] is not None:
                fires = r["dev_score"] >= thr
                edge = OKABE["vermillion"] if fires else OKABE["blue"]
                tag = f"dev {r['dev_score']:.3f}" + ("  fires" if fires else "")
                lc = edge
            else:
                edge, lc, tag = OKABE["grey"], "black", r["split"]
            for sp in ax.spines.values():
                sp.set_edgecolor(edge); sp.set_linewidth(1.6)
            ax.set_xlabel(f"{date}\n{tag}", fontsize=7, color=lc,
                          fontfamily="monospace", labelpad=2)
        row += site_rows[idx]

    os.makedirs(a.outdir, exist_ok=True)
    pdf = os.path.join(a.outdir, "confuser_sites.pdf")
    png = os.path.join(a.outdir, "confuser_sites.png")
    fig.savefig(pdf)
    fig.savefig(png)
    plt.close(fig)
    print("wrote", pdf, "and", png)


if __name__ == "__main__":
    main()
