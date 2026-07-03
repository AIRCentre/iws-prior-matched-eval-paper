#!/usr/bin/env python3
# test_confuser_sites.py — the bundle reproduces the published confuser evidence.
#
# Run from the bundle dir (or pass --bundle). Asserts against the numbers recorded in
# 2026-07_architecture/results/confuser_sites.md, so a corrupted or re-encoded chip,
# a wrong serial, or a drifted threshold fails loudly rather than silently.

import argparse, hashlib, json, os, sys
import confuser_sites as cs

# per-site structure correlation (mean, max), keyed by rounded centre (lon, lat)
EXPECTED_SITES = {
    (153.07, -68.37): (0.81, 0.99),
    (152.84, -68.50): (0.61, 0.98),
    (5.51, -35.84): (0.24, 0.60),
    (-169.69, 30.64): (0.42, 0.46),
}
EXPECTED_COUNTS = {(153.07, -68.37): 6, (152.84, -68.50): 4,
                   (5.51, -35.84): 3, (-169.69, 30.64): 3}
EXPECTED_THR = 0.934879
# the three firing dev passes at 152.84E, and the one dev pass below threshold at 153.07E
EXPECTED_DEV = {321996: (0.999292, True), 1380174: (0.999991, True),
                1489100: (0.999988, True), 811653: (0.63768, False)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bundle", default=cs.HERE)
    a = ap.parse_args()
    meta, rows = cs.load_bundle(a.bundle)

    assert len(rows) == 16, f"expected 16 chips, got {len(rows)}"
    assert all(int(r["label"]) == 0 for r in rows.values()), "all sixteen must be label 0"
    assert abs(meta["threshold_recall080"] - EXPECTED_THR) < 1e-6, \
        f"threshold {meta['threshold_recall080']} != {EXPECTED_THR}"

    # chip integrity: every file matches its recorded sha256
    for s, want in meta["chips_sha256"].items():
        got = sha256(os.path.join(a.bundle, "chips", f"{s}.png"))
        assert got == want, f"chip {s} sha mismatch"

    # clustering, counts and structure stats reproduce from the chips
    order = sorted(rows, key=lambda s: rows[s]["start_time_utc"])
    fps = {s: cs.fingerprint(cs.tile(a.bundle, s)) for s in rows}
    clusters = cs.cluster(order, rows)
    assert len(clusters) == 4, f"expected 4 sites, got {len(clusters)}"
    for c in clusters:
        key = (round(c["lon"], 2), round(c["lat"], 2))
        assert key in EXPECTED_SITES, f"unexpected site centre {key}"
        assert len(c["ss"]) == EXPECTED_COUNTS[key], f"{key}: wrong count"
        mp, mx = cs.site_stats([fps[s] for s in c["ss"]])
        emp, emx = EXPECTED_SITES[key]
        assert round(mp, 2) == emp and round(mx, 2) == emx, \
            f"{key}: corr {mp:.2f}/{mx:.2f} != {emp}/{emx}"

    # the four dev scores and their firing state
    thr = meta["threshold_recall080"]
    for s, (score, fires) in EXPECTED_DEV.items():
        got = rows[s]["dev_score"]
        assert got is not None and abs(got - score) < 1e-6, f"{s}: dev score {got} != {score}"
        assert (got >= thr) == fires, f"{s}: firing state wrong"

    print("ok: 16 chips, 4 sites, stats/threshold/dev-scores/sha all reproduce")


if __name__ == "__main__":
    sys.exit(main())
