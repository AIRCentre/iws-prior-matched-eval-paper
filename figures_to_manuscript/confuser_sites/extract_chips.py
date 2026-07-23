#!/usr/bin/env python3
# extract_chips.py — build the committed chip bundle the confuser figure reads.
#
# One-time provenance step, run against the frozen dataset. It writes a self-contained
# bundle so the figure never reaches back into the full pixel store: chips/<serial>.png
# are byte-identical grayscale copies of the dataset tiles, chips_metadata.csv carries
# one row per scene sourced from the reference CSVs plus the dev score, and
# bundle_meta.json records the recall-0.80 operating threshold derived here from the
# cell-D seed-11 dev positives. Needs the external dataset and the committed dev scores;
# it is not part of the figure's runtime.
#
# The sixteen serials are the curated slot-025 recurrence cluster from the integrity
# thread (2026-07_architecture/results/confuser_sites.md) — the validated occurrences
# that first read as "one spot". They are a subset of the 1,501 slot-025 scenes in the
# dataset, not recoverable from the slot alone, so they are pinned here as the record.

import argparse, csv, hashlib, json, os, shutil
import numpy as np
from PIL import Image

SERIALS = [321996, 322092, 412363, 888194, 1380174, 1380018, 1489100, 297514,
           297622, 1001300, 1117351, 1231061, 1459390, 358216, 702101, 811653]

HERE = os.path.dirname(os.path.abspath(__file__))
DEF_DATASET = os.environ.get("IWS_DATASET", "")  # set IWS_DATASET or pass --dataset; no default (external data)
# dev scores live in the lab repo; default resolves relative to this bundle's location
DEF_SCORES = os.path.normpath(os.path.join(
    HERE, "..", "..", "experiments", "2026-06_prior-aware-retrain",
    "results", "runs", "D_seed11", "scores_dev.csv"))


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 16), b""):
            h.update(block)
    return h.hexdigest()


def load_reference(dataset):
    ref = os.path.join(dataset, "reference")
    keys_csv = next(f for f in os.listdir(ref) if f.startswith("dataset_keys"))
    mani_csv = next(f for f in os.listdir(ref) if f.startswith("dataset_manifest"))
    want = set(SERIALS)
    keys, mani = {}, {}
    with open(os.path.join(ref, keys_csv)) as f:
        for r in csv.DictReader(f):
            s = int(r["serial_id"])
            if s in want:
                keys[s] = dict(split=r["split"], s3=r["s3_file"], label=int(r["label"]))
    with open(os.path.join(ref, mani_csv)) as f:
        for r in csv.DictReader(f):
            s = int(r["serial_id"])
            if s in want:
                mani[s] = dict(lon=float(r["centre_lon"]), lat=float(r["centre_lat"]),
                               orbit=r["orbit"], nexp=int(r["n_experts"]),
                               start=r["start_time_utc"])
    missing = want - (set(keys) & set(mani))
    if missing:
        raise SystemExit(f"missing {len(missing)} serials in reference: {sorted(missing)}")
    return keys, mani


def dev_scores_and_threshold(scores_csv):
    # the operating threshold is the highest dev-positive score that still holds
    # recall at or above 0.80 — the same recall-0.80 rule the split was sized to.
    scores, pos = {}, []
    with open(scores_csv) as f:
        for r in csv.DictReader(f):
            s, sc, lab = int(r["serial_id"]), float(r["score"]), int(r["label"])
            if s in set(SERIALS):
                scores[s] = sc
            if lab == 1:
                pos.append(sc)
    n = len(pos)
    thr = max(t for t in pos if sum(1 for p in pos if p >= t) / n >= 0.80)
    return scores, thr, n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default=DEF_DATASET)
    ap.add_argument("--scores", default=DEF_SCORES)
    ap.add_argument("--out", default=HERE, help="bundle dir (chips/ + csv + meta land here)")
    a = ap.parse_args()

    keys, mani = load_reference(a.dataset)
    dev, thr, n_pos = dev_scores_and_threshold(a.scores)

    chips_dir = os.path.join(a.out, "chips")
    os.makedirs(chips_dir, exist_ok=True)

    rows, shas = [], {}
    for s in SERIALS:
        src = os.path.join(a.dataset, "pixels", keys[s]["s3"])
        with Image.open(src) as im:
            if im.mode != "L":
                raise SystemExit(f"{s}: expected grayscale mode L, got {im.mode}")
            w, h = im.size
            if w < 512 or h < 512:
                raise SystemExit(f"{s}: tile {w}x{h} smaller than the 512x512 fingerprint crop")
        # byte-identical copy — the tiles are already lossless 8-bit grayscale PNG
        dst = os.path.join(chips_dir, f"{s}.png")
        shutil.copyfile(src, dst)
        shas[str(s)] = sha256(dst)
        m, k = mani[s], keys[s]
        rows.append(dict(serial_id=s, split=k["split"], label=k["label"], s3_file=k["s3"],
                         centre_lon=m["lon"], centre_lat=m["lat"], orbit=m["orbit"],
                         n_experts=m["nexp"], start_time_utc=m["start"],
                         dev_score=(dev[s] if s in dev else "")))

    cols = ["serial_id", "split", "label", "s3_file", "centre_lon", "centre_lat",
            "orbit", "n_experts", "start_time_utc", "dev_score"]
    with open(os.path.join(a.out, "chips_metadata.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)

    meta = dict(
        dataset_pin=os.path.basename(a.dataset.rstrip("/")),
        n_chips=len(SERIALS),
        threshold_recall080=thr,
        threshold_source=("recall-0.80 on cell-D seed-11 dev positives "
                          f"(n={n_pos}); experiments/2026-06_prior-aware-retrain "
                          "results/runs/D_seed11/scores_dev.csv"),
        model="cell-D, seed 11 (iteration-1 anchor)",
        chips_sha256=shas,
    )
    with open(os.path.join(a.out, "bundle_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")

    print(f"wrote {len(SERIALS)} chips, chips_metadata.csv, bundle_meta.json -> {a.out}")
    print(f"recall-0.80 threshold {thr:.6f} from {n_pos} dev positives")


if __name__ == "__main__":
    main()
