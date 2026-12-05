"""Recover the PlantSeg images of a finished run (e.g. one trained on Kaggle) on another machine.

16_prep_plantseg.py numbers images in os.walk order, which differs between file systems, so the
ps_xxxxx names cannot be re-created by re-running it. Instead, this script matches every image of a
run's manifest (split filter optional) to the raw PlantSeg pairs by the 64-bit average hash stored in
the manifest, and writes the matched images and binary lesion masks under their original ps_ names.

    python scripts/16b_match_plantseg.py --raw data/plantseg_raw --manifest runs/seg_plantseg_dpca/manifest.csv \
        --out data/plantseg_test --split test
"""
import _bootstrap  # noqa: F401
import argparse, importlib, os
import cv2
import numpy as np
import pandas as pd

from asasan.data.splits import average_hash

prep = importlib.import_module("16_prep_plantseg")


def ham(a, b):
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True); ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True); ap.add_argument("--split", default="test")
    ap.add_argument("--max_ham", type=int, default=3)
    a = ap.parse_args()
    man = pd.read_csv(a.manifest)
    if a.split:
        man = man[man.split == a.split]
    want = dict(zip(man.sample_id, man.ahash))
    pairs = prep.find_pairs(a.raw)
    print(f"{len(pairs)} raw pairs, {len(want)} images to recover")
    tmp = os.path.join(a.out, "_tmp.jpg"); os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
    os.makedirs(os.path.join(a.out, "masks"), exist_ok=True)
    raw_hash = []
    for ip, mp in pairs:
        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        if img is None:
            continue
        cv2.imwrite(tmp, img)                                   # hash the re-encoded JPEG, as the prep step wrote it
        raw_hash.append((average_hash(tmp), ip, mp))
    os.remove(tmp)
    H = np.array([int(h, 16) for h, _, _ in raw_hash], dtype=np.uint64)
    found, rows = 0, []
    for sid, h in want.items():
        d = np.array([bin(int(x) ^ int(h, 16)).count("1") for x in H])
        j = int(d.argmin()); second = np.partition(d, 1)[1] if len(d) > 1 else 99
        ok = d[j] <= a.max_ham and second > d[j]
        rows.append(dict(sample_id=sid, distance=int(d[j]), second=int(second), matched=ok, raw=raw_hash[j][1]))
        if ok:
            _, ip, mp = raw_hash[j]
            img = cv2.imread(ip, cv2.IMREAD_COLOR); m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
            lesion = ((m > 0) & (m != 255)).astype(np.uint8)
            if m.shape != img.shape[:2]:
                lesion = cv2.resize(lesion, (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)
            cv2.imwrite(os.path.join(a.out, "images", sid + ".jpg"), img)
            cv2.imwrite(os.path.join(a.out, "masks", sid + ".png"), lesion)
            found += 1
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "match_report.csv"), index=False)
    print(f"recovered {found}/{len(want)} (unique match within {a.max_ham} bits); report: match_report.csv")


if __name__ == "__main__":
    main()
