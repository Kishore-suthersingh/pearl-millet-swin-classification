"""ADSI severity distribution on the held-out test split, using an UNSUPERVISED
colour-threshold lesion proxy in place of the ResUNet++ mask.

Why a proxy: the public dataset supplies image-level class labels only and no
pixel-level lesion masks, so the mask-driven ADSI of Section 3.4 cannot be
computed as specified. This script substitutes a deterministic, reproducible
colour-threshold lesion detector so that the ADSI layer can at least be
exercised end-to-end and its severity distribution reported.

It is NOT a validation of the segmentation-driven index. To keep that claim
honest the script also runs a falsification check against the one label the
dataset does provide -- the class -- and reports the separation between
Healthy and diseased leaves. If Healthy leaves do not score materially lower
than diseased ones, the proxy is not informative and the table should stay N/E.

    python scripts/15_adsi_proxy.py --run_dir runs/cls_full
"""
import _bootstrap  # noqa: F401
import argparse
import json
import os

import cv2
import numpy as np
import pandas as pd

from asasan.severity.adsi import compute_adsi

# HSV bands (OpenCV ranges: H 0-179, S/V 0-255).
GREEN_H = (30, 90)      # healthy pearl millet tissue
CHLOROTIC_H = (18, 30)  # yellow / pale-green chlorosis (downy mildew striping)
NECROTIC_H = (0, 18)    # tan / pink / rust-brown pustules
S_MIN, V_MIN = 40, 60


def lesion_proxy(bgr: np.ndarray):
    """Return (lesion_mask, leaf_mask) as bool arrays.

    leaf   = green tissue + discoloured tissue adjacent to it
    lesion = the discoloured part of the leaf
    The adjacency constraint (dilated green mask) is what suppresses bare soil,
    which shares the tan hue band with rust pustules but is not touching green
    tissue in most frames.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    bright = (s >= S_MIN) & (v >= V_MIN)

    green = bright & (h >= GREEN_H[0]) & (h <= GREEN_H[1])
    discol = bright & (((h >= CHLOROTIC_H[0]) & (h < CHLOROTIC_H[1])) |
                       (h < NECROTIC_H[1]))

    if green.sum() < 0.01 * green.size:          # frame dominated by diseased tissue
        near_green = np.ones_like(green)
    else:
        k = np.ones((25, 25), np.uint8)
        near_green = cv2.dilate(green.astype(np.uint8), k, iterations=1) > 0

    lesion = discol & near_green
    lesion = cv2.morphologyEx(lesion.astype(np.uint8), cv2.MORPH_OPEN,
                              np.ones((5, 5), np.uint8)) > 0
    leaf = green | lesion
    if leaf.sum() < 0.01 * leaf.size:
        leaf = np.ones_like(leaf)
    return lesion, leaf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="runs/cls_full")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    from asasan.data.classification import index_classification

    man = pd.read_csv(os.path.join(args.run_dir, "manifest.csv"))
    test = man[man["split"] == "test"].reset_index(drop=True)
    print(f"test images: {len(test)}")

    with open(os.path.join(args.run_dir, "config.json")) as f:
        _c = json.load(f)
    records, _ = index_classification(_c["data_root"])
    path_of = {r.sample_id: r.image_path for r in records}

    with open(os.path.join(args.run_dir, "config.json")) as f:
        cfg = json.load(f)
    weights = cfg.get("adsi_weights", [0.40, 0.25, 0.20, 0.15])
    thresholds = cfg.get("adsi_thresholds", [0.2, 0.5, 0.8])

    rows = []
    for i, r in test.iterrows():
        path = path_of.get(r["sample_id"])
        bgr = cv2.imread(path) if path else None
        if bgr is None:
            continue
        lesion, leaf = lesion_proxy(bgr)
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        res = compute_adsi(rgb, lesion, weights=weights, thresholds=thresholds)
        rows.append({"id": r["sample_id"], "class": r["cls_name"],
                     "adsi": res.score, "level": res.level, "lar": res.lar,
                     "cdi": res.cdi, "ei": res.ei, "te": res.te})
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(test)}", flush=True)

    df = pd.DataFrame(rows)
    out = args.out or os.path.join(args.run_dir, "adsi_proxy.csv")
    df.to_csv(out, index=False)

    print("\n=== ADSI by true class (mean +/- sd) ===")
    print(df.groupby("class")["adsi"].agg(["count", "mean", "std", "min", "max"]).round(4))

    print("\n=== severity distribution ===")
    order = ["Healthy", "Mild", "Moderate", "Severe"]
    dist = df["level"].value_counts().reindex(order).fillna(0).astype(int)
    for lvl in order:
        print(f"  {lvl:9s} {dist[lvl]:4d}  ({100*dist[lvl]/len(df):.1f}%)")

    print("\n=== falsification check: Healthy vs diseased ===")
    hz = df[df["class"] == "Healthy"]["adsi"]
    dz = df[df["class"] != "Healthy"]["adsi"]
    from scipy.stats import mannwhitneyu
    u, p = mannwhitneyu(dz, hz, alternative="greater")
    auc = u / (len(hz) * len(dz))       # = P(diseased scores higher than healthy)
    print(f"  healthy mean {hz.mean():.4f} (n={len(hz)}) vs diseased {dz.mean():.4f} (n={len(dz)})")
    print(f"  Mann-Whitney U p={p:.3g}, separation AUC={auc:.3f}")
    print(f"  VERDICT: {'usable' if auc >= 0.70 else 'NOT informative -> keep N/E'}")

    summary = {
        "n_test": len(df),
        "distribution": {k: int(dist[k]) for k in order},
        "percent": {k: round(100 * dist[k] / len(df), 1) for k in order},
        "by_class": df.groupby("class")["adsi"].mean().round(4).to_dict(),
        "separation_auc": round(float(auc), 3),
        "mannwhitney_p": float(p),
    }
    with open(os.path.join(args.run_dir, "adsi_proxy_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
