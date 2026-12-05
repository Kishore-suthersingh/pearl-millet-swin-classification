"""Check that candidate images for the camera re-capture test are NOT in the training dataset.

Compares every candidate image with every image of the dataset (train/valid/test) using a
24x24 grey-level correlation descriptor, also under horizontal flip and 90/180/270 degree
rotation (the Roboflow augmentations). A candidate whose best match is >= --thr is flagged
as a probable duplicate and must not be used.

    python 22_dup_check.py --data ../data/pearl_millet_cls --cand candidates/ --out dup_check.csv
"""
import argparse, csv, glob, os
import numpy as np
import cv2

EXT = (".jpg", ".jpeg", ".png", ".webp", ".bmp")
S = 24


def files(root):
    return sorted(p for p in glob.glob(os.path.join(root, "**", "*"), recursive=True) if p.lower().endswith(EXT))


def desc(bgr):
    g = cv2.resize(cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY), (S, S), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
    g -= g.mean()
    return g / (np.linalg.norm(g) + 1e-6)


def variants(bgr):
    return {"id": bgr, "flip": cv2.flip(bgr, 1), "rot90": cv2.rotate(bgr, cv2.ROTATE_90_CLOCKWISE),
            "rot180": cv2.rotate(bgr, cv2.ROTATE_180), "rot270": cv2.rotate(bgr, cv2.ROTATE_90_COUNTERCLOCKWISE)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True); ap.add_argument("--cand", required=True)
    ap.add_argument("--out", default="dup_check.csv"); ap.add_argument("--thr", type=float, default=0.90)
    a = ap.parse_args()
    ds = files(a.data); cands = files(a.cand)
    print(f"dataset images: {len(ds)}, candidates: {len(cands)}")
    D = np.stack([desc(cv2.imread(p)) for p in ds])
    rows = []
    for c in cands:
        im = cv2.imread(c)
        if im is None:
            print("  unreadable:", c); continue
        best = max(((float((D @ desc(v)).max()), int((D @ desc(v)).argmax()), k) for k, v in variants(im).items()))
        dup = best[0] >= a.thr
        rows.append(dict(candidate=os.path.relpath(c, a.cand), best_score=round(best[0], 4), transform=best[2],
                         closest_dataset_image=os.path.relpath(ds[best[1]], a.data), duplicate=dup))
        print(f"  {'DUPLICATE ' if dup else 'ok        '} {best[0]:.3f}  {rows[-1]['candidate']}")
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0])); w.writeheader(); w.writerows(rows)
    n = sum(r["duplicate"] for r in rows)
    print(f"{n} probable duplicate(s) of {len(rows)}; results in {a.out}")


if __name__ == "__main__":
    main()
