"""Turn the downloaded PlantSeg v2 zip into a binary lesion-segmentation dataset
in the ``images/ + masks/`` layout that asasan.data.build.build_records expects.

Why: the pearl-millet classification corpus supplies no pixel masks, so the
segmentation-driven metrics (Dice/IoU/mIoU) of the manuscript cannot be measured
on it. PlantSeg [Wei et al., 2024, Zenodo 13958858] is a public, in-the-wild
plant-disease *segmentation* dataset WITH ground-truth masks. We collapse its
115 disease classes to a single foreground "lesion" class so the metric is a
clean lesion-vs-background overlap, exactly what ResUNet++ is asked to predict.

    python scripts/16_prep_plantseg.py --zip data/plantseg_dl/plantsegv2.zip \
        --out data/plantseg --max_images 3500

Output: data/plantseg/images/*.jpg + data/plantseg/masks/*.png (uint8 {0,1}).
Ground-truth only -- no model is involved, nothing is fabricated.
"""
import argparse
import os
import random
import zipfile

import cv2
import numpy as np

IMG_EXTS = (".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG")


def find_pairs(root):
    """Yield (image_path, mask_path). Masks live under an 'annotation(s)' dir;
    the matching image is the same relative path under an 'images' dir."""
    pairs = []
    for dirpath, _, files in os.walk(root):
        low = dirpath.replace("\\", "/").lower()
        if "annotation" not in low:
            continue
        for fn in files:
            if not fn.lower().endswith(".png"):
                continue
            mask_path = os.path.join(dirpath, fn)
            # map .../annotations/<split>/<name>.png -> .../images/<split>/<name>.<ext>
            img_dir = dirpath.replace("annotations", "images").replace("annotation", "images")
            base = os.path.splitext(fn)[0]
            img_path = None
            for ext in IMG_EXTS:
                cand = os.path.join(img_dir, base + ext)
                if os.path.exists(cand):
                    img_path = cand
                    break
            if img_path:
                pairs.append((img_path, mask_path))
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", default="data/plantseg_dl/plantsegv2.zip")
    ap.add_argument("--raw", default="data/plantseg_raw")
    ap.add_argument("--out", default="data/plantseg")
    ap.add_argument("--max_images", type=int, default=3500)
    ap.add_argument("--min_fg_frac", type=float, default=0.001,
                    help="skip masks with lesion fraction below this (drops empty/"
                         "ignore-only masks so the leakage split has a single, "
                         "well-populated class label)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not os.path.isdir(args.raw) or not os.listdir(args.raw):
        print(f"extracting {args.zip} -> {args.raw} ...", flush=True)
        os.makedirs(args.raw, exist_ok=True)
        with zipfile.ZipFile(args.zip) as z:
            z.extractall(args.raw)
        print("extracted.", flush=True)
    else:
        print(f"using existing extraction at {args.raw}", flush=True)

    pairs = find_pairs(args.raw)
    print(f"found {len(pairs)} image/mask pairs", flush=True)
    if not pairs:
        raise SystemExit("no pairs found -- inspect the extracted tree layout")

    random.seed(args.seed)
    random.shuffle(pairs)
    if args.max_images and len(pairs) > args.max_images:
        pairs = pairs[:args.max_images]
        print(f"subsampled to {len(pairs)} images (max_images={args.max_images})", flush=True)

    img_out = os.path.join(args.out, "images")
    msk_out = os.path.join(args.out, "masks")
    os.makedirs(img_out, exist_ok=True)
    os.makedirs(msk_out, exist_ok=True)

    kept, skipped, fg_pixels, tot_pixels = 0, 0, 0, 0
    for ip, mp in pairs:
        img = cv2.imread(ip, cv2.IMREAD_COLOR)
        m = cv2.imread(mp, cv2.IMREAD_GRAYSCALE)
        if img is None or m is None:
            skipped += 1
            continue
        # collapse to binary lesion: any labelled disease pixel -> 1;
        # 0 = background, 255 = mmseg ignore -> treated as background.
        lesion = ((m > 0) & (m != 255)).astype(np.uint8)
        if m.shape != img.shape[:2]:
            lesion = cv2.resize(lesion, (img.shape[1], img.shape[0]),
                                interpolation=cv2.INTER_NEAREST)
        if lesion.mean() < args.min_fg_frac:      # empty / ignore-only mask
            skipped += 1
            continue
        name = f"ps_{kept:05d}"
        cv2.imwrite(os.path.join(img_out, name + ".jpg"), img)
        cv2.imwrite(os.path.join(msk_out, name + ".png"), lesion)
        fg_pixels += int(lesion.sum())
        tot_pixels += lesion.size
        kept += 1
        if kept % 200 == 0:
            print(f"  {kept} written", flush=True)

    print(f"\nwrote {kept} images to {args.out}  (skipped {skipped})")
    print(f"  mean foreground pixel fraction: {100*fg_pixels/max(tot_pixels,1):.2f}%")


if __name__ == "__main__":
    main()
