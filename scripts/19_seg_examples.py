"""Qualitative PlantSeg examples for the segmentation figure (AQ11).

Rows = test images (image | ground-truth mask | predicted mask). Picks images
near the 75th, 50th and 25th percentile of per-image Dice plus the worst image
(failure case), from the per_image_dice.csv written by 17_train_seg.py.

    python scripts/19_seg_examples.py --run_dir runs/seg_plantseg_dpca
"""
import _bootstrap  # noqa: F401
import argparse
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from asasan.config import Config
from asasan.data.augment import eval_transforms
from asasan.data.build import build_records
from asasan.models.asasan import ASASAN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="runs/seg_plantseg_dpca")
    ap.add_argument("--data_root", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--exclude", nargs="*", default=[],
                    help="sample_ids not to show (e.g. watermarked stock photos); the nearest-ranked image is used instead")
    args = ap.parse_args()

    cfg = Config.from_json(os.path.join(args.run_dir, "config.json"))
    cfg.pretrained = False
    if not torch.cuda.is_available():
        cfg.device = "cpu"
    if args.data_root:
        cfg.data_root = args.data_root
    dice = pd.read_csv(os.path.join(args.run_dir, "per_image_dice.csv")).sort_values("dice").reset_index(drop=True)
    ok = [i for i in range(len(dice)) if dice.sample_id[i] not in set(args.exclude)]

    def nearest(i):                                                  # closest rank that is not excluded
        return dice.iloc[min(ok, key=lambda j: (abs(j - i), j))]
    picks = [nearest(int(q * (len(dice) - 1))) for q in (0.75, 0.5, 0.25)] + [nearest(0)]
    labels = ["Above median", "Median", "Below median", "Failure case"]

    by_id = {r.sample_id: r for r in build_records(cfg.data_root)}
    model = ASASAN(cfg).to(cfg.device)
    model.load_state_dict(torch.load(os.path.join(args.run_dir, "best.pt"), map_location=cfg.device))
    model.eval()
    tf = eval_transforms(cfg.img_size)

    fig, axes = plt.subplots(len(picks), 3, figsize=(6.0, 2.0 * len(picks)))
    for row, (p, lab) in enumerate(zip(picks, labels)):
        rec = by_id[p["sample_id"]]
        rgb = cv2.cvtColor(cv2.imread(rec.image_path), cv2.COLOR_BGR2RGB)
        gt = cv2.imread(rec.mask_path, cv2.IMREAD_GRAYSCALE)
        x = tf(image=rgb)["image"].unsqueeze(0).to(cfg.device)
        with torch.no_grad():
            pred = model(x)["seg"].float().argmax(1)[0].cpu().numpy().astype(np.uint8)
        size = (cfg.img_size, cfg.img_size)
        panels = [cv2.resize(rgb, size), cv2.resize(gt, size, interpolation=cv2.INTER_NEAREST) > 0, pred > 0]
        for col, im in enumerate(panels):
            ax = axes[row, col]
            ax.imshow(im, cmap=None if col == 0 else "gray")
            ax.set_xticks([]); ax.set_yticks([])
            if row == 0:
                ax.set_title(["Image", "Ground truth", "Prediction"][col], fontsize=9)
        axes[row, 0].set_ylabel(f"{lab}\nDice {p['dice']:.1f}%", fontsize=8)
    fig.tight_layout()
    out = args.out or os.path.join(args.run_dir, "segmentation_examples.png")
    fig.savefig(out, dpi=300)
    print("shown:", [(p["sample_id"], round(p["dice"], 1)) for p in picks])
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
