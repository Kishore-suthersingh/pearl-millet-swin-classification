"""Grad-CAM panel for the classification model (AQ13, Figure 10).

One correctly classified test image per class plus every misclassified test
image (up to --max_errors), each shown as image | Grad-CAM overlay.

    python scripts/20_gradcam_cls.py --run_dir runs/cls_full
"""
import _bootstrap  # noqa: F401
import argparse
import json
import os

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import torch

from asasan.config import Config
from asasan.data.augment import eval_transforms
from asasan.models.classifier import SwinClassifier
from asasan.utils.gradcam import GradCAM, overlay


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", default="runs/cls_full")
    ap.add_argument("--max_errors", type=int, default=2)
    ap.add_argument("--per_class", type=int, default=1,
                    help="images per class, from different source groups, spread over the confidence range")
    ap.add_argument("--data_root", help="local dataset root; replaces the data_root stored in manifest image paths")
    ap.add_argument("--out", help="output figure (default <run_dir>/gradcam_panel.png)")
    args = ap.parse_args()

    cfg = Config.from_json(os.path.join(args.run_dir, "config.json"))
    cfg.pretrained = False
    if not torch.cuda.is_available():
        cfg.device = "cpu"
    names = json.load(open(os.path.join(args.run_dir, "class_names.json")))
    pred = pd.read_csv(os.path.join(args.run_dir, "predictions.csv"))
    man = pd.read_csv(os.path.join(args.run_dir, "manifest.csv")).set_index("sample_id")
    pred = pred.join(man[["group"]], on="sample_id")

    def path_of(sid):
        p = man.loc[sid, "image_path"]
        return p.replace(cfg.data_root.rstrip("/"), args.data_root) if args.data_root else p

    rows = []                                                     # one row per class: list of (record, title)
    for n in ["Healthy", "Downy Mildew", "Rust"]:
        ok = pred[(pred.true == n) & (pred.pred == n)].drop_duplicates("group")
        ok = ok.sort_values(f"p_{n}").reset_index(drop=True)
        k = min(args.per_class, len(ok))
        idx = [round(i * (len(ok) - 1) / max(1, k - 1)) for i in range(k)] if k > 1 else [len(ok) // 2]
        rows.append([(ok.iloc[i], f"{n}, p={ok.iloc[i][f'p_{n}']:.3f}") for i in idx])
    errs = [(r, f"{r.true} as {r.pred}") for _, r in pred[pred.true != pred.pred].head(args.max_errors).iterrows()]
    if errs:
        rows.append(errs)

    model = SwinClassifier(cfg, len(names)).to(cfg.device)
    model.load_state_dict(torch.load(os.path.join(args.run_dir, "best.pt"), map_location=cfg.device))
    model.eval()
    cam = GradCAM(model, model.attn)
    tf = eval_transforms(cfg.img_size)
    out_dir = os.path.join(args.run_dir, "gradcam")
    os.makedirs(out_dir, exist_ok=True)

    ncol = max(len(r) for r in rows)
    fig, axes = plt.subplots(2 * len(rows), ncol, figsize=(1.9 * ncol, 3.9 * len(rows)), squeeze=False)
    for ax in axes.ravel():
        ax.axis("off")
    for ri, items in enumerate(rows):
        for col, (r, title) in enumerate(items):
            rgb = cv2.cvtColor(cv2.imread(path_of(r.sample_id)), cv2.COLOR_BGR2RGB)
            x = tf(image=rgb)["image"].unsqueeze(0).to(cfg.device)
            heat = cam(x, class_idx=names.index(r.pred))
            small = cv2.resize(rgb, (cfg.img_size, cfg.img_size))
            vis = overlay(small, heat)
            cv2.imwrite(os.path.join(out_dir, f"{ri}_{col}_{r.true}_as_{r.pred}.png".replace(" ", "_")),
                        cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
            for k, im in enumerate((small, vis)):
                axes[2 * ri + k, col].imshow(im)
            axes[2 * ri, col].set_title(title, fontsize=7)
    fig.tight_layout()
    out = args.out or os.path.join(args.run_dir, "gradcam_panel.png")
    fig.savefig(out, dpi=300)
    print(f"wrote {out}  ({len(rows)} rows x {ncol} images; odd rows image, even rows Grad-CAM)")


if __name__ == "__main__":
    main()
