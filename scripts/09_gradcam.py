"""Generate Grad-CAM overlays for a few test images (Figure 15).

    python scripts/09_gradcam.py --run_dir runs/full_model --data_root data/pearl_millet --n 6
"""
import _bootstrap  # noqa: F401
import argparse
import os
import numpy as np
import cv2
import torch

from asasan.config import Config
from asasan.utils.seed import seed_everything
from asasan.utils.gradcam import GradCAM, overlay
from asasan.data.build import build_records, subset
from asasan.data.splits import stratified_group_split
from asasan.data.augment import eval_transforms
from asasan.models.asasan import ASASAN


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--data_root", default="data/pearl_millet")
    ap.add_argument("--n", type=int, default=6)
    args = ap.parse_args()

    cfg = Config.from_json(os.path.join(args.run_dir, "config.json"))
    cfg.data_root = args.data_root
    out_dir = os.path.join(args.run_dir, "gradcam")
    os.makedirs(out_dir, exist_ok=True)
    seed_everything(cfg.seed)

    records = build_records(cfg.data_root)
    split, *_ = stratified_group_split(records, tuple(cfg.split), cfg.seed)
    test_records = subset(records, split, "test")[:args.n]

    model = ASASAN(cfg).to(cfg.device)
    model.load_state_dict(torch.load(os.path.join(args.run_dir, "best.pt"), map_location=cfg.device))
    cam = GradCAM(model, model.attn[-1])
    tf = eval_transforms(cfg.img_size)

    for rec in test_records:
        rgb = cv2.cvtColor(cv2.imread(rec.image_path), cv2.COLOR_BGR2RGB)
        x = tf(image=rgb, mask=np.zeros(rgb.shape[:2], np.uint8))["image"].unsqueeze(0).to(cfg.device)
        heat = cam(x)
        vis = overlay(cv2.resize(rgb, (cfg.img_size, cfg.img_size)), heat)
        cv2.imwrite(os.path.join(out_dir, f"{rec.sample_id}_gradcam.png"),
                    cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    print(f"Saved {len(test_records)} Grad-CAM overlays to {out_dir}")


if __name__ == "__main__":
    main()
