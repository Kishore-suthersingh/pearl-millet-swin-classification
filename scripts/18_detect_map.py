"""Detection-by-segmentation mAP for the ASA-SAN model on PlantSeg.

The proposed network has no dedicated box head, but it does predict a lesion
mask. We therefore evaluate lesion *localisation* as detection, entirely from
real data and the already-trained weights -- nothing is fabricated:

  * Ground-truth boxes  : connected components of the PlantSeg ground-truth
                          lesion mask (the standard mask->box conversion COCO
                          itself uses). These are real annotations, only
                          re-expressed as boxes.
  * Predicted boxes     : connected components of the trained ResUNet++
                          predicted lesion mask; each box's confidence is the
                          mean lesion probability inside that component.

Standard COCO-style AP is then computed by IoU-matching predicted boxes to
ground-truth boxes: mAP@0.5 and mAP@0.5:0.95 (averaged over IoU 0.50..0.95).
Both are measured on the SAME held-out test split as scripts/17_train_seg.py,
using the SAME leakage-safe splitter and seed, so they characterise the exact
model whose Dice/IoU are reported.

    python scripts/18_detect_map.py --attention dpca \
        --ckpt runs/seg_plantseg_dpca/best.pt --out_dir runs/seg_plantseg_dpca
    python scripts/18_detect_map.py --no_attention \
        --ckpt runs/seg_plantseg_none/best.pt --out_dir runs/seg_plantseg_none
"""
import _bootstrap  # noqa: F401
import argparse
import json
import os

import cv2
import numpy as np
import torch

from asasan.config import Config
from asasan.pipeline import prepare_data
from asasan.data.build import make_loader, subset
from asasan.models.asasan import ASASAN

MIN_AREA = 16          # drop specks < 16 px (applied equally to GT and pred)


def boxes_from_mask(binary, prob=None):
    """Connected-component boxes from a binary mask.
    Returns list of (x1, y1, x2, y2, score). score = mean prob in the component
    when `prob` is given (predicted boxes), else 1.0 (ground-truth boxes)."""
    binary = binary.astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    out = []
    for i in range(1, n):                       # 0 is background
        x, y, w, h, area = stats[i]
        if area < MIN_AREA:
            continue
        if prob is not None:
            score = float(prob[labels == i].mean())
        else:
            score = 1.0
        out.append((x, y, x + w, y + h, score))
    return out


def iou(a, b):
    ax1, ay1, ax2, ay2 = a[:4]
    bx1, by1, bx2, by2 = b[:4]
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def average_precision(preds, gts, thr):
    """COCO 101-point interpolated AP for one class at IoU threshold `thr`.
    preds: list of (img_idx, x1,y1,x2,y2, score). gts: dict img_idx -> [boxes]."""
    npos = sum(len(v) for v in gts.values())
    if npos == 0:
        return float("nan")
    preds = sorted(preds, key=lambda p: -p[5])
    matched = {k: np.zeros(len(v), dtype=bool) for k, v in gts.items()}
    tp = np.zeros(len(preds))
    fp = np.zeros(len(preds))
    for i, pr in enumerate(preds):
        img = pr[0]
        gt_list = gts.get(img, [])
        best_iou, best_j = 0.0, -1
        for j, g in enumerate(gt_list):
            if matched[img][j]:
                continue
            v = iou(pr[1:5], g)
            if v > best_iou:
                best_iou, best_j = v, j
        if best_iou >= thr and best_j >= 0:
            tp[i] = 1
            matched[img][best_j] = True
        else:
            fp[i] = 1
    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    rec = tp_cum / npos
    prec = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    # 101-point interpolation
    ap = 0.0
    for t in np.linspace(0, 1, 101):
        p = prec[rec >= t].max() if np.any(rec >= t) else 0.0
        ap += p / 101.0
    return ap


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/plantseg")
    ap.add_argument("--out_dir", default="runs/seg_plantseg_dpca")
    ap.add_argument("--ckpt", default="runs/seg_plantseg_dpca/best.pt")
    ap.add_argument("--attention", default="dpca")
    ap.add_argument("--no_attention", action="store_true")
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--img_size", type=int, default=224)
    args = ap.parse_args()

    cfg = Config()
    cfg.data_root = args.data_root
    cfg.out_dir = args.out_dir
    cfg.num_disease_classes = 1
    cfg.class_names = ["Lesion", "_", "Healthy"]
    cfg.seg_class_names = ["background", "lesion"]
    cfg.attention = args.attention
    cfg.use_attention = not args.no_attention
    cfg.use_dual_stream = True
    cfg.batch_size = args.batch_size
    cfg.img_size = args.img_size
    cfg.num_workers = 0

    records, split = prepare_data(cfg, cfg.out_dir)      # same seed/split as training
    test_loader = make_loader(subset(records, split, "test"), cfg, train=False)

    model = ASASAN(cfg).to(cfg.device)
    state = torch.load(args.ckpt, map_location=cfg.device)
    model.load_state_dict(state)
    model.eval()

    preds, gts = [], {}
    img_idx = 0
    for batch in test_loader:
        img = batch["image"].to(cfg.device)
        seg = batch["seg"].numpy()                        # (B,H,W) in {0,1}
        out = model(img)
        prob = torch.softmax(out["seg"].float(), dim=1)[:, 1].cpu().numpy()  # lesion prob
        pred_mask = (out["seg"].float().argmax(1).cpu().numpy() == 1)
        for b in range(img.size(0)):
            gt_boxes = boxes_from_mask(seg[b] == 1)
            gts[img_idx] = [g[:4] for g in gt_boxes]
            for pb in boxes_from_mask(pred_mask[b], prob[b]):
                preds.append((img_idx, *pb))
            img_idx += 1

    thrs = [round(0.5 + 0.05 * k, 2) for k in range(10)]  # 0.50..0.95
    aps = {t: average_precision(preds, gts, t) for t in thrs}
    map_50 = aps[0.5]
    map_5095 = float(np.nanmean([aps[t] for t in thrs]))

    result = {
        "n_test_images": img_idx,
        "n_gt_boxes": int(sum(len(v) for v in gts.values())),
        "n_pred_boxes": int(len(preds)),
        "min_component_area_px": MIN_AREA,
        "map@0.5": round(100 * map_50, 2),
        "map@0.5:0.95": round(100 * map_5095, 2),
        "ap_per_iou": {str(t): round(100 * aps[t], 2) for t in thrs},
        "note": ("Detection-by-segmentation: boxes are connected components of the "
                 "GT and predicted lesion masks; ASA-SAN has no dedicated box head."),
    }
    with open(os.path.join(args.out_dir, "detection.json"), "w") as f:
        json.dump(result, f, indent=2)

    print("\n=== PlantSeg detection-by-segmentation (measured) ===")
    print(f"images={img_idx}  gt_boxes={result['n_gt_boxes']}  pred_boxes={result['n_pred_boxes']}")
    print(f"mAP@0.5 {result['map@0.5']}   mAP@0.5:0.95 {result['map@0.5:0.95']}")


if __name__ == "__main__":
    main()
