"""Train + evaluate the ASA-SAN segmentation path on PlantSeg (binary lesion).

This produces the ONLY legitimately measurable Dice/IoU/mIoU for the manuscript:
the pearl-millet corpus has no masks, PlantSeg does. The encoder (Swin-Tiny),
attention (DPCA / none), and ResUNet++ decoder are exactly the manuscript's, so
these numbers characterise the proposed segmentation component on real
ground-truth masks. Classification labels here are degenerate (lesion vs none)
and are ignored for reporting -- only the segmentation block is read out.

    python scripts/17_train_seg.py --attention dpca --out_dir runs/seg_plantseg_dpca
    python scripts/17_train_seg.py --no_attention  --out_dir runs/seg_plantseg_none
"""
import _bootstrap  # noqa: F401
import argparse

from asasan.config import Config
from asasan.pipeline import prepare_data, train_and_eval


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/plantseg")
    ap.add_argument("--out_dir", default="runs/seg_plantseg_dpca")
    ap.add_argument("--attention", default="dpca",
                    choices=["none", "dpca", "se", "eca", "cbam", "coord"])
    ap.add_argument("--no_attention", action="store_true",
                    help='Baseline (Swin + ResUNet++), no attention')
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--img_size", type=int, default=224)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_workers", type=int, default=0)
    ap.add_argument("--patience", type=int, default=7)
    args = ap.parse_args()

    cfg = Config()
    cfg.data_root = args.data_root
    cfg.out_dir = args.out_dir
    cfg.num_disease_classes = 1                      # binary: {0=bg, 1=lesion}
    cfg.class_names = ["Lesion", "_", "Healthy"]     # cls head is unused for reporting
    cfg.seg_class_names = ["background", "lesion"]
    cfg.attention = args.attention
    cfg.use_attention = not args.no_attention
    cfg.use_dual_stream = True
    cfg.epochs = args.epochs
    cfg.batch_size = args.batch_size
    cfg.img_size = args.img_size
    cfg.lr = args.lr
    cfg.seed = args.seed
    cfg.num_workers = args.num_workers
    cfg.early_stop_patience = args.patience

    records, split = prepare_data(cfg, cfg.out_dir)
    summary = train_and_eval(cfg, records, split, cfg.out_dir)
    s = summary["segmentation"]
    print("\n=== PlantSeg held-out test segmentation (measured) ===")
    print(f"n_test={summary['n_test']}")
    print(f"Dice {s['dice']:.2f}  IoU {s['iou']:.2f}  mIoU {s['miou']:.2f}  "
          f"pixel_acc {s['pixel_acc']:.2f}")


if __name__ == "__main__":
    main()
