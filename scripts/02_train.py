"""Train the full ASA-SAN model and evaluate on the held-out test split.

    python scripts/02_train.py --data_root data/pearl_millet --out_dir runs/full_model

Produces (under out_dir): manifest.csv, leakage_report.json, best.pt,
predictions.csv, confusion_matrix.png/csv, roc.png, classification_report.json,
segmentation.json, result.json.
"""
import _bootstrap  # noqa: F401
import argparse

from asasan.cli import add_common_args, cfg_from_args
from asasan.pipeline import prepare_data, train_and_eval


def main():
    ap = add_common_args(argparse.ArgumentParser())
    cfg = cfg_from_args(ap.parse_args())
    records, split = prepare_data(cfg, cfg.out_dir)
    summary = train_and_eval(cfg, records, split, cfg.out_dir)
    c = summary["classification"]; s = summary["segmentation"]
    print("\n=== Held-out test results (measured) ===")
    print(f"n_test={summary['n_test']}")
    print(f"Seg : Dice {s['dice']:.2f}  IoU {s['iou']:.2f}  mIoU {s['miou']:.2f}")
    print(f"Cls : Acc {c['accuracy']:.2f}  P {c['macro_precision']:.2f}  "
          f"R {c['macro_recall']:.2f}  F1 {c['macro_f1']:.2f}")
    print(f"AUC : {c['auc']}")


if __name__ == "__main__":
    main()
