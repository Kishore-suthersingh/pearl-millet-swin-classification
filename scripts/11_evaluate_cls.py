"""Evaluate a saved classification checkpoint on the held-out test split.

Fast (single forward pass) -- produces the real confusion matrix, ROC/AUC,
per-class precision/recall/F1, and prediction log without retraining.

    python scripts/11_evaluate_cls.py --run_dir runs/cls_full --data_root data/pearl_millet_cls
"""
import _bootstrap  # noqa: F401
import argparse
import os
import json
import torch

from asasan.config import Config
from asasan.utils.seed import seed_everything
from asasan.data.classification import index_classification
from asasan.data.splits import stratified_group_split_labeled
from asasan.pipeline_cls import make_cls_loader, _subset
from asasan.models.classifier import SwinClassifier
from asasan.eval.evaluate_cls import evaluate_cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--data_root", default="data/pearl_millet_cls")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    cfg = Config.from_json(os.path.join(args.run_dir, "config.json"))
    cfg.data_root = args.data_root
    cfg.num_workers = 0
    out_dir = args.out_dir or args.run_dir
    class_names = json.load(open(os.path.join(args.run_dir, "class_names.json")))
    seed_everything(cfg.seed)

    records, _ = index_classification(cfg.data_root)
    labels = [r.label for r in records]
    split, *_ = stratified_group_split_labeled(records, labels, tuple(cfg.split), cfg.seed)
    test_loader = make_cls_loader(_subset(records, split, "test"), cfg, False)

    model = SwinClassifier(cfg, len(class_names))
    model.load_state_dict(torch.load(os.path.join(args.run_dir, "best.pt"), map_location=cfg.device))
    summary = evaluate_cls(model, test_loader, class_names, cfg, out_dir)

    c = summary["classification"]
    print(f"\n=== Held-out TEST (measured, n={summary['n_test']}) ===")
    print(f"Accuracy {c['accuracy']:.2f}  macro-P {c['macro_precision']:.2f}  "
          f"macro-R {c['macro_recall']:.2f}  macro-F1 {c['macro_f1']:.2f}")
    for name, m in c["per_class"].items():
        print(f"  {name:16s} P={m['precision']:.1f} R={m['recall']:.1f} F1={m['f1']:.1f} n={m['support']}")
    print(f"AUC: {c['auc']}")
    print(f"Confusion matrix: {c['confusion_matrix']}")


if __name__ == "__main__":
    main()
