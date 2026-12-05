"""Train the Swin classifier on the REAL pearl millet classification dataset and
evaluate on the held-out test split (reviewer rev3 comment #1).

    python scripts/10_train_cls.py --data_root data/pearl_millet_cls --out_dir runs/cls_full
"""
import _bootstrap  # noqa: F401
import argparse

from asasan.cli import add_common_args, cfg_from_args
from asasan.pipeline_cls import prepare_cls_data, train_and_eval_cls


def main():
    ap = add_common_args(argparse.ArgumentParser())
    cfg = cfg_from_args(ap.parse_args())
    records, split, class_names = prepare_cls_data(cfg, cfg.out_dir)
    print(f"Classes: {class_names}")
    summary = train_and_eval_cls(cfg, records, split, class_names, cfg.out_dir)
    c = summary["classification"]
    print("\n=== Held-out test (measured) ===")
    print(f"n_test={summary['n_test']}  Acc={c['accuracy']:.2f}  "
          f"P={c['macro_precision']:.2f}  R={c['macro_recall']:.2f}  F1={c['macro_f1']:.2f}")
    print(f"AUC: {c['auc']}")
    for name, m in c["per_class"].items():
        print(f"  {name:16s} P={m['precision']:.1f} R={m['recall']:.1f} "
              f"F1={m['f1']:.1f} (n={m['support']})")


if __name__ == "__main__":
    main()
