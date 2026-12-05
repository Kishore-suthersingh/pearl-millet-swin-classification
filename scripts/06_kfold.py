"""5-fold cross-validation with mean +/- std, 95% CI, and paired significance
tests (reviewer rev3 comment #6).

Runs stratified, group-safe k-fold CV for the Full Model. Optionally also runs
the same folds for a comparison configuration and reports paired t-test +
Wilcoxon signed-rank between the two across folds.

    python scripts/06_kfold.py --data_root data/pearl_millet --out_dir runs/kfold \
        --folds 5 --compare baseline
"""
import _bootstrap  # noqa: F401
import argparse
import copy
import os
import json
import numpy as np
import pandas as pd

from asasan.cli import add_common_args, cfg_from_args
from asasan.config import Config
from asasan.utils.seed import seed_everything
from asasan.data.build import build_records, make_loader
from asasan.data.splits import kfold_group_splits, holdout_val
from asasan.models.asasan import ASASAN
from asasan.train.engine import fit
from asasan.eval.evaluate import evaluate_test
from asasan.eval.stats import summarize, paired_tests

METRICS = ["dice", "iou", "accuracy", "macro_f1"]


def run_config(cfg: Config, records, folds, tag: str, out_dir: str):
    per_fold = {m: [] for m in METRICS}
    for fi, (tr_idx, te_idx) in enumerate(folds):
        seed_everything(cfg.seed + fi)
        tr_records = [records[i] for i in tr_idx]
        te_records = [records[i] for i in te_idx]
        sub_tr, sub_va = holdout_val(tr_records, 0.1, cfg.seed + fi)
        train_loader = make_loader([tr_records[i] for i in sub_tr], cfg, train=True)
        val_loader = make_loader([tr_records[i] for i in sub_va], cfg, train=False)
        test_loader = make_loader(te_records, cfg, train=False)

        fold_dir = os.path.join(out_dir, f"{tag}_fold{fi}")
        cfg.out_dir = fold_dir
        model = ASASAN(cfg)
        fit(model, train_loader, val_loader, cfg,
            log_fn=lambda s: print(f"  [{tag} f{fi}] {s}"))
        summary = evaluate_test(model, test_loader, cfg, fold_dir)
        s, c = summary["segmentation"], summary["classification"]
        vals = {"dice": s["dice"], "iou": s["iou"],
                "accuracy": c["accuracy"], "macro_f1": c["macro_f1"]}
        for m in METRICS:
            per_fold[m].append(vals[m])
        print(f"  {tag} fold {fi}: " + "  ".join(f"{m}={vals[m]:.2f}" for m in METRICS))
    return per_fold


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--compare", default="baseline", choices=["none", "baseline"])
    args = ap.parse_args()
    base = cfg_from_args(args)
    seed_everything(base.seed)

    records = build_records(base.data_root)
    folds, _, _ = kfold_group_splits(records, args.folds, base.seed)
    os.makedirs(base.out_dir, exist_ok=True)

    full = copy.deepcopy(base)
    full.attention, full.use_attention, full.use_dual_stream = "dpca", True, True
    full_folds = run_config(full, records, folds, "full", base.out_dir)

    report = {"folds": args.folds,
              "full_model": {m: summarize(full_folds[m]) for m in METRICS},
              "full_model_per_fold": full_folds}

    if args.compare == "baseline":
        bl = copy.deepcopy(base)
        bl.use_attention, bl.use_dual_stream = False, False
        bl_folds = run_config(bl, records, folds, "baseline", base.out_dir)
        report["baseline"] = {m: summarize(bl_folds[m]) for m in METRICS}
        report["baseline_per_fold"] = bl_folds
        report["paired_tests"] = {m: paired_tests(full_folds[m], bl_folds[m]) for m in METRICS}

    with open(os.path.join(base.out_dir, "kfold_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== 5-fold CV (Full Model, measured) ===")
    for m in METRICS:
        st = report["full_model"][m]
        print(f"  {m:10s}: {st['mean']:.2f} +/- {st['std']:.2f} "
              f"(95% CI {st['ci95_low']:.2f}-{st['ci95_high']:.2f})")
    if "paired_tests" in report:
        print("\n=== Paired significance (Full vs Baseline) ===")
        for m in METRICS:
            pt = report["paired_tests"][m]
            print(f"  {m:10s}: dMean={pt['mean_diff']:+.2f}  "
                  f"t-p={pt['paired_t_p']:.4g}  Wilcoxon-p={pt['wilcoxon_p']:.4g}")


if __name__ == "__main__":
    main()
