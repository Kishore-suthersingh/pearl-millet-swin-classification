"""5-fold cross-validation on the REAL classification dataset with mean +/- std,
95% CI, and paired significance tests (reviewer rev3 comment #6).

Runs stratified, group-safe k-fold for the DPCA classifier and, optionally, for
the plain Swin classifier (attention='none') to provide a paired comparison.

    python scripts/13_kfold_cls.py --data_root data/pearl_millet_cls --out_dir runs/cls_kfold \
        --folds 5 --compare none
"""
import _bootstrap  # noqa: F401
import argparse
import copy
import os
import json

from asasan.cli import add_common_args, cfg_from_args
from asasan.config import Config
from asasan.utils.seed import seed_everything
from asasan.data.classification import index_classification
from asasan.data.splits import kfold_group_splits_labeled, holdout_val_labeled
from asasan.pipeline_cls import make_cls_loader
from asasan.models.classifier import SwinClassifier
from asasan.train.engine_cls import fit_cls
from asasan.eval.evaluate_cls import evaluate_cls
from asasan.eval.stats import summarize, paired_tests

METRICS = ["accuracy", "macro_precision", "macro_recall", "macro_f1"]


def run_config(cfg: Config, records, labels, folds, class_names, tag, out_dir):
    per_fold = {m: [] for m in METRICS}
    for fi, (tr_idx, te_idx) in enumerate(folds):
        seed_everything(cfg.seed + fi)
        tr = [records[i] for i in tr_idx]
        tr_labels = [labels[i] for i in tr_idx]
        te = [records[i] for i in te_idx]
        sub_tr, sub_va = holdout_val_labeled(tr, tr_labels, 0.1, cfg.seed + fi)
        train_loader = make_cls_loader([tr[i] for i in sub_tr], cfg, True)
        val_loader = make_cls_loader([tr[i] for i in sub_va], cfg, False)
        test_loader = make_cls_loader(te, cfg, False)

        cfg.out_dir = os.path.join(out_dir, f"{tag}_fold{fi}")
        model = SwinClassifier(cfg, len(class_names))
        fit_cls(model, train_loader, val_loader, cfg, log_fn=lambda s: print(f"  [{tag} f{fi}] {s}"))
        c = evaluate_cls(model, test_loader, class_names, cfg, cfg.out_dir)["classification"]
        for m in METRICS:
            per_fold[m].append(c[m])
        print(f"  {tag} fold {fi}: " + "  ".join(f"{m}={c[m]:.2f}" for m in METRICS))
    return per_fold


def main():
    ap = add_common_args(argparse.ArgumentParser())
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--compare", default="none", choices=["skip", "none"])
    args = ap.parse_args()
    base = cfg_from_args(args)
    seed_everything(base.seed)

    records, class_names = index_classification(base.data_root)
    labels = [r.label for r in records]
    folds, _, _ = kfold_group_splits_labeled(records, labels, args.folds, base.seed)
    os.makedirs(base.out_dir, exist_ok=True)

    full = copy.deepcopy(base); full.use_attention = True; full.attention = "dpca"
    full_folds = run_config(full, records, labels, folds, class_names, "dpca", base.out_dir)
    report = {"folds": args.folds, "classes": class_names,
              "dpca": {m: summarize(full_folds[m]) for m in METRICS},
              "dpca_per_fold": full_folds}

    if args.compare == "none":
        bl = copy.deepcopy(base); bl.use_attention = False
        bl_folds = run_config(bl, records, labels, folds, class_names, "plain", base.out_dir)
        report["plain_swin"] = {m: summarize(bl_folds[m]) for m in METRICS}
        report["plain_swin_per_fold"] = bl_folds
        report["paired_tests"] = {m: paired_tests(full_folds[m], bl_folds[m]) for m in METRICS}

    with open(os.path.join(base.out_dir, "kfold_report_cls.json"), "w") as f:
        json.dump(report, f, indent=2)

    print("\n=== 5-fold CV (DPCA classifier, measured) ===")
    for m in METRICS:
        st = report["dpca"][m]
        print(f"  {m:16s}: {st['mean']:.2f} +/- {st['std']:.2f} "
              f"(95% CI {st['ci95_low']:.2f}-{st['ci95_high']:.2f})")
    if "paired_tests" in report:
        print("\n=== Paired significance (DPCA vs plain Swin) ===")
        for m in METRICS:
            pt = report["paired_tests"][m]
            print(f"  {m:16s}: dMean={pt['mean_diff']:+.2f}  t-p={pt['paired_t_p']:.4g}  "
                  f"Wilcoxon-p={pt['wilcoxon_p']:.4g}")


if __name__ == "__main__":
    main()
