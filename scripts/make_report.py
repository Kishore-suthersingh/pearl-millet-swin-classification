"""Consolidate measured run outputs into ready-to-paste manuscript tables.

Reads whatever runs exist and writes reports/manuscript_tables.md with the real
numbers for Table 1 (dataset), Table 3/3a (classification + confusion matrix),
Table 5 (overall), the ablation + attention comparison, and the k-fold CV +
significance. Missing runs are skipped with a note, so this can be run at any
point during the experiment sweep.

    python scripts/make_report.py --data_root data/pearl_millet_cls
"""
import _bootstrap  # noqa: F401
import argparse
import os
import json
import collections
import pandas as pd

from asasan.data.classification import index_classification


def _load_json(p):
    return json.load(open(p)) if os.path.exists(p) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/pearl_millet_cls")
    ap.add_argument("--runs", default="runs")
    ap.add_argument("--out", default="reports/manuscript_tables.md")
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    L = []
    def w(s=""): L.append(s)

    w("# Measured results for the manuscript\n")
    w("_All values below are computed from real held-out predictions by "
      "`scripts/*`. Regenerate with `python scripts/make_report.py`._\n")

    # ---- Table 1: dataset ----
    recs, names = index_classification(args.data_root)
    counts = collections.Counter(r.class_name for r in recs)
    w("## Table 1 — Dataset summary (REAL)\n")
    w("| Class | Image Count |")
    w("|---|---|")
    for n in names:
        w(f"| {n} | {counts.get(n, 0)} |")
    w(f"| **Total** | **{len(recs)}** |")
    w("")

    # ---- classification full run ----
    full = _load_json(os.path.join(args.runs, "cls_full", "classification_report.json"))
    if full:
        w("## Table 3 — Class-wise classification metrics (REAL, held-out test)\n")
        w("| Class | Precision (%) | Recall (%) | F1-score (%) | Support |")
        w("|---|---|---|---|---|")
        for cn, m in full["per_class"].items():
            w(f"| {cn} | {m['precision']:.1f} | {m['recall']:.1f} | {m['f1']:.1f} | {m['support']} |")
        w(f"\nOverall accuracy **{full['accuracy']:.2f}%**, macro "
          f"P/R/F1 {full['macro_precision']:.1f}/{full['macro_recall']:.1f}/{full['macro_f1']:.1f}%.\n")
        w("## Table 3a — Confusion matrix (REAL, held-out test)\n")
        cm = full["confusion_matrix"]
        w("| actual \\\\ pred | " + " | ".join(names) + " |")
        w("|" + "---|" * (len(names) + 1))
        for i, row in enumerate(cm):
            w(f"| {names[i]} | " + " | ".join(str(v) for v in row) + " |")
        w("")
        w("## Figure 14 — AUC (one-vs-rest)\n")
        for cn, a in full["auc"].items():
            w(f"- {cn}: AUC = {a:.3f}")
        w("")
        w("## Table 5 — Overall classification metrics (REAL)\n")
        w("| Metric | Value (%) |")
        w("|---|---|")
        for k, lab in [("accuracy", "Accuracy"), ("macro_precision", "Precision"),
                       ("macro_recall", "Recall"), ("macro_f1", "F1-score")]:
            w(f"| {lab} | {full[k]:.2f} |")
        w("")
    else:
        w("_(cls_full run not found — run scripts/10_train_cls.py)_\n")

    # ---- attention comparison / ablation ----
    ac = os.path.join(args.runs, "cls_attn", "attention_comparison_cls.csv")
    if os.path.exists(ac):
        df = pd.read_csv(ac)
        w("## Table 7 / Table 8 — Attention ablation & comparison (REAL)\n")
        w("_'NONE' row = plain Swin classifier (with/without-attention ablation); "
          "other rows = DPCA vs SE/ECA/CBAM/Coordinate under identical settings._\n")
        w("| " + " | ".join(df.columns) + " |")
        w("|" + "---|" * len(df.columns))
        for _, r in df.iterrows():
            w("| " + " | ".join(str(v) for v in r.values) + " |")
        w("")
    else:
        w("_(cls_attn run not found — run scripts/12_attention_compare_cls.py)_\n")

    # ---- k-fold ----
    kf = _load_json(os.path.join(args.runs, "cls_kfold", "kfold_report_cls.json"))
    if kf:
        w("## Cross-validation — 5-fold DPCA classifier (REAL)\n")
        w("| Metric | Mean ± SD | 95% CI |")
        w("|---|---|---|")
        for m, st in kf["dpca"].items():
            w(f"| {m} | {st['mean']:.2f} ± {st['std']:.2f} | "
              f"[{st['ci95_low']:.2f}, {st['ci95_high']:.2f}] |")
        if "paired_tests" in kf:
            w("\n**Paired significance (DPCA vs plain Swin):**\n")
            for m, pt in kf["paired_tests"].items():
                w(f"- {m}: Δmean={pt['mean_diff']:+.2f}, paired-t p={pt['paired_t_p']:.4g}, "
                  f"Wilcoxon p={pt['wilcoxon_p']:.4g}")
        w("")
    else:
        w("_(cls_kfold run not found — run scripts/13_kfold_cls.py)_\n")

    open(args.out, "w", encoding="utf-8").write("\n".join(L))
    print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
