"""Ablation study (Table 7) + the reviewer-requested incremental sequence.

Trains each configuration on the SAME leakage-safe split and reports measured
Dice / IoU / Accuracy / F1 on the held-out test set:

  Swin-only (no ResUNet++)          -- seg_only_head
  Baseline (Swin + ResUNet++)       -- no attention, no dual-stream
  Swin + ResUNet++ + DPCA           -- attention only
  Swin + ResUNet++ + DPCA + Dual    -- Full Model
  Without DPCA / Without Dual-Stream -- single-component removals
  Without ADSI                      -- identical to Full (ADSI is post-hoc; see note)

    python scripts/04_ablation.py --data_root data/pearl_millet --out_dir runs/ablation
"""
import _bootstrap  # noqa: F401
import argparse
import copy
import os
import json
import pandas as pd

from asasan.cli import add_common_args, cfg_from_args
from asasan.pipeline import prepare_data, train_and_eval

CONFIGS = [
    # name, overrides
    ("Swin-only",                     dict(seg_only_head=True, use_attention=False, use_dual_stream=False)),
    ("Baseline (Swin+ResUNet++)",     dict(use_attention=False, use_dual_stream=False)),
    ("Swin+ResUNet+++DPCA",           dict(attention="dpca", use_attention=True, use_dual_stream=False)),
    ("Full Model",                    dict(attention="dpca", use_attention=True, use_dual_stream=True)),
    ("Without DPCA",                  dict(use_attention=False, use_dual_stream=True)),
    ("Without Dual-Stream",           dict(attention="dpca", use_attention=True, use_dual_stream=False)),
]


def main():
    ap = add_common_args(argparse.ArgumentParser())
    base = cfg_from_args(ap.parse_args())
    records, split = prepare_data(base, base.out_dir)

    rows = []
    for name, ov in CONFIGS:
        cfg = copy.deepcopy(base)
        for k, v in ov.items():
            setattr(cfg, k, v)
        sub = os.path.join(base.out_dir, name.replace(" ", "_").replace("/", "_"))
        print(f"\n########## {name} ##########")
        summary = train_and_eval(cfg, records, split, sub)
        s, c = summary["segmentation"], summary["classification"]
        rows.append({"Configuration": name, "Dice": round(s["dice"], 2), "IoU": round(s["iou"], 2),
                     "Accuracy": round(c["accuracy"], 2), "F1-score": round(c["macro_f1"], 2)})

    # ADSI is post-hoc: removing it cannot change these four metrics, so the
    # "Without ADSI" row equals the Full Model row (measured), by design.
    full = next(r for r in rows if r["Configuration"] == "Full Model")
    rows.append({**full, "Configuration": "Without ADSI (post-hoc; = Full on Dice/IoU/Acc/F1)"})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(base.out_dir, "ablation_table.csv"), index=False)
    with open(os.path.join(base.out_dir, "ablation_table.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("\n=== Ablation (measured) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
