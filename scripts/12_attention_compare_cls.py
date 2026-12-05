"""DPCA vs SE / ECA / CBAM / Coordinate Attention on the REAL classification
dataset, under identical settings (reviewer rev3 comment #5).

Reports Accuracy / macro-F1 + parameter count, GFLOPs, and inference latency.
Also includes a 'none' row = plain Swin classifier (the with/without-attention
ablation, reviewer rev3 comment #4 for the classification task).

    python scripts/12_attention_compare_cls.py --data_root data/pearl_millet_cls --out_dir runs/cls_attn
"""
import _bootstrap  # noqa: F401
import argparse
import copy
import os
import json
import pandas as pd
from asasan.cli import add_common_args, cfg_from_args
from asasan.pipeline_cls import prepare_cls_data, train_and_eval_cls
from asasan.models.classifier import SwinClassifier
from asasan.utils.profile import count_params, count_flops, measure_latency

MODULES = ["none", "dpca", "se", "eca", "cbam", "coord"]


def main():
    ap = add_common_args(argparse.ArgumentParser())
    base = cfg_from_args(ap.parse_args())
    records, split, class_names = prepare_cls_data(base, base.out_dir)

    rows = []
    for name in MODULES:
        cfg = copy.deepcopy(base)
        cfg.use_attention = (name != "none")
        cfg.attention = "dpca" if name == "none" else name
        sub = os.path.join(base.out_dir, name)
        print(f"\n########## attention = {name} ##########")
        summary = train_and_eval_cls(cfg, records, split, class_names, sub)
        c = summary["classification"]
        prof = SwinClassifier(cfg, len(class_names))
        lat = measure_latency(prof, cfg.img_size, device=cfg.device)
        rows.append({
            "Attention": name.upper(), "Accuracy": round(c["accuracy"], 2),
            "Precision": round(c["macro_precision"], 2), "Recall": round(c["macro_recall"], 2),
            "F1-score": round(c["macro_f1"], 2), "Params(M)": round(count_params(prof), 2),
            "GFLOPs": round(count_flops(prof, cfg.img_size), 2),
            "Latency(ms)": round(lat["latency_ms"], 2), "FPS": round(lat["fps"], 1),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(base.out_dir, "attention_comparison_cls.csv"), index=False)
    with open(os.path.join(base.out_dir, "attention_comparison_cls.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("\n=== Attention comparison (classification, measured) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
