"""DPCA vs SE / ECA / CBAM / Coordinate Attention (reviewer rev3 comment #5).

Each module is trained under identical settings/split, then reported with
Dice / IoU / Accuracy / F1 plus parameter count, GFLOPs, and inference latency.

    python scripts/05_attention_compare.py --data_root data/pearl_millet --out_dir runs/attn
"""
import _bootstrap  # noqa: F401
import argparse
import copy
import os
import json
import pandas as pd

from asasan.cli import add_common_args, cfg_from_args
from asasan.pipeline import prepare_data, train_and_eval
from asasan.models.asasan import ASASAN
from asasan.utils.profile import count_params, count_flops, measure_latency

MODULES = ["dpca", "se", "eca", "cbam", "coord"]


def main():
    ap = add_common_args(argparse.ArgumentParser())
    base = cfg_from_args(ap.parse_args())
    records, split = prepare_data(base, base.out_dir)

    rows = []
    for name in MODULES:
        cfg = copy.deepcopy(base)
        cfg.attention = name
        cfg.use_attention = True
        cfg.use_dual_stream = True
        sub = os.path.join(base.out_dir, name)
        print(f"\n########## attention = {name} ##########")
        summary = train_and_eval(cfg, records, split, sub)
        s, c = summary["segmentation"], summary["classification"]

        prof_model = ASASAN(cfg)
        params = count_params(prof_model)
        flops = count_flops(prof_model, cfg.img_size, device="cpu")
        lat = measure_latency(prof_model, cfg.img_size, device=cfg.device)
        rows.append({
            "Attention": name.upper(), "Dice": round(s["dice"], 2), "IoU": round(s["iou"], 2),
            "Accuracy": round(c["accuracy"], 2), "F1-score": round(c["macro_f1"], 2),
            "Params(M)": round(params, 2), "GFLOPs": round(flops, 2),
            "Latency(ms)": round(lat["latency_ms"], 2), "FPS": round(lat["fps"], 1),
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(base.out_dir, "attention_comparison.csv"), index=False)
    with open(os.path.join(base.out_dir, "attention_comparison.json"), "w") as f:
        json.dump(rows, f, indent=2)
    print("\n=== Attention module comparison (measured) ===")
    print(df.to_string(index=False))


if __name__ == "__main__":
    main()
