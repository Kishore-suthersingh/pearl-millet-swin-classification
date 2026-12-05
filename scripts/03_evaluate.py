"""Evaluate a saved checkpoint on the held-out test split (no training).

    python scripts/03_evaluate.py --run_dir runs/full_model --data_root data/pearl_millet
"""
import _bootstrap  # noqa: F401
import argparse
import os
import torch

from asasan.config import Config
from asasan.utils.seed import seed_everything
from asasan.data.build import build_records, make_loader, subset
from asasan.data.splits import stratified_group_split
from asasan.models.asasan import ASASAN
from asasan.eval.evaluate import evaluate_test


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--data_root", default="data/pearl_millet")
    ap.add_argument("--out_dir", default=None)
    args = ap.parse_args()

    cfg = Config.from_json(os.path.join(args.run_dir, "config.json"))
    cfg.data_root = args.data_root
    out_dir = args.out_dir or os.path.join(args.run_dir, "eval")
    seed_everything(cfg.seed)

    records = build_records(cfg.data_root)
    split, *_ = stratified_group_split(records, tuple(cfg.split), cfg.seed)
    test_loader = make_loader(subset(records, split, "test"), cfg, train=False)

    model = ASASAN(cfg)
    model.load_state_dict(torch.load(os.path.join(args.run_dir, "best.pt"), map_location=cfg.device))
    summary = evaluate_test(model, test_loader, cfg, out_dir)
    print(f"Test summary written to {out_dir}/test_summary.json")
    print(summary["segmentation"], summary["classification"]["accuracy"])


if __name__ == "__main__":
    main()
