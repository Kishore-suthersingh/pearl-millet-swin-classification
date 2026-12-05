"""Segmentation track end to end (PlantSeg / smoke test): records -> group split
-> manifest -> train -> held-out test."""
import json
import os

from .data.build import build_records, make_loader, subset
from .data.splits import leakage_report, stratified_group_split, write_manifest
from .eval.evaluate import evaluate_test
from .models.asasan import ASASAN
from .train.engine import fit
from .utils.seed import seed_everything


def prepare_data(cfg, out_dir):
    seed_everything(cfg.seed)
    os.makedirs(out_dir, exist_ok=True)
    records = build_records(cfg.data_root)
    split, labels, groups, hashes = stratified_group_split(records, tuple(cfg.split), cfg.seed)
    df = write_manifest(records, split, labels, groups, hashes, os.path.join(out_dir, "manifest.csv"))
    report = leakage_report(df)
    with open(os.path.join(out_dir, "leakage_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"split {report['split_counts']}  groups {report['n_groups']}  "
          f"leakage_free {report['leakage_free']}")
    return records, split


def train_and_eval(cfg, records, split, out_dir):
    seed_everything(cfg.seed)
    cfg.out_dir = out_dir
    os.makedirs(out_dir, exist_ok=True)
    cfg.to_json(os.path.join(out_dir, "config.json"))
    train = make_loader(subset(records, split, "train"), cfg, True)
    val = make_loader(subset(records, split, "val"), cfg, False)
    test = make_loader(subset(records, split, "test"), cfg, False)
    model = ASASAN(cfg)
    fit(model, train, val, cfg)
    summary = evaluate_test(model, test, cfg, out_dir)
    summary["n_train"], summary["n_val"] = len(train.dataset), len(val.dataset)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary
