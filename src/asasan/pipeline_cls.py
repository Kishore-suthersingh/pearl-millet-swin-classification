"""Classification track end to end: index -> group split -> manifest -> train -> test."""
import json
import os

import cv2
import torch
from torch.utils.data import DataLoader, Dataset

from .data.augment import eval_transforms, train_transforms
from .data.classification import index_classification
from .data.splits import leakage_report, stratified_group_split_labeled, write_manifest
from .eval.evaluate_cls import evaluate_cls
from .models.classifier import SwinClassifier
from .train.engine_cls import fit_cls
from .utils.seed import seed_everything


class ClsDataset(Dataset):
    def __init__(self, records, img_size, train):
        self.records = list(records)
        self.tf = train_transforms(img_size) if train else eval_transforms(img_size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        rgb = cv2.cvtColor(cv2.imread(r.image_path), cv2.COLOR_BGR2RGB)
        return self.tf(image=rgb)["image"], torch.tensor(r.label)


def make_cls_loader(records, cfg, train: bool) -> DataLoader:
    return DataLoader(ClsDataset(records, cfg.img_size, train), batch_size=cfg.batch_size,
                      shuffle=train, num_workers=cfg.num_workers, pin_memory=True,
                      drop_last=train and len(records) > cfg.batch_size,
                      persistent_workers=cfg.num_workers > 0)


def _subset(records, split, name):
    return [r for r, s in zip(records, split) if s == name]


def prepare_cls_data(cfg, out_dir):
    seed_everything(cfg.seed)
    os.makedirs(out_dir, exist_ok=True)
    records, class_names = index_classification(cfg.data_root, verbose=True)
    labels = [r.label for r in records]
    split, labels, groups, hashes = stratified_group_split_labeled(records, labels, tuple(cfg.split),
                                                                   cfg.seed)
    df = write_manifest(records, split, labels, groups, hashes, os.path.join(out_dir, "manifest.csv"))
    report = leakage_report(df)
    with open(os.path.join(out_dir, "leakage_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print(f"split {report['split_counts']}  groups {report['n_groups']}  "
          f"leakage_free {report['leakage_free']}")
    return records, split, class_names


def train_and_eval_cls(cfg, records, split, class_names, out_dir):
    seed_everything(cfg.seed)
    cfg.out_dir = out_dir
    os.makedirs(out_dir, exist_ok=True)
    cfg.to_json(os.path.join(out_dir, "config.json"))
    with open(os.path.join(out_dir, "class_names.json"), "w") as f:
        json.dump(class_names, f)
    train = make_cls_loader(_subset(records, split, "train"), cfg, True)
    val = make_cls_loader(_subset(records, split, "val"), cfg, False)
    test = make_cls_loader(_subset(records, split, "test"), cfg, False)
    model = SwinClassifier(cfg, len(class_names))
    fit_cls(model, train, val, cfg)
    summary = evaluate_cls(model, test, class_names, cfg, out_dir)
    summary["n_train"], summary["n_val"] = len(train.dataset), len(val.dataset)
    with open(os.path.join(out_dir, "result.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary
