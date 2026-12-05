"""Leakage-controlled, stratified group splits (Section 2.2).

Groups: images sharing a Roboflow source stem (all augmented copies of one
photograph) are joined, and so are images whose 8x8 average hash is identical
(near-duplicates under resizing / re-encoding). Union-find over both relations
gives the group of each image; whole groups are then allocated to subsets with
``StratifiedGroupKFold``, so no group and no hash can occur in two subsets.
"""
from collections import Counter
from typing import Dict, List, Sequence, Tuple

import cv2
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .records import Record

SPLITS = ("train", "val", "test")


def record_label(r: Record) -> int:
    return r.label


def average_hash(path: str, size: int = 8) -> str:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        return f"unreadable:{path}"
    small = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32)
    bits = (small > small.mean()).flatten()
    return "%0*x" % (size * size // 4, int("".join("1" if b else "0" for b in bits), 2))


class _UnionFind:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, i):
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def build_groups(records: Sequence[Record]) -> Tuple[List[int], List[str]]:
    hashes = [average_hash(r.image_path) for r in records]
    uf = _UnionFind(len(records))
    first: Dict[Tuple[str, str], int] = {}
    for i, r in enumerate(records):
        for key in (("stem", r.stem_group or r.sample_id), ("hash", hashes[i])):
            if key in first:
                uf.union(first[key], i)
            else:
                first[key] = i
    roots = [uf.find(i) for i in range(len(records))]
    remap = {r: k for k, r in enumerate(dict.fromkeys(roots))}
    return [remap[r] for r in roots], hashes


def _group_labels(labels, groups):
    """Majority label of each group, used for stratification."""
    per = {}
    for l, g in zip(labels, groups):
        per.setdefault(g, Counter())[l] += 1
    return {g: c.most_common(1)[0][0] for g, c in per.items()}


def stratified_group_split_labeled(records, labels, ratios=(0.8, 0.1, 0.1), seed=42):
    """Return (split, labels, groups, hashes); split[i] in {'train','val','test'}."""
    groups, hashes = build_groups(records)
    labels = list(labels)
    # 1/test_frac folds: fold 0 -> test, fold 1 -> val, the rest -> train.
    n_folds = int(round(1.0 / ratios[2]))
    gl = _group_labels(labels, groups)
    strat = [gl[g] for g in groups]
    sgkf = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    fold_of = np.empty(len(records), dtype=int)
    for k, (_, idx) in enumerate(sgkf.split(np.zeros(len(records)), strat, groups)):
        fold_of[idx] = k
    n_val_folds = max(1, int(round(ratios[1] * n_folds)))
    split = ["test" if f == 0 else "val" if f <= n_val_folds else "train" for f in fold_of]
    return split, labels, groups, hashes


def stratified_group_split(records, ratios=(0.8, 0.1, 0.1), seed=42):
    return stratified_group_split_labeled(records, [record_label(r) for r in records], ratios, seed)


def kfold_group_splits_labeled(records, labels, k=5, seed=42):
    """Return (folds, labels, groups); folds = [(train_idx, test_idx), ...]."""
    groups, _ = build_groups(records)
    labels = list(labels)
    gl = _group_labels(labels, groups)
    strat = [gl[g] for g in groups]
    sgkf = StratifiedGroupKFold(n_splits=k, shuffle=True, random_state=seed)
    folds = [(tr.tolist(), te.tolist()) for tr, te in sgkf.split(np.zeros(len(records)), strat, groups)]
    return folds, labels, groups


def kfold_group_splits(records, k=5, seed=42):
    return kfold_group_splits_labeled(records, [record_label(r) for r in records], k, seed)


def holdout_val_labeled(records, labels, frac=0.1, seed=42):
    """Group-aware validation hold-out inside a training fold -> (train_idx, val_idx)."""
    groups, _ = build_groups(records)
    gl = _group_labels(labels, groups)
    strat = [gl[g] for g in groups]
    sgkf = StratifiedGroupKFold(n_splits=int(round(1 / frac)), shuffle=True, random_state=seed)
    tr, va = next(sgkf.split(np.zeros(len(records)), strat, groups))
    return tr.tolist(), va.tolist()


def holdout_val(records, frac=0.1, seed=42):
    return holdout_val_labeled(records, [record_label(r) for r in records], frac, seed)


def write_manifest(records, split, labels, groups, hashes, path) -> pd.DataFrame:
    df = pd.DataFrame({
        "sample_id": [r.sample_id for r in records],
        "image_path": [r.image_path for r in records],
        "label": labels,
        "cls_name": [r.class_name for r in records],
        "split": split,
        "group": groups,
        "ahash": hashes,
    })
    df.to_csv(path, index=False)
    return df


def leakage_report(df: pd.DataFrame) -> dict:
    def crossing(col):
        return int((df.groupby(col)["split"].nunique() > 1).sum())

    counts = {s: int((df["split"] == s).sum()) for s in SPLITS}
    per_class = {s: df[df["split"] == s]["cls_name"].value_counts().to_dict() for s in SPLITS}
    g_cross, h_cross = crossing("group"), crossing("ahash")
    return {
        "n_samples": int(len(df)),
        "n_groups": int(df["group"].nunique()),
        "split_counts": counts,
        "per_class_counts": per_class,
        "groups_in_multiple_splits": g_cross,
        "hashes_in_multiple_splits": h_cross,
        "leakage_free": g_cross == 0 and h_cross == 0,
    }
