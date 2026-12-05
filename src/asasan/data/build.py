"""Segmentation datasets in the ``images/ + masks/`` layout (PlantSeg, smoke test).

Mask values: 0 = background, k = lesion class k (1..num_disease_classes).
The image-level label of a record is its dominant lesion class (k - 1), or the
last class index ("Healthy") when the mask has no lesion pixels.
"""
import os
from typing import List, Sequence

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .augment import eval_transforms, train_transforms
from .records import IMG_EXTS, Record, source_stem

HEALTHY_LABEL = 2


def build_records(root: str) -> List[Record]:
    img_dir, msk_dir = os.path.join(root, "images"), os.path.join(root, "masks")
    names = ["Lesion class 1", "Lesion class 2", "Healthy"]
    records = []
    for fn in sorted(os.listdir(img_dir)):
        if not fn.lower().endswith(IMG_EXTS):
            continue
        stem = os.path.splitext(fn)[0]
        mpath = os.path.join(msk_dir, stem + ".png")
        if not os.path.exists(mpath):
            continue
        m = cv2.imread(mpath, cv2.IMREAD_GRAYSCALE)
        fg = m[m > 0]
        label = int(np.bincount(fg).argmax()) - 1 if fg.size else HEALTHY_LABEL
        records.append(Record(stem, os.path.join(img_dir, fn), label, names[label],
                              mask_path=mpath, stem_group=source_stem(fn)))
    return records


def subset(records: Sequence[Record], split: Sequence[str], name: str) -> List[Record]:
    return [r for r, s in zip(records, split) if s == name]


class SegDataset(Dataset):
    def __init__(self, records, img_size, train):
        self.records = list(records)
        self.tf = train_transforms(img_size) if train else eval_transforms(img_size)

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        rgb = cv2.cvtColor(cv2.imread(r.image_path), cv2.COLOR_BGR2RGB)
        mask = cv2.imread(r.mask_path, cv2.IMREAD_GRAYSCALE)
        if mask.shape != rgb.shape[:2]:
            mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
        out = self.tf(image=rgb, mask=mask)
        return {"image": out["image"], "seg": out["mask"].long(),
                "label": torch.tensor(r.label), "id": r.sample_id}


def make_loader(records, cfg, train: bool) -> DataLoader:
    return DataLoader(SegDataset(records, cfg.img_size, train), batch_size=cfg.batch_size,
                      shuffle=train, num_workers=cfg.num_workers, pin_memory=True,
                      drop_last=train and len(records) > cfg.batch_size)
