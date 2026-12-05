"""Index the Roboflow folder export of the pearl millet classification dataset.

The raw export needs two clean-ups (DATA_FINDINGS.md, Finding 3):
  * a class folder named " Rust disease" (leading space) is merged into Rust;
  * a class folder named "Valid" (30 mislabelled images) is dropped.
Split folders of the export (train/valid/test) are ignored: the export's own
partition leaks augmented copies across splits, so the group-aware split in
``splits.py`` is applied to the pooled images instead.
"""
import os
from collections import Counter
from typing import List, Tuple

from .records import IMG_EXTS, Record, source_stem

CLASS_NAMES = ["Downy Mildew", "Rust", "Healthy"]
_SPLIT_DIRS = {"train", "valid", "val", "test"}


def canonical_class(folder: str):
    f = folder.strip().lower()
    if "downy" in f or "mildew" in f:
        return "Downy Mildew"
    if "rust" in f:
        return "Rust"
    if "healthy" in f:
        return "Healthy"
    return None                                  # "Valid" junk folder and anything unknown


def index_classification(root: str, verbose: bool = False) -> Tuple[List[Record], List[str]]:
    records, dropped = [], Counter()
    for dirpath, _, files in os.walk(root):
        folder = os.path.basename(dirpath)
        if folder.strip().lower() in _SPLIT_DIRS and folder == folder.strip():
            continue                             # a split folder, not a class folder
        imgs = sorted(f for f in files if f.lower().endswith(IMG_EXTS))
        if not imgs:
            continue
        name = canonical_class(folder)
        if name is None:
            dropped[folder] += len(imgs)
            continue
        rel = os.path.relpath(dirpath, root).replace("\\", "/")
        for fn in imgs:
            path = os.path.join(dirpath, fn)
            sid = f"{rel}/{os.path.splitext(fn)[0]}".replace(" ", "_")
            records.append(Record(sid, path, CLASS_NAMES.index(name), name,
                                  stem_group=source_stem(fn)))
    records.sort(key=lambda r: r.sample_id)
    if verbose and dropped:
        print(f"dropped folders: {dict(dropped)}")
    return records, list(CLASS_NAMES)
