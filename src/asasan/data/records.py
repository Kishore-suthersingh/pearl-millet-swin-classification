"""Sample record shared by the classification and segmentation datasets."""
import os
import re
from dataclasses import dataclass
from typing import Optional

IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp")

# Roboflow names exported files "<original>_<ext>.rf.<hash>.<ext>"; every
# augmented copy of one source photograph shares the "<original>" part.
_RF = re.compile(r"(_(jpe?g|png|bmp))?\.rf\.[0-9a-f]+$", re.I)


@dataclass
class Record:
    sample_id: str
    image_path: str
    label: int
    class_name: str
    mask_path: Optional[str] = None
    stem_group: str = ""


def source_stem(path: str) -> str:
    """Filename stem with Roboflow's export suffix and augmentation hash removed."""
    stem = os.path.splitext(os.path.basename(path))[0]
    return _RF.sub("", stem).lower()
