"""Single configuration object shared by every script; saved as config.json per run."""
import json
from dataclasses import asdict, dataclass, field
from typing import List

import torch


@dataclass
class Config:
    # data / io
    data_root: str = "data/pearl_millet_cls"
    out_dir: str = "runs/cls_full"
    split: List[float] = field(default_factory=lambda: [0.8, 0.1, 0.1])
    num_workers: int = 2

    # model
    backbone: str = "swin_tiny_patch4_window7_224"
    pretrained: bool = True
    attention: str = "dpca"               # dpca | se | eca | cbam | coord
    use_attention: bool = True
    reduction: int = 16                   # MLP reduction ratio r of the attention modules
    use_dual_stream: bool = True          # segmentation model only
    seg_only_head: bool = False           # segmentation model only: drop the ResUNet++ decoder
    num_disease_classes: int = 2          # lesion classes in the mask (background excluded)
    class_names: List[str] = field(default_factory=lambda: ["Downy Mildew", "Rust", "Healthy"])
    seg_class_names: List[str] = field(default_factory=lambda: ["background", "Downy Mildew", "Rust"])
    dropout: float = 0.2

    # optimisation
    img_size: int = 224
    batch_size: int = 16
    epochs: int = 15
    lr: float = 1e-4
    weight_decay: float = 1e-4
    early_stop_patience: int = 0          # 0 = no early stopping (best-on-validation kept)
    amp: bool = True
    seed: int = 42
    deep_supervision_weights: List[float] = field(default_factory=lambda: [1.0, 0.5, 0.25, 0.125])
    seg_loss_weight: float = 1.0
    cls_loss_weight: float = 1.0

    # severity (post-hoc, Section 2.8)
    adsi_weights: List[float] = field(default_factory=lambda: [0.40, 0.25, 0.20, 0.15])
    adsi_thresholds: List[float] = field(default_factory=lambda: [0.2, 0.5, 0.8])

    device: str = "cuda" if torch.cuda.is_available() else "cpu"

    def to_json(self, path: str) -> None:
        with open(path, "w") as f:
            json.dump(asdict(self), f, indent=2)

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path) as f:
            d = json.load(f)
        cfg = cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})
        if cfg.device == "cuda" and not torch.cuda.is_available():
            cfg.device = "cpu"
        return cfg
