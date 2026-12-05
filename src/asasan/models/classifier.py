"""Classification track (Figure 4a): Swin-T -> channel attention -> softmax head."""
import torch.nn as nn

from .attention import build_attention
from .encoder import SwinEncoder


class SwinClassifier(nn.Module):
    def __init__(self, cfg, num_classes: int):
        super().__init__()
        self.encoder = SwinEncoder(cfg.backbone, cfg.pretrained, cfg.img_size)
        c = self.encoder.channels[-1]
        # Identity for the plain-Swin variant, so Grad-CAM can always hook self.attn.
        self.attn = build_attention(cfg.attention if cfg.use_attention else "none", c, cfg.reduction)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.head = nn.Sequential(nn.Flatten(), nn.LayerNorm(c), nn.Dropout(cfg.dropout),
                                  nn.Linear(c, num_classes))

    def forward(self, x):
        f = self.attn(self.encoder(x)[-1])
        return self.head(self.pool(f))
