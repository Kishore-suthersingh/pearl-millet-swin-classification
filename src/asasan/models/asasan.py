"""Segmentation track (Figure 4b): Swin-T with attention after every stage,
ResUNet++ decoder, and an optional dual-stream classification head."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import build_attention
from .decoder import ResUNetPPDecoder
from .encoder import SwinEncoder


class DualStreamHead(nn.Module):
    """Global stream (stage-4 GAP) + local stream (lesion-probability-weighted
    pooling of decoder features), fused by a learned cross-modal gate."""

    def __init__(self, c_global, c_local, num_classes, dropout=0.2, dual=True):
        super().__init__()
        self.dual = dual
        d = 256
        self.g = nn.Linear(c_global, d)
        if dual:
            self.l = nn.Linear(c_local, d)
            self.gate = nn.Sequential(nn.Linear(2 * d, d), nn.Sigmoid())
        self.out = nn.Sequential(nn.ReLU(inplace=True), nn.Dropout(dropout), nn.Linear(d, num_classes))

    def forward(self, f_global, f_local=None, lesion_prob=None):
        g = self.g(f_global.mean((2, 3)))
        if not self.dual:
            return self.out(g)
        w = lesion_prob.unsqueeze(1)
        l = self.l((f_local * w).sum((2, 3)) / w.sum((2, 3)).clamp_min(1e-6))
        a = self.gate(torch.cat([g, l], 1))
        return self.out(a * g + (1 - a) * l)


class ASASAN(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.num_seg = cfg.num_disease_classes + 1
        self.encoder = SwinEncoder(cfg.backbone, cfg.pretrained, cfg.img_size)
        chs = self.encoder.channels
        name = cfg.attention if cfg.use_attention else "none"
        self.attn = nn.ModuleList([build_attention(name, c, cfg.reduction) for c in chs])
        if cfg.seg_only_head:
            self.decoder = None
            self.seg_head = nn.Conv2d(chs[-1], self.num_seg, 1)
            c_local = chs[-1]
        else:
            self.decoder = ResUNetPPDecoder(chs, self.num_seg)
            c_local = self.decoder.out_channels
        self.cls_head = DualStreamHead(chs[-1], c_local, len(cfg.class_names), cfg.dropout,
                                       dual=cfg.use_dual_stream)

    def forward(self, x):
        size = x.shape[-2:]
        feats = [a(f) for a, f in zip(self.attn, self.encoder(x))]
        if self.decoder is None:
            seg = F.interpolate(self.seg_head(feats[-1]), size=size, mode="bilinear", align_corners=False)
            aux, local = [seg], feats[-1]
        else:
            aux, local = self.decoder(feats, size)
            seg = aux[0]
        lesion_prob = None
        if self.cls_head.dual:
            p = 1 - torch.softmax(seg.float(), 1)[:, 0]
            lesion_prob = F.interpolate(p.unsqueeze(1), size=local.shape[-2:], mode="bilinear",
                                        align_corners=False).squeeze(1).detach().to(local.dtype)
        return {"seg": seg, "aux": aux, "cls": self.cls_head(feats[-1], local, lesion_prob)}
