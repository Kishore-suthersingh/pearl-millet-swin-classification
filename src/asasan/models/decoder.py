"""ResUNet++ decoder (Section 2.7): residual units + SE recalibration, same-scale
skip connections (Eq. 10), and per-level heads for deep supervision (Eq. 11)."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .attention import SE


class ResUnit(nn.Module):
    """F_res = F_in + F(F_in), F = two 3x3 conv-BN-ReLU, followed by SE (Eqs. 8-9)."""

    def __init__(self, cin, cout):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False), nn.BatchNorm2d(cout))
        self.skip = nn.Identity() if cin == cout else nn.Sequential(
            nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))
        self.se = SE(cout, 8)

    def forward(self, x):
        return self.se(F.relu(self.skip(x) + self.body(x), inplace=True))


class ResUNetPPDecoder(nn.Module):
    def __init__(self, enc_channels, num_classes, widths=(256, 128, 64, 32)):
        super().__init__()
        c1, c2, c3, c4 = enc_channels                                  # 96, 192, 384, 768
        self.bridge = ResUnit(c4, widths[0])
        self.up3 = ResUnit(widths[0] + c3, widths[1])                  # 1/16
        self.up2 = ResUnit(widths[1] + c2, widths[2])                  # 1/8
        self.up1 = ResUnit(widths[2] + c1, widths[3])                  # 1/4
        self.final = ResUnit(widths[3], widths[3])                     # full resolution
        self.heads = nn.ModuleList([nn.Conv2d(w, num_classes, 1) for w in
                                    (widths[3], widths[3], widths[2], widths[1])])
        self.out_channels = widths[3]

    @staticmethod
    def _up_cat(x, skip):
        return torch.cat([F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False),
                          skip], 1)

    def forward(self, feats, out_size):
        f1, f2, f3, f4 = feats
        d3 = self.up3(self._up_cat(self.bridge(f4), f3))
        d2 = self.up2(self._up_cat(d3, f2))
        d1 = self.up1(self._up_cat(d2, f1))
        d0 = self.final(F.interpolate(d1, size=out_size, mode="bilinear", align_corners=False))
        logits = [self.heads[0](d0)] + [
            F.interpolate(h(d), size=out_size, mode="bilinear", align_corners=False)
            for h, d in zip(self.heads[1:], (d1, d2, d3))]
        return logits, d0                                              # logits[0] = full-res output
