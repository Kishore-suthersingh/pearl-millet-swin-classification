"""Channel-attention modules compared in Section 2.6. All take and return NCHW."""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


def _hidden(c, r):
    return max(8, c // r)


class DPCA(nn.Module):
    """Dual-pooling channel attention, Eqs. (4)-(7): s = sigmoid(MLP(GAP) + MLP(GMP))."""

    def __init__(self, c, r=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(c, _hidden(c, r), 1, bias=False), nn.ReLU(inplace=True),
                                 nn.Conv2d(_hidden(c, r), c, 1, bias=False))

    def forward(self, x):
        s = torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)) + self.mlp(F.adaptive_max_pool2d(x, 1)))
        return x * s


class SE(nn.Module):
    """Squeeze-and-excitation [22]: average pooling only."""

    def __init__(self, c, r=16):
        super().__init__()
        self.mlp = nn.Sequential(nn.Conv2d(c, _hidden(c, r), 1), nn.ReLU(inplace=True),
                                 nn.Conv2d(_hidden(c, r), c, 1))

    def forward(self, x):
        return x * torch.sigmoid(self.mlp(F.adaptive_avg_pool2d(x, 1)))


class ECA(nn.Module):
    """Efficient channel attention [24]: 1-D conv over the pooled channel vector."""

    def __init__(self, c, gamma=2, b=1):
        super().__init__()
        k = int(abs((math.log2(c) + b) / gamma))
        k = k if k % 2 else k + 1
        self.conv = nn.Conv1d(1, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        y = F.adaptive_avg_pool2d(x, 1).squeeze(-1).transpose(1, 2)    # (B,1,C)
        y = self.conv(y).transpose(1, 2).unsqueeze(-1)                  # (B,C,1,1)
        return x * torch.sigmoid(y)


class CBAM(nn.Module):
    """CBAM [23]: DPCA-style channel branch followed by a 7x7 spatial branch."""

    def __init__(self, c, r=16, k=7):
        super().__init__()
        self.channel = DPCA(c, r)
        self.spatial = nn.Conv2d(2, 1, k, padding=k // 2, bias=False)

    def forward(self, x):
        x = self.channel(x)
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.spatial(s))


class CoordAttention(nn.Module):
    """Coordinate attention [25]: direction-aware pooling along H and W."""

    def __init__(self, c, r=32):
        super().__init__()
        m = max(8, c // r)
        self.conv1 = nn.Sequential(nn.Conv2d(c, m, 1), nn.BatchNorm2d(m), nn.Hardswish())
        self.conv_h = nn.Conv2d(m, c, 1)
        self.conv_w = nn.Conv2d(m, c, 1)

    def forward(self, x):
        _, _, h, w = x.shape
        xh = x.mean(3, keepdim=True)                                    # (B,C,H,1)
        xw = x.mean(2, keepdim=True).transpose(2, 3)                    # (B,C,W,1)
        y = self.conv1(torch.cat([xh, xw], 2))
        yh, yw = torch.split(y, [h, w], 2)
        return x * torch.sigmoid(self.conv_h(yh)) * torch.sigmoid(self.conv_w(yw.transpose(2, 3)))


def build_attention(name: str, c: int, r: int = 16) -> nn.Module:
    name = (name or "none").lower()
    if name == "none":
        return nn.Identity()
    if name == "dpca":
        return DPCA(c, r)
    if name == "se":
        return SE(c, r)
    if name == "eca":
        return ECA(c)
    if name == "cbam":
        return CBAM(c, r)
    if name in ("coord", "ca"):
        return CoordAttention(c)
    raise ValueError(f"unknown attention module: {name}")
