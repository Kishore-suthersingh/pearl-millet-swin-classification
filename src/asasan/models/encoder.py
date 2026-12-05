"""Swin-T encoder (Section 2.5) returning the four stage outputs as NCHW."""
import timm
import torch.nn as nn


class SwinEncoder(nn.Module):
    def __init__(self, name="swin_tiny_patch4_window7_224", pretrained=True, img_size=224):
        super().__init__()
        self.body = timm.create_model(name, pretrained=pretrained, features_only=True,
                                      out_indices=(0, 1, 2, 3), img_size=img_size)
        self.channels = self.body.feature_info.channels()            # [96, 192, 384, 768]

    def forward(self, x):
        # timm returns NHWC feature maps for Swin
        return [f.permute(0, 3, 1, 2).contiguous() for f in self.body(x)]
