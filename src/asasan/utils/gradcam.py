"""Grad-CAM [32] on any module's output (the attention module after the last Swin stage)."""
import cv2
import numpy as np
import torch
import torch.nn.functional as F


class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.acts = None
        target_layer.register_forward_hook(self._hook)

    def _hook(self, _m, _inp, out):
        out.retain_grad() if out.requires_grad else None
        self.acts = out

    def __call__(self, x, class_idx=None):
        self.model.eval()
        x = x.requires_grad_(True)
        with torch.enable_grad():
            out = self.model(x)
            logits = out["cls"] if isinstance(out, dict) else out
            if class_idx is None:
                class_idx = int(logits.argmax(1)[0])
            self.model.zero_grad(set_to_none=True)
            logits[0, class_idx].backward()
        a, g = self.acts.detach(), self.acts.grad.detach()
        cam = F.relu((g.mean((2, 3), keepdim=True) * a).sum(1, keepdim=True))
        cam = F.interpolate(cam, size=x.shape[-2:], mode="bilinear", align_corners=False)[0, 0]
        cam = cam - cam.min()
        return (cam / cam.max().clamp_min(1e-8)).cpu().numpy()


def overlay(rgb: np.ndarray, heat: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    colour = cv2.cvtColor(cv2.applyColorMap((heat * 255).astype(np.uint8), cv2.COLORMAP_JET),
                          cv2.COLOR_BGR2RGB)
    return (alpha * colour + (1 - alpha) * rgb).astype(np.uint8)
