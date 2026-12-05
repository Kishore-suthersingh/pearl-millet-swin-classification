"""Pixel metrics accumulated over the whole test subset (Eq. 18).

Dice and IoU are for the lesion foreground (every non-background class merged);
mIoU is the mean per-class IoU including background."""
import torch


class SegMeter:
    def __init__(self, num_classes):
        self.k = num_classes
        self.conf = torch.zeros(num_classes, num_classes, dtype=torch.long)

    def update(self, pred, target):
        idx = (target.flatten() * self.k + pred.flatten()).cpu()
        self.conf += torch.bincount(idx, minlength=self.k ** 2).view(self.k, self.k)

    def summary(self):
        c = self.conf.double()
        tp_fg = c[1:, 1:].sum()
        fp_fg = c[0, 1:].sum()
        fn_fg = c[1:, 0].sum()
        dice = 2 * tp_fg / (2 * tp_fg + fp_fg + fn_fg).clamp_min(1)
        iou = tp_fg / (tp_fg + fp_fg + fn_fg).clamp_min(1)
        per = torch.diag(c) / (c.sum(0) + c.sum(1) - torch.diag(c)).clamp_min(1)
        return {"dice": 100 * dice.item(), "iou": 100 * iou.item(), "miou": 100 * per.mean().item(),
                "pixel_acc": 100 * (torch.diag(c).sum() / c.sum().clamp_min(1)).item(),
                "per_class_iou": [100 * v for v in per.tolist()]}


def per_image_dice(pred, target):
    p, t = pred > 0, target > 0
    inter = (p & t).sum().item()
    denom = p.sum().item() + t.sum().item()
    return 100.0 if denom == 0 else 200.0 * inter / denom
