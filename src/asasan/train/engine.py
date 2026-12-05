"""Training loop for the segmentation track: Eq. (11) loss on every decoder
level plus cross-entropy on the classification head; early stopping on
validation lesion Dice."""
import json
import os
import time

import torch
import torch.nn.functional as F

from .losses import seg_loss
from ..eval.seg_metrics import SegMeter


@torch.no_grad()
def _validate(model, loader, cfg):
    model.eval()
    meter = SegMeter(cfg.num_disease_classes + 1)
    for b in loader:
        with torch.autocast(device_type=cfg.device.split(":")[0], enabled=cfg.amp and cfg.device != "cpu"):
            out = model(b["image"].to(cfg.device, non_blocking=True))
        meter.update(out["seg"].argmax(1), b["seg"].to(cfg.device))
    return meter.summary()["dice"]


def fit(model, train_loader, val_loader, cfg, log_fn=print):
    os.makedirs(cfg.out_dir, exist_ok=True)
    model.to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    use_amp = cfg.amp and cfg.device != "cpu"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    ckpt = os.path.join(cfg.out_dir, "best.pt")
    best, best_ep, stale, history = -1.0, -1, 0, []
    for ep in range(1, cfg.epochs + 1):
        model.train()
        t0, tl, n = time.time(), 0.0, 0
        for b in train_loader:
            x = b["image"].to(cfg.device, non_blocking=True)
            y, lab = b["seg"].to(cfg.device), b["label"].to(cfg.device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=cfg.device.split(":")[0], enabled=use_amp):
                out = model(x)
            loss = (cfg.seg_loss_weight * seg_loss(out["aux"], y, cfg.deep_supervision_weights)
                    + cfg.cls_loss_weight * F.cross_entropy(out["cls"].float(), lab))
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(x)
            n += len(x)
        sched.step()
        vdice = _validate(model, val_loader, cfg)
        history.append({"epoch": ep, "train_loss": tl / max(n, 1), "val_dice": vdice,
                        "sec": time.time() - t0})
        improved = vdice > best
        if improved:
            best, best_ep, stale = vdice, ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            stale += 1
        log_fn(f"ep {ep:02d} train_loss {tl / max(n, 1):.4f} val_dice {vdice:.2f} "
               f"{'*' if improved else ''} ({time.time() - t0:.0f}s)")
        if cfg.early_stop_patience and stale >= cfg.early_stop_patience:
            log_fn(f"early stop at epoch {ep}")
            break
    with open(os.path.join(cfg.out_dir, "history.json"), "w") as f:
        json.dump({"best_epoch": best_ep, "history": history}, f, indent=2)
    model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
    return history
