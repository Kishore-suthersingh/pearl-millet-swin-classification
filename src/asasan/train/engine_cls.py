"""Training loop for the classification track (categorical cross-entropy, AMP).
The checkpoint with the best validation macro-F1 is kept (validation loss breaks ties)."""
import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import f1_score


@torch.no_grad()
def _validate(model, loader, cfg):
    model.eval()
    ys, ps, loss, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(cfg.device, non_blocking=True), y.to(cfg.device)
        with torch.autocast(device_type=cfg.device.split(":")[0], enabled=cfg.amp and cfg.device != "cpu"):
            logits = model(x)
        loss += F.cross_entropy(logits.float(), y, reduction="sum").item()
        n += len(y)
        ys.append(y.cpu().numpy())
        ps.append(logits.argmax(1).cpu().numpy())
    ys, ps = np.concatenate(ys), np.concatenate(ps)
    return loss / max(n, 1), 100 * f1_score(ys, ps, average="macro"), 100 * (ys == ps).mean()


def fit_cls(model, train_loader, val_loader, cfg, log_fn=print):
    os.makedirs(cfg.out_dir, exist_ok=True)
    model.to(cfg.device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(cfg.epochs, 1))
    use_amp = cfg.amp and cfg.device != "cpu"
    scaler = torch.amp.GradScaler(enabled=use_amp)
    best, best_ep, history, stale = (-1.0, float("inf")), -1, [], 0
    ckpt = os.path.join(cfg.out_dir, "best.pt")
    for ep in range(1, cfg.epochs + 1):
        model.train()
        t0, tl, n = time.time(), 0.0, 0
        for x, y in train_loader:
            x, y = x.to(cfg.device, non_blocking=True), y.to(cfg.device)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=cfg.device.split(":")[0], enabled=use_amp):
                loss = F.cross_entropy(model(x).float(), y)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += loss.item() * len(y)
            n += len(y)
        sched.step()
        vl, vf1, vacc = _validate(model, val_loader, cfg)
        history.append({"epoch": ep, "train_loss": tl / max(n, 1), "val_loss": vl,
                        "val_f1": vf1, "val_acc": vacc, "sec": time.time() - t0})
        improved = (vf1, -vl) > (best[0], -best[1])
        if improved:
            best, best_ep, stale = (vf1, vl), ep, 0
            torch.save(model.state_dict(), ckpt)
        else:
            stale += 1
        log_fn(f"ep {ep:02d} train_loss {tl / max(n, 1):.4f} val_loss {vl:.4f} "
               f"val_f1 {vf1:.2f} val_acc {vacc:.2f} {'*' if improved else ''} ({time.time() - t0:.0f}s)")
        if cfg.early_stop_patience and stale >= cfg.early_stop_patience:
            log_fn(f"early stop at epoch {ep}")
            break
    with open(os.path.join(cfg.out_dir, "history.json"), "w") as f:
        json.dump({"best_epoch": best_ep, "history": history}, f, indent=2)
    model.load_state_dict(torch.load(ckpt, map_location=cfg.device))
    return history
