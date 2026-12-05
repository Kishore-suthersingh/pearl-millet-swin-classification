"""Held-out evaluation of the segmentation model: pixel metrics, per-image Dice
(used to pick qualitative examples), and the classification head's metrics."""
import json
import os

import numpy as np
import pandas as pd
import torch

from .evaluate_cls import classification_metrics, plot_confusion, plot_roc
from .seg_metrics import SegMeter, per_image_dice


@torch.no_grad()
def evaluate_test(model, loader, cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    model.eval().to(cfg.device)
    meter = SegMeter(cfg.num_disease_classes + 1)
    ys, probs, ids, dices = [], [], [], []
    for b in loader:
        with torch.autocast(device_type=cfg.device.split(":")[0], enabled=cfg.amp and cfg.device != "cpu"):
            out = model(b["image"].to(cfg.device))
        pred, tgt = out["seg"].float().argmax(1), b["seg"].to(cfg.device)
        meter.update(pred, tgt)
        dices += [per_image_dice(p, t) for p, t in zip(pred, tgt)]
        ys.append(b["label"].numpy())
        probs.append(torch.softmax(out["cls"].float(), 1).cpu().numpy())
        ids += list(b["id"])
    seg = meter.summary()
    y, prob = np.concatenate(ys), np.concatenate(probs)
    cls = classification_metrics(y, prob, cfg.class_names)
    pd.DataFrame({"sample_id": ids, "dice": dices}).to_csv(os.path.join(out_dir, "per_image_dice.csv"),
                                                          index=False)
    pd.DataFrame({"sample_id": ids, "true": y, "pred": prob.argmax(1)}).to_csv(
        os.path.join(out_dir, "predictions.csv"), index=False)
    pd.DataFrame(cls["confusion_matrix"]).to_csv(os.path.join(out_dir, "confusion_matrix.csv"))
    plot_confusion(cls["confusion_matrix"], cfg.class_names, os.path.join(out_dir, "confusion_matrix.png"))
    plot_roc(y, prob, cfg.class_names, os.path.join(out_dir, "roc.png"))
    with open(os.path.join(out_dir, "segmentation.json"), "w") as f:
        json.dump({**seg, "n_test": len(ids)}, f, indent=2)
    with open(os.path.join(out_dir, "classification_report.json"), "w") as f:
        json.dump(cls, f, indent=2)
    summary = {"segmentation": seg, "classification": cls, "n_test": len(ids)}
    with open(os.path.join(out_dir, "test_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    return summary
