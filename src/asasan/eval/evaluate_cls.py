"""Held-out evaluation of a classifier: prediction log, confusion matrix, ROC/AUC,
class-wise precision/recall/F1. Figures are written at 600 dpi."""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (confusion_matrix, precision_recall_fscore_support, roc_auc_score,
                             roc_curve)

DPI = 600


def classification_metrics(y, prob, class_names):
    pred = prob.argmax(1)
    p, r, f, s = precision_recall_fscore_support(y, pred, labels=range(len(class_names)), zero_division=0)
    auc = {}
    for k, n in enumerate(class_names):
        yk = (y == k).astype(int)
        auc[n] = float(roc_auc_score(yk, prob[:, k])) if 0 < yk.sum() < len(yk) else float("nan")
    return {
        "accuracy": 100 * float((pred == y).mean()),
        "macro_precision": 100 * float(p.mean()), "macro_recall": 100 * float(r.mean()),
        "macro_f1": 100 * float(f.mean()),
        "per_class": {n: {"precision": 100 * float(p[k]), "recall": 100 * float(r[k]),
                          "f1": 100 * float(f[k]), "support": int(s[k])} for k, n in enumerate(class_names)},
        "auc": auc,
        "confusion_matrix": confusion_matrix(y, pred, labels=range(len(class_names))).tolist(),
    }


def plot_confusion(cm, class_names, path):
    cm = np.asarray(cm)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    ax.imshow(cm, cmap="Blues")
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black", fontsize=10)
    ax.set_xticks(range(len(class_names)), class_names, rotation=20, fontsize=8)
    ax.set_yticks(range(len(class_names)), class_names, fontsize=8)
    ax.set_xlabel("Predicted class", fontsize=9)
    ax.set_ylabel("Actual class", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


def plot_roc(y, prob, class_names, path):
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    for k, n in enumerate(class_names):
        yk = (y == k).astype(int)
        if 0 < yk.sum() < len(yk):
            fpr, tpr, _ = roc_curve(yk, prob[:, k])
            ax.plot(fpr, tpr, lw=1.4, label=f"{n} (AUC = {roc_auc_score(yk, prob[:, k]):.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8)
    ax.set_xlabel("False positive rate", fontsize=9)
    ax.set_ylabel("True positive rate", fontsize=9)
    ax.legend(fontsize=7, loc="lower right")
    ax.tick_params(labelsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)


@torch.no_grad()
def predict(model, loader, cfg):
    model.eval().to(cfg.device)
    ys, probs = [], []
    for x, y in loader:
        with torch.autocast(device_type=cfg.device.split(":")[0], enabled=cfg.amp and cfg.device != "cpu"):
            logits = model(x.to(cfg.device))
        probs.append(torch.softmax(logits.float(), 1).cpu().numpy())
        ys.append(y.numpy())
    return np.concatenate(ys), np.concatenate(probs)


def evaluate_cls(model, loader, class_names, cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    y, prob = predict(model, loader, cfg)
    c = classification_metrics(y, prob, class_names)
    ids = [r.sample_id for r in loader.dataset.records]
    pd.DataFrame({"sample_id": ids, "true": [class_names[i] for i in y],
                  "pred": [class_names[i] for i in prob.argmax(1)],
                  **{f"p_{n}": prob[:, k] for k, n in enumerate(class_names)}}
                 ).to_csv(os.path.join(out_dir, "predictions.csv"), index=False)
    pd.DataFrame(c["confusion_matrix"], index=class_names, columns=class_names).to_csv(
        os.path.join(out_dir, "confusion_matrix.csv"))
    plot_confusion(c["confusion_matrix"], class_names, os.path.join(out_dir, "confusion_matrix.png"))
    plot_roc(y, prob, class_names, os.path.join(out_dir, "roc.png"))
    with open(os.path.join(out_dir, "classification_report.json"), "w") as f:
        json.dump(c, f, indent=2)
    return {"classification": c, "n_test": int(len(y))}
