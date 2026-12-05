"""End-to-end smoke test on synthetic data (no dataset / no internet needed).

Generates a tiny 3-class images/+masks/ dataset, then exercises the ENTIRE
pipeline: leakage-safe split + manifest, full-model train (2 epochs) + held-out
evaluation (confusion matrix, ROC/AUC, prediction log, segmentation metrics),
one ablation variant, the attention factory, ADSI computation, and Grad-CAM.

Prints PASS/FAIL for each stage. This verifies correctness/plumbing; it says
nothing about accuracy (synthetic data, 2 epochs, random init).

    python scripts/smoke_test.py
"""
import _bootstrap  # noqa: F401
import os
import shutil
import tempfile
import traceback
import numpy as np
import cv2
import torch

from asasan.config import Config
from asasan.pipeline import prepare_data, train_and_eval
from asasan.models.attention import build_attention
from asasan.severity.adsi import compute_adsi


def make_synthetic(root, n_per_class=10, size=224):
    img_dir, msk_dir = os.path.join(root, "images"), os.path.join(root, "masks")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(msk_dir, exist_ok=True)
    rng = np.random.default_rng(0)
    k = 0
    for cls in (0, 1, 2):                       # Downy, Rust, Healthy
        for _ in range(n_per_class):
            img = np.zeros((size, size, 3), np.uint8)
            img[..., 1] = rng.integers(90, 160)   # greenish leaf
            img[..., 0] = rng.integers(20, 60)
            img[..., 2] = rng.integers(20, 60)
            mask = np.zeros((size, size), np.uint8)
            if cls in (0, 1):
                for _ in range(rng.integers(2, 5)):
                    c = (int(rng.integers(30, size - 30)), int(rng.integers(30, size - 30)))
                    r = int(rng.integers(10, 30))
                    if cls == 0:                  # downy: pale patch
                        cv2.circle(img, c, r, (200, 210, 180), -1)
                        cv2.circle(mask, c, r, 1, -1)
                    else:                         # rust: reddish-brown pustule
                        cv2.circle(img, c, r, (120, 70, 40), -1)
                        cv2.circle(mask, c, r, 2, -1)
            img = cv2.GaussianBlur(img, (5, 5), 0)
            cv2.imwrite(os.path.join(img_dir, f"s{k:03d}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
            cv2.imwrite(os.path.join(msk_dir, f"s{k:03d}.png"), mask)
            k += 1
    return k


def main():
    root = tempfile.mkdtemp(prefix="asasan_smoke_")
    results = {}
    try:
        data_dir = os.path.join(root, "data")
        n = make_synthetic(data_dir, n_per_class=12)
        results["synthetic_data"] = f"PASS ({n} images)"

        # Attention factory sanity
        x = torch.randn(2, 96, 16, 16)
        for a in ("none", "dpca", "se", "eca", "cbam", "coord"):
            assert build_attention(a, 96)(x).shape == x.shape
        results["attention_factory"] = "PASS (all 6 modules)"

        # ADSI sanity
        rgb = np.zeros((128, 128, 3), np.uint8); rgb[..., 1] = 130
        les_u8 = np.zeros((128, 128), np.uint8); cv2.circle(les_u8, (64, 64), 20, 1, -1)
        les = les_u8.astype(bool)
        res = compute_adsi(rgb, les)
        assert 0.0 <= res.score <= 1.0
        results["adsi"] = f"PASS (score={res.score:.3f}, level={res.level})"

        cfg = Config()
        cfg.data_root = data_dir
        cfg.out_dir = os.path.join(root, "run")
        cfg.img_size = 224
        cfg.epochs = 2
        cfg.batch_size = 4
        cfg.num_workers = 0
        cfg.pretrained = False           # skip weight download in the smoke test
        cfg.early_stop_patience = 5
        cfg.device = "cuda" if torch.cuda.is_available() else "cpu"

        full_dir = cfg.out_dir
        records, split = prepare_data(cfg, cfg.out_dir)
        assert os.path.exists(os.path.join(cfg.out_dir, "manifest.csv"))
        import json
        lk = json.load(open(os.path.join(cfg.out_dir, "leakage_report.json")))
        results["split_manifest_leakage"] = (
            f"PASS (n={lk['n_samples']}, splits={lk['split_counts']}, "
            f"leakage_free={lk['leakage_free']})")

        summary = train_and_eval(cfg, records, split, cfg.out_dir)
        for f in ["best.pt", "predictions.csv", "confusion_matrix.png",
                  "confusion_matrix.csv", "roc.png", "classification_report.json",
                  "segmentation.json", "result.json"]:
            assert os.path.exists(os.path.join(full_dir, f)), f"missing {f}"
        s, c = summary["segmentation"], summary["classification"]
        results["train_eval_full"] = (
            f"PASS (Dice={s['dice']:.1f} IoU={s['iou']:.1f} "
            f"Acc={c['accuracy']:.1f} F1={c['macro_f1']:.1f}, all artifacts written)")

        # One ablation variant (baseline) to prove config toggles build+train
        cfg.use_attention = False
        cfg.use_dual_stream = False
        bl = train_and_eval(cfg, records, split, os.path.join(root, "baseline"))
        results["ablation_variant"] = f"PASS (baseline Dice={bl['segmentation']['dice']:.1f})"

        # Grad-CAM
        from asasan.utils.gradcam import GradCAM
        from asasan.models.asasan import ASASAN
        cfg.use_attention = True; cfg.use_dual_stream = True
        m = ASASAN(cfg).to(cfg.device)
        m.load_state_dict(torch.load(os.path.join(full_dir, "best.pt"), map_location=cfg.device))
        cam = GradCAM(m, m.attn[-1])
        heat = cam(torch.randn(1, 3, cfg.img_size, cfg.img_size, device=cfg.device))
        assert heat.shape == (cfg.img_size, cfg.img_size)
        results["gradcam"] = "PASS"

    except Exception:
        results["ERROR"] = traceback.format_exc()
    finally:
        print("\n================= SMOKE TEST =================")
        for k, v in results.items():
            print(f"[{'FAIL' if (k=='ERROR') else v.split()[0]}] {k}"
                  + ("" if k == "ERROR" else f": {v}"))
        if "ERROR" in results:
            print("\n" + results["ERROR"])
        shutil.rmtree(root, ignore_errors=True)
        print("=============================================")
        raise SystemExit(1 if "ERROR" in results else 0)


if __name__ == "__main__":
    main()
