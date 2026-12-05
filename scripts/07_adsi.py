"""ADSI severity estimation on the held-out test set (Table 4) + expert-validation
harness (reviewer rev3 comments #2, #3).

Loads a trained run, predicts lesion masks on the test split, computes ADSI and
its four cues per image, and writes:
  * adsi_scores.csv            -- id, score, level, LAR, CDI, EI, TE, pred_class
  * severity_distribution.csv  -- Table 4: counts + % per severity level
  * adsi_report.json

If --expert_csv is provided (columns: id, expert_score in [0,1]; or id,
expert_level in {Healthy,Mild,Moderate,Severe}), it additionally reports
Pearson/Spearman correlation, MAE, and RMSE of ADSI vs experts, and -- with
--recalibrate -- fits non-negative weights to the expert scores. Without expert
labels the harness prints the exact commands to run once labels are collected;
no severity-accuracy number is fabricated.

    python scripts/07_adsi.py --run_dir runs/full_model --data_root data/pearl_millet
"""
import _bootstrap  # noqa: F401
import argparse
import os
import json
import numpy as np
import cv2
import pandas as pd
import torch

from asasan.config import Config
from asasan.utils.seed import seed_everything
from asasan.data.build import build_records, subset
from asasan.data.splits import stratified_group_split
from asasan.data.augment import eval_transforms
from asasan.models.asasan import ASASAN
from asasan.severity.adsi import compute_adsi, fit_weights_to_expert

LEVELS = ["Healthy", "Mild", "Moderate", "Severe"]
LEVEL_TO_SCORE = {"Healthy": 0.1, "Mild": 0.35, "Moderate": 0.65, "Severe": 0.9}


@torch.no_grad()
def predict_lesion(model, rgb, tf, cfg):
    out = tf(image=rgb, mask=np.zeros(rgb.shape[:2], np.uint8))
    x = out["image"].unsqueeze(0).to(cfg.device)
    seg = model(x)["seg"][0].float()                 # (C, h, w)
    pred = seg.argmax(0).cpu().numpy().astype(np.uint8)
    lesion = cv2.resize((pred > 0).astype(np.uint8), (rgb.shape[1], rgb.shape[0]),
                        interpolation=cv2.INTER_NEAREST).astype(bool)
    pred_cls = int(np.bincount(pred[pred > 0], minlength=3).argmax()) if (pred > 0).any() else 0
    return lesion, pred_cls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run_dir", required=True, help="dir with config.json + best.pt")
    ap.add_argument("--data_root", default="data/pearl_millet")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--expert_csv", default=None)
    ap.add_argument("--recalibrate", action="store_true")
    args = ap.parse_args()

    cfg = Config.from_json(os.path.join(args.run_dir, "config.json"))
    cfg.data_root = args.data_root
    out_dir = args.out_dir or os.path.join(args.run_dir, "adsi")
    os.makedirs(out_dir, exist_ok=True)
    seed_everything(cfg.seed)

    records = build_records(cfg.data_root)
    split, *_ = stratified_group_split(records, tuple(cfg.split), cfg.seed)
    test_records = subset(records, split, "test")

    model = ASASAN(cfg)
    model.load_state_dict(torch.load(os.path.join(args.run_dir, "best.pt"), map_location=cfg.device))
    model.eval().to(cfg.device)
    tf = eval_transforms(cfg.img_size)

    rows = []
    disease_names = ["background", "Downy Mildew", "Rust"]
    for rec in test_records:
        rgb = cv2.cvtColor(cv2.imread(rec.image_path), cv2.COLOR_BGR2RGB)
        lesion, pred_cls = predict_lesion(model, rgb, tf, cfg)
        res = compute_adsi(rgb, lesion, cfg.adsi_weights, cfg.adsi_thresholds)
        rows.append({"id": rec.sample_id, "score": round(res.score, 4), "level": res.level,
                     "LAR": round(res.lar, 4), "CDI": round(res.cdi, 4),
                     "EI": round(res.ei, 4), "TE": round(res.te, 4),
                     "pred_class": disease_names[pred_cls]})

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_dir, "adsi_scores.csv"), index=False)

    dist = df["level"].value_counts().reindex(LEVELS, fill_value=0)
    dist_df = pd.DataFrame({"Severity Level": LEVELS,
                            "Test-set Images (n)": dist.values,
                            "% of Test Set": (dist.values / max(len(df), 1) * 100).round(1)})
    dist_df.to_csv(os.path.join(out_dir, "severity_distribution.csv"), index=False)

    report = {"n_test": len(df), "weights_used": cfg.adsi_weights,
              "thresholds": cfg.adsi_thresholds,
              "severity_distribution": dist_df.to_dict(orient="records")}

    if args.expert_csv:
        report["expert_validation"] = _expert_validation(df, args.expert_csv, out_dir, args.recalibrate)
    else:
        report["expert_validation"] = (
            "No expert CSV supplied. ADSI severity-accuracy against expert ratings "
            "is NOT reported (avoids the circular self-labelling the reviewers flagged). "
            "Collect expert scores, then rerun with --expert_csv experts.csv "
            "[--recalibrate] to obtain Pearson/Spearman/MAE/RMSE.")

    with open(os.path.join(out_dir, "adsi_report.json"), "w") as f:
        json.dump(report, f, indent=2)
    print("\n=== ADSI severity distribution (measured, held-out test) ===")
    print(dist_df.to_string(index=False))
    print("\n" + (report["expert_validation"] if isinstance(report["expert_validation"], str)
                  else json.dumps(report["expert_validation"], indent=2)))


def _expert_validation(df, expert_csv, out_dir, recalibrate):
    from scipy.stats import pearsonr, spearmanr
    exp = pd.read_csv(expert_csv)
    if "expert_score" not in exp.columns and "expert_level" in exp.columns:
        exp["expert_score"] = exp["expert_level"].map(LEVEL_TO_SCORE)
    merged = df.merge(exp[["id", "expert_score"]], on="id", how="inner")
    if len(merged) < 3:
        return {"error": f"only {len(merged)} matched expert rows; need >=3"}
    a, e = merged["score"].values, merged["expert_score"].values
    out = {
        "n_matched": int(len(merged)),
        "pearson_r": float(pearsonr(a, e)[0]), "pearson_p": float(pearsonr(a, e)[1]),
        "spearman_r": float(spearmanr(a, e)[0]), "spearman_p": float(spearmanr(a, e)[1]),
        "MAE": float(np.mean(np.abs(a - e))),
        "RMSE": float(np.sqrt(np.mean((a - e) ** 2))),
    }
    if recalibrate:
        cues = merged[["LAR", "CDI", "EI", "TE"]].values
        w = fit_weights_to_expert(cues, e)
        out["recalibrated_weights"] = {k: float(v) for k, v in zip(["LAR", "CDI", "EI", "TE"], w)}
    with open(os.path.join(out_dir, "adsi_expert_validation.json"), "w") as f:
        json.dump(out, f, indent=2)
    return out


if __name__ == "__main__":
    main()
