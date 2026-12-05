# Results package — new model, revision of agriengineering-4693705

All runs: code in github.com/Kishore-suthersingh/Adaptive-Severity-Aware-Swin-Attention-Network,
dataset kishoresutharsingh/pearl-millet-cls (5486 images after removing 30 "Valid" images, 1796 groups),
Kaggle Tesla T4, seed 42, 15 epochs, batch 16, lr 1e-4, 224 px. None of these numbers are the original manuscript's.

## 1_main_model  (runs/cls_full — Swin-T + DPCA)
- metrics.json (= result.json), classification_report.json, confusion_matrix.csv
- predictions.csv — test predictions, 567 rows: sample_id, true, pred, class probabilities
- manifest.csv — every image with split (train/val/test), group id and average hash
- leakage_report.json — 4362 / 557 / 567 images; 0 groups and 0 hashes shared across splits
- Test: 567/567 correct (100%); image-level Wilson 95% CI 99.3–100.0; group-level 177/177, Wilson 95% CI 97.9–100.0
- ONNX export of this checkpoint: SHA-256 d4f4d21228c234b6… (see 5_pi_benchmark)

## 2_attention_variants  (runs/cls_attn) — RE-RUN ON THE NEW SPLIT
- Same split as the main model: cls_attn/manifest.csv is identical to cls_full/manifest.csv.
- Six variants (none, SE, ECA, CBAM, Coord, DPCA), one seed each (42): attention_comparison_cls.csv, predictions_<variant>.csv.
- Accuracy: none 99.47, SE 99.29, ECA 100, CBAM 99.65, Coord 100, DPCA 99.47.
- mcnemar_attention.csv — exact McNemar (binomial on discordant pairs), each variant vs none and vs DPCA:
  DPCA vs none: identical errors, p = 1.00. No pairwise difference is significant (smallest p = 0.25, ECA/Coord vs none or DPCA).
- The 3 errors of "none" and "DPCA" are three augmented copies of ONE source photo
  (IMG20210827102835-2, downy mildew predicted healthy) — i.e. one group-level error.
- NOTE: the DPCA variant here (99.47%, 3 errors) and the main model cls_full (100%) have the same configuration and seed
  but are separate training runs; the difference is run-to-run (GPU non-determinism) variation. Single seed only —
  the 3-seed repetition Reviewer 1 asked for was NOT run.

## 3_segmentation  (runs/seg_plantseg_dpca, runs/seg_plantseg_none) — RE-RUN
- Re-run on Kaggle with the current code on PlantSeg (3500 images, max_images 3500), with and without DPCA.
- DPCA: Dice 77.69, IoU 63.52, mIoU 77.08, pixel acc. 91.96, mAP@0.5 28.33, mAP@0.5:0.95 14.13 (348 test images)
- None: Dice 77.41, IoU 63.14, mIoU 76.52, pixel acc. 91.39
- PlantSeg only — no pearl millet masks; no U-Net / DeepLabV3+ / SegFormer baselines were run.

## 4_kfold_trainval  (5-fold group CV on train+val only, test excluded) — NEW
- 4919 images; DPCA 99.67 ± 0.29 %, plain 99.65 ± 0.29 %; paired t p = 0.89, Wilcoxon p = 0.75.

## 5_pi_benchmark  (Raspberry Pi 5 Model B, stored images) — NEW
- 567 test images, ONNX Runtime 1.32.0, 4 threads, batch 1, 30 warm-up.
- Accuracy 567/567; ONNX–PyTorch top-1 agreement 567/567.
- 708 timed images (session 1 complete, session 2 stopped at 141): inference 563.8 ± 80.1 ms, end-to-end 575.4 ± 80.8 ms;
  peak RSS 288.8 MB (separate 60-image run); SoC 64.3–78.4 °C; no throttling. No power/energy (no INA219).
- The Raspberry Pi 5 model and numbers of the original manuscript are lost and not reproduced.
