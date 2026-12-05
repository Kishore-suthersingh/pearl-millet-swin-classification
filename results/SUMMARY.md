# Revision results — new model (runs/cls_full, ONNX SHA-256 d4f4d212…)

All numbers below come from files in asa-san-pm/runs/cls_full and D:\pearl millet\pi_bench. Raw output: ci_and_adsi.txt.

## 1. Groups per split and group-level CI (R1 Table 4, R1/R2 cluster CI)
| Split | Images | Groups | Downy mildew groups | Healthy groups | Rust groups |
|---|---|---|---|---|---|
| Train | 4362 | 1442 | 469 | 385 | 588 |
| Val | 557 | 177 | 57 | 43 | 77 |
| Test | 567 | 177 | 57 | 47 | 73 |
| Total | 5486 | 1796 | | | |

- Image level: 567/567 = 100%, Wilson 95% CI 99.3–100.0% (optimistic: images of one source photo are not independent).
- Group level (a group is correct only if all its test images are correct): 177/177 = 100%, Wilson 95% CI 97.9–100.0%.
- Cluster bootstrap (10 000 resamples of groups): 100.0–100.0% (degenerate because there are no errors; report the group-level Wilson interval).

## 2. ADSI (R1 severity comments)
Healthy-vs-diseased AUC on the 567 test images (Mann–Whitney):
| Score | AUC |
|---|---|
| ADSI (0.40 LAR / 0.25 CDI / 0.20 EI / 0.15 TE) | 0.885 |
| LAR alone | **0.975** |
| EI alone | 0.917 |
| TE alone | 0.764 |
| CDI alone | 0.400 |

- Weights perturbed ±20% (5000 draws): AUC 0.827–0.916.
- Random weights on the simplex (5000 draws): AUC 0.486–0.968, median 0.869.
- **LAR alone separates healthy from diseased better than the weighted ADSI**; the weighting is not supported.
- Level distribution (thresholds 0.2/0.5/0.8): Healthy 79, Mild 460, Moderate 28, Severe 0 → still does not grade severity.

## 3. Classification errors (R1 "three rust errors")
The new model makes no errors on its 567 test images (confusion matrix diagonal 158/267/142), so there are no errors to inspect. The three rust errors belonged to the old model.

## 4. ONNX vs PyTorch (R1, R2)
Raspberry Pi 5 Model B, ONNX Runtime 1.32.0: top-1 agreement 567/567 with the PyTorch predictions. The Pi 4 model of the original manuscript is lost and cannot be checked; its numbers are removed.

## 5. Cross-validation on train+val only (R1) — Kaggle T4, 72.8 min
5-fold group-stratified CV on the 4919 train+val images (the 567 test images excluded), seed 42, 15 epochs per fold.
Source: asa-san-pm/kaggle/out/kfold_tv/runs/kfold_trainval/kfold_trainval_report.json

| Model | Accuracy (%) mean ± SD | Folds | Macro-F1 (%) mean ± SD | Errors / 4919 |
|---|---|---|---|---|
| Swin-T + DPCA | 99.67 ± 0.29 | 99.28, 99.90, 100.00, 99.69, 99.49 | 99.65 ± 0.31 | 16 |
| Swin-T (no attention) | 99.65 ± 0.29 | 99.18, 99.60, 99.90, 99.69, 99.90 | 99.63 ± 0.30 | 17 |

- Paired difference (DPCA − plain), accuracy: +0.02 points, paired t p = 0.89, Wilcoxon p = 0.75 → no detectable difference.
- The t-based 95% CI of the mean (99.31–100.04) exceeds 100% because of the normal approximation with 5 folds; report mean ± SD or cap at 100%.
