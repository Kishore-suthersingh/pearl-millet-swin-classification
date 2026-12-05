# Pearl millet leaf disease classification with a Swin Transformer

Code, split manifest, result files and Raspberry Pi benchmark records for a study of
**Swin-T classification of pearl millet leaf diseases (downy mildew, rust, healthy)** with
**group-aware evaluation** and an **on-device ONNX Runtime benchmark**.

The manuscript is under review (AgriEngineering, manuscript ID agriengineering-4693705).
A full reference will be added here on publication.

## What this repository contains

The study has three separate experiments. Only the first is the main result.

| Experiment | What was done | Status |
|---|---|---|
| **1. Classification** (pearl millet) | Swin-T with an optional dual-pooling channel attention (DPCA) module, evaluated on a group-aware split | Main result |
| **2. Lesion segmentation** (PlantSeg, **not** pearl millet) | Swin-T + DPCA + ResUNet++ on a binary lesion task | Exploratory; not validated for pearl millet |
| **3. Severity index (ADSI)** | Colour-threshold proxy score from lesion area, colour, edge and texture cues | Negative result: it does not grade severity |

The edge benchmark (ONNX Runtime on a Raspberry Pi) belongs to experiment 1.

## Key results

All numbers below are produced by the scripts in this repository. Result files are in [`results/`](results/).

**Data and split**

- Source: Roboflow Universe, project `pearl-millet-il2bp`, version 1 (CC BY 4.0). The export has 5516 images
  (1703 training-partition photographs x 3 augmented outputs + 407 validation/test photographs).
- After clean-up: 5486 images (1594 downy mildew, 2448 rust, 1444 healthy).
- Images are grouped by source photograph and by identical 64-bit average hash (Hamming distance 0), giving 1796 groups.
  A stratified group split (80:10:10, seed 42) gives 4362 / 557 / 567 images (1442 / 177 / 177 groups).
  No group or hash is shared between subsets.

**Classification (Swin-T + DPCA, held-out test set)**

- 567 of 567 test images correct (177 of 177 groups).
- 95% Wilson CI: 99.3-100% by image (optimistic, images are not independent) and 97.9-100% by group.
- Six attention variants (none, SE, ECA, CBAM, coordinate attention, DPCA): accuracy 99.29-100%,
  no significant pairwise difference (exact McNemar p >= 0.25). These runs are single runs on the same test set and are descriptive.
- Five-fold group cross-validation on the training and validation images only (4919 images, test images excluded):
  99.67 +/- 0.29% with DPCA and 99.65 +/- 0.29% without (paired t-test p = 0.89).

**Segmentation (PlantSeg subset, exploratory)**

- 3499 image-mask pairs (3418 groups), split 2804 / 347 / 348 (train / validation / test).
- Swin-T + DPCA + ResUNet++: Dice 77.69%, mIoU 77.08%, mAP@0.5 28.33%.
  Without DPCA: Dice 77.41%, mIoU 76.52%, mAP@0.5 27.11%.
- Not comparable with published PlantSeg benchmarks (different split, binary labels). No U-Net, DeepLabV3+ or SegFormer baselines were trained.

**Severity index (ADSI)**

- Separates diseased from healthy leaves (AUC 0.885), but the lesion area ratio alone does better (AUC 0.975).
  The result depends strongly on the cue weights. The index is not validated as a severity grade.

**Edge benchmark** (full records in [`results/pi_bench/`](results/pi_bench/))

- Device: Raspberry Pi 5 (4 cores, 3788 MB RAM), Debian GNU/Linux 13, Python 3.13.5.
- ONNX Runtime 1.32.0, FP32, CPU, 4 threads, batch size 1, 224 x 224 input, 30 warm-up inferences, stored test images
  (camera capture was **not** part of the measurement).
- Model file `cls_full_rerun.onnx`, SHA-256 `d4f4d21228c234b6f41e56545ae38a859099982babbd5e87187f308788c4f26e`.
- 708 timed measurements (session 1: all 567 test images; session 2 was stopped after 141 images).
  Inference 563.79 +/- 80.07 ms; end-to-end (decode, pre-process, inference) 575.41 +/- 80.83 ms, about 1.74 images/s.
- Peak resident memory 288.8 MB (measured in a separate 60-image run); model load 1408 ms.
- ONNX top-1 predictions agreed with the PyTorch checkpoint on 567 of 567 images.
- Energy was **not** measured.

## Limitations

- One dataset from one source. Generalisation to other fields, cameras and seasons is unknown; no external or field test was run.
- Grad-CAM maps are qualitative. For two of five rust examples the strongest activation lies on surrounding vegetation,
  and reliance on background cues was not tested (no background-only classifier).
- Segmentation was evaluated on PlantSeg only; no pearl millet pixel annotations were produced.
- The accuracy comparison between attention variants uses single runs and a ceiling-level test set.
- The HSV thresholds of the severity proxy are sensitive to lighting and background; this was not quantified.

## Installation

```bash
git clone https://github.com/Kishore-suthersingh/pearl-millet-swin-classification.git
cd pearl-millet-swin-classification
pip install -r requirements.txt
```

Main dependencies: Python >= 3.9, PyTorch >= 2.1, timm >= 1.0, segmentation-models-pytorch >= 0.3,
albumentations >= 1.4, scikit-learn, SciPy, OpenCV, ptflops. On the device: ONNX Runtime 1.32.0.

Verify the pipeline end to end on synthetic data (no dataset needed):

```bash
python smoke_test.py
```

## Reproducing the results

Run the scripts in this order. Every script documents its options with `--help`.

| Stage | Script | Output in the manuscript |
|---|---|---|
| Download data (Roboflow API key needed) | `01_download_data.py` | Raw export (5516 images) |
| Clean-up and leakage-safe split | `08_leakage_manifest.py` | Tables 2 and 4; leakage report; test manifest |
| Classifier training and test evaluation | `10_train_cls.py`, `11_evaluate_cls.py` | Tables 5 and 6; Figure 9 |
| Attention-module comparison | `12_attention_compare_cls.py`, `14_run_variants.py` | Table 7 |
| Five-fold group cross-validation (train + validation only) | `13b_kfold_trainval.py` | Table 8 |
| PlantSeg preparation and segmentation | `16_prep_plantseg.py`, `17_train_seg.py`, `19_seg_examples.py` | Table 9 (Dice, IoU); Figure 10 |
| Lesion localisation (mAP) | `18_detect_map.py` | Table 9 (mAP) |
| Severity index (proxy masks) | `15_adsi_proxy.py` | Table 10 |
| Grad-CAM | `20_gradcam_cls.py --per_class 5` | Figure 11 |
| Edge benchmark (ONNX export and Raspberry Pi run) | see `edge/` | Table 11; Figure 12 |
| Report consolidation | `make_report.py` | Manuscript tables |

Example:

```bash
python 01_download_data.py --api_key YOUR_ROBOFLOW_KEY --out_dir data/pearl_millet   # or set ROBOFLOW_API_KEY
python 10_train_cls.py --data_root data/pearl_millet_cls --out_dir runs/cls_full
python 20_gradcam_cls.py --per_class 5
```

Training was done at 224 x 224 with seed 42. The split is deterministic given the seed and the Roboflow version 1 export.

## Repository layout

```
.
├── src/asasan/            # model, data, training, evaluation and utility modules (package name kept from an earlier version)
├── 01_download_data.py ... 20_gradcam_cls.py, make_report.py, smoke_test.py
├── edge/                  # ONNX export and Raspberry Pi benchmark scripts
├── results/
│   ├── pi_bench/          # pi_log.csv, pi_meta.json, memory.json, sys.txt, report/ tables and figure
│   └── ...                # split manifest, leakage report, metrics and per-image predictions of the reported runs
├── requirements.txt
└── LICENSE
```

Model checkpoints and the ONNX model are not stored in the repository because of their size.
The ONNX file used for the benchmark is identified by the SHA-256 above.

## Data

- Pearl millet images: Roboflow Universe, `pearl-millet-il2bp`, version 1, CC BY 4.0. Images are not redistributed here.
- PlantSeg: https://zenodo.org/records/13958858

## License

Code: MIT, see [LICENSE](LICENSE). The datasets keep their own licences.

## Citation

The manuscript is under review (AgriEngineering, ID agriengineering-4693705). Please check back for the final reference.
