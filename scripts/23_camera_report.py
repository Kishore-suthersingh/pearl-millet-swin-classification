"""Paper-ready report of a camera run made with 21_camera_benchmark.py.

Reads <run>/camera_log.csv and camera_meta.json and writes, in <run>/report/:
  table_accuracy.csv / .md   accuracy with Wilson 95% CI, per-class precision / recall / F1
  table_confusion.csv / .md  confusion matrix (rows = true class)
  table_timing.csv / .md     capture, preprocessing, inference and camera-to-decision time (+ power/energy if logged)
  fig_camera.png             confusion matrix + example captured frames (300 dpi), if matplotlib is available
  results_text.md            draft paragraph filled with the measured numbers and the set-up description

Every number comes from camera_log.csv; nothing is typed in by hand.

    python 23_camera_report.py cam_run
    python 23_camera_report.py cam_run --source recapture        # only one kind of capture
"""
import argparse, csv, json, math, os
import numpy as np

CLASSES = ["Downy Mildew", "Rust", "Healthy"]
TIMING = [("capture_ms", "Image capture"), ("preprocess_ms", "Pre-processing"),
          ("inference_ms", "Inference (ONNX Runtime)"), ("total_ms", "Camera-to-decision"),
          ("power_mw_mean", "Mean board power (mW)"), ("energy_mj", "Energy per image (mJ)")]


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def md_table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def write(path, header, rows):
    with open(path + ".csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    open(path + ".md", "w").write(md_table(header, rows))


def figure(rows, cm, classes, run, out):
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        import cv2
    except ImportError:
        print("  (matplotlib not installed: figure skipped)"); return None
    ex = []
    for c in classes:                                                         # two frames per class
        ex += [r for r in rows if r["true"] == c][:2]
    fig = plt.figure(figsize=(12, 4.6), dpi=300, layout="constrained")
    gs = fig.add_gridspec(2, 4, width_ratios=[1.25, 1, 1, 1])
    ax = fig.add_subplot(gs[:, 0])
    m = np.array([[cm[t][p] for p in classes] for t in classes])
    ax.imshow(m, cmap="Blues")
    for i in range(len(classes)):
        for j in range(len(classes)):
            ax.text(j, i, m[i, j], ha="center", va="center", fontsize=11,
                    color="white" if m[i, j] > m.max() / 2 else "black")
    short = [c.replace("Downy Mildew", "Downy\nmildew") for c in classes]
    ax.set_xticks(range(len(classes))); ax.set_xticklabels(short, fontsize=9)
    ax.set_yticks(range(len(classes))); ax.set_yticklabels(short, fontsize=9)
    ax.set_xlabel("Predicted", fontsize=10); ax.set_ylabel("True", fontsize=10)
    ax.set_title("(a)", loc="left", fontsize=11, fontweight="bold")
    abbr = {"Downy Mildew": "DM", "Rust": "Rust", "Healthy": "Healthy"}
    for k, r in enumerate(ex[:6]):
        a = fig.add_subplot(gs[k // 3, 1 + k % 3])
        im = cv2.imread(os.path.join(run, "frames", r["image"]))
        if im is not None:
            a.imshow(cv2.cvtColor(im, cv2.COLOR_BGR2RGB))
        a.set_xticks([]); a.set_yticks([])
        a.set_title(f"{'(b)  ' if k == 0 else ''}true {abbr[r['true']]} / pred {abbr[r['pred']]} ({float(r['confidence']):.2f})",
                    fontsize=8, loc="left" if k == 0 else "center")
    p = os.path.join(out, "fig_camera.png"); fig.savefig(p, dpi=300); plt.close(fig)
    return p


def report(run, source=None):
    rows = list(csv.DictReader(open(os.path.join(run, "camera_log.csv"))))
    if source:
        rows = [r for r in rows if r.get("source") == source]
    meta = json.load(open(os.path.join(run, "camera_meta.json"))) if os.path.exists(os.path.join(run, "camera_meta.json")) else {}
    out = os.path.join(run, "report"); os.makedirs(out, exist_ok=True)
    lab = [r for r in rows if r["true"] in CLASSES]
    classes = [c for c in CLASSES if any(r["true"] == c for r in lab)]
    n = len(lab)

    # ---- accuracy / per class ----
    cm = {t: {p: sum(1 for r in lab if r["true"] == t and r["pred"] == p) for p in CLASSES} for t in CLASSES}
    k = sum(cm[c][c] for c in CLASSES)
    lo, hi = wilson(k, n)
    acc_rows = []
    f1s = []
    for c in classes:
        tp = cm[c][c]; fn = sum(cm[c].values()) - tp; fp = sum(cm[t][c] for t in CLASSES) - tp
        prec = 100 * tp / (tp + fp) if tp + fp else float("nan"); rec = 100 * tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0; f1s.append(f1)
        rl, rh = wilson(tp, tp + fn)
        acc_rows.append([c, tp + fn, f"{prec:.1f}", f"{rec:.1f} ({rl:.1f}–{rh:.1f})", f"{f1:.1f}"])
    acc_rows.append(["Overall", n, "", f"accuracy {100 * k / n:.2f} ({lo:.1f}–{hi:.1f}); {k}/{n}" if n else "",
                     f"macro {np.mean(f1s):.1f}" if f1s else ""])
    write(os.path.join(out, "table_accuracy"), ["Class", "n", "Precision (%)", "Recall (%) (95% CI)", "F1 (%)"], acc_rows)
    write(os.path.join(out, "table_confusion"), ["True \\ Predicted"] + CLASSES,
          [[t] + [cm[t][p] for p in CLASSES] for t in classes])

    # ---- timing ----
    tim, T = [], {}
    for key, name in TIMING:
        v = np.array([float(r[key]) for r in rows if r.get(key) not in (None, "", "nan")], float)
        v = v[~np.isnan(v)]
        if len(v):
            T[key] = dict(mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else 0.0, median=np.median(v), p95=np.percentile(v, 95))
            tim.append([name, len(v), f"{T[key]['mean']:.1f} ± {T[key]['sd']:.1f}", f"{T[key]['median']:.1f}", f"{T[key]['p95']:.1f}"])
    write(os.path.join(out, "table_timing"), ["Stage", "n", "Mean ± SD", "Median", "95th pct."], tim)

    fig = figure(lab, cm, classes, run, out) if n else None

    # ---- draft text ----
    srcs = sorted({r.get("source", "") for r in rows})
    how = {"recapture": "images displayed on a monitor and photographed by the camera (re-capture)",
           "live_leaf": "real leaves photographed by the camera",
           "folder": "stored image files (dry run, no camera)"}
    per = "; ".join(f"{c} {acc_rows[i][3].split(' ')[0]}%" for i, c in enumerate(classes))
    t = T.get("total_ms"); inf = T.get("inference_ms"); cap = T.get("capture_ms")
    sha = meta.get("onnx_sha256", "")
    lines = [
        f"**Set-up.** Device: {meta.get('device', meta.get('platform', '?'))}; camera: {meta.get('camera', '?')}"
        f"{' (' + meta['camera_name'] + ')' if meta.get('camera_name') else ''}; frame {meta.get('frame_actual', '?')}; "
        f"ONNX Runtime {meta.get('onnx_runtime', '?')}, {meta.get('threads', '?')} threads; model {meta.get('onnx', '?')} "
        f"(SHA-256 {sha[:16]}…{'' if meta.get('matches_paper_model') else '; NOT the model of the stored-image benchmark'}); "
        f"input: {', '.join(how.get(s, s) for s in srcs)}.",
        "",
        f"**Draft text.** {n} images ({', '.join(f'{sum(1 for r in lab if r['true'] == c)} {c.lower()}' for c in classes)}) "
        f"were {'photographed' if 'folder' not in srcs else 'processed'} and classified on the device. "
        f"The classifier assigned {k} of {n} correctly (accuracy {100 * k / n:.2f}%, 95% Wilson CI {lo:.1f}–{hi:.1f}%; "
        f"per-class recall: {per}). " if n else "",
    ]
    if t:
        lines[-1] += (f"Camera-to-decision time was {t['mean']:.1f} ± {t['sd']:.1f} ms (median {t['median']:.1f} ms, "
                      f"95th percentile {t['p95']:.1f} ms), of which image capture took {cap['mean']:.1f} ms and "
                      f"inference {inf['mean']:.1f} ms on average.")
    if "energy_mj" in T:
        lines[-1] += f" Energy per image was {T['energy_mj']['mean']:.1f} ± {T['energy_mj']['sd']:.1f} mJ."
    if "recapture" in srcs:
        lines += ["", "_Re-capture images are photographs of a screen: they test the camera path (optics, exposure, "
                  "colour processing, moiré, glare) but are not field images; state this in the text._"]
    if not meta.get("matches_paper_model", False):
        lines += ["", "_The model is not the one used for the stored-image results; name it and report it separately._"]
    open(os.path.join(out, "results_text.md"), "w").write("\n".join(lines) + "\n")

    print(open(os.path.join(out, "table_accuracy.md")).read())
    print(open(os.path.join(out, "table_confusion.md")).read())
    print(open(os.path.join(out, "table_timing.md")).read())
    print("\n".join(lines))
    print(f"\nreport written to {out}" + (f" (figure {fig})" if fig else ""))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run"); ap.add_argument("--source", choices=["live_leaf", "recapture", "folder"])
    a = ap.parse_args()
    report(a.run, a.source)
