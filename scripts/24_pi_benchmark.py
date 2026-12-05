"""Stored-image edge benchmark of the ONNX classifier on a Raspberry Pi, with paper-ready output.

Protocol: the test images listed in <set>/list.csv (columns: file, true, pytorch_pred, sample_id) are read
from local storage and classified one at a time (batch 1) with ONNX Runtime on the CPU.
After --warmup un-logged inferences, every image is processed in each of --sessions sessions.
Per image it records decode time (cv2.imread), pre-processing time (BGR->RGB, resize 224 INTER_LINEAR,
/255, ImageNet mean/std), inference time (session.run only) and end-to-end time (decode + pre-processing
+ inference), plus SoC temperature. Peak resident memory (RSS) of the process and throttling state are
recorded once per session. Optionally (--ina219) board power and energy per image.

Accuracy is computed from the ONNX predictions; top-1 agreement with the PyTorch predictions in list.csv
shows whether export/runtime changed any decision.

    python 24_pi_benchmark.py --onnx ~/pm/cls_full_rerun.onnx --set ~/pm/test_set --out ~/pm/pi_bench --sessions 3

Output in --out: pi_log.csv (per image and session), pi_meta.json and report/ with
table_accuracy, table_confusion, table_latency, table_system (.md/.csv), fig_pi_benchmark.png and results_text.md.
"""
import argparse, csv, hashlib, json, math, os, platform, subprocess, threading, time
try:
    import resource
except ImportError:                                                      # Windows (dry runs only)
    resource = None
import numpy as np
import cv2

CLASSES = ["Downy Mildew", "Rust", "Healthy"]
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(bgr, size=224):
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()


def rd(path):
    try:
        return open(path).read().strip(chr(0) + " \n")
    except OSError:
        return ""


def soc_temp():
    t = rd("/sys/class/thermal/thermal_zone0/temp")
    return round(int(t) / 1000, 1) if t.isdigit() else float("nan")


def throttled():
    try:
        return subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=5).stdout.strip()
    except Exception:
        return ""


def peak_rss_mb():
    if resource is None:
        return rss_mb()
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss          # kB on Linux
    return round(r / 1024, 1) if platform.system() == "Linux" else round(r / 1e6, 1)


def rss_mb():
    for line in rd("/proc/self/status").splitlines():
        if line.startswith("VmRSS:"):
            return round(int(line.split()[1]) / 1024, 1)
    return float("nan")


class PowerLogger:
    def __init__(self):
        from ina219 import INA219
        self.ina = INA219(0.1, address=0x40); self.ina.configure(self.ina.RANGE_16V)
        self.samples, self.run = [], True
        self.t = threading.Thread(target=self._loop, daemon=True); self.t.start()

    def _loop(self):
        while self.run:
            self.samples.append((time.perf_counter(), self.ina.power()))

    def window(self, t0, t1):
        s = [(t, p) for t, p in self.samples if t0 <= t <= t1]
        if len(s) < 2:
            return float("nan"), float("nan")
        t, p = np.array(s).T
        trapz = getattr(np, "trapezoid", None) or np.trapz
        return float(p.mean()), float(trapz(p, t))

    def stop(self):
        self.run = False; self.t.join(timeout=1)


def wilson(k, n, z=1.959964):
    if n == 0:
        return float("nan"), float("nan")
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return 100 * (c - h), 100 * (c + h)


def stats(v):
    v = np.asarray(v, float); v = v[~np.isnan(v)]
    if not len(v):
        return None
    return dict(n=len(v), mean=v.mean(), sd=v.std(ddof=1) if len(v) > 1 else 0.0, median=np.median(v),
                p95=np.percentile(v, 95), p99=np.percentile(v, 99), min=v.min(), max=v.max())


def write(path, header, rows):
    with open(path + ".csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(header); w.writerows(rows)
    md = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    md += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    open(path + ".md", "w").write("\n".join(md) + "\n")


# ------------------------------------------------------------------ benchmark
def run(a):
    import onnxruntime as ort
    os.makedirs(a.out, exist_ok=True)
    items = list(csv.DictReader(open(os.path.join(a.set, "list.csv"))))
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    rss0 = rss_mb()
    t_load = time.perf_counter()
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"]); inp = sess.get_inputs()[0].name
    load_ms = (time.perf_counter() - t_load) * 1e3
    rss_model = rss_mb()
    pw = PowerLogger() if a.ina219 else None
    sha = hashlib.sha256(open(a.onnx, "rb").read()).hexdigest()
    print(f"{len(items)} images, model {os.path.basename(a.onnx)} sha256 {sha[:16]}, load {load_ms:.0f} ms")

    for k in range(a.warmup):
        sess.run(None, {inp: preprocess(cv2.imread(os.path.join(a.set, items[k % len(items)]["file"])))})

    sessions = []
    with open(os.path.join(a.out, "pi_log.csv"), "w", newline="") as f:
        w = None
        for s in range(1, a.sessions + 1):
            t_s = time.perf_counter(); temp0 = soc_temp()
            for k, it in enumerate(items):
                t0 = time.perf_counter(); bgr = cv2.imread(os.path.join(a.set, it["file"]))
                t1 = time.perf_counter(); x = preprocess(bgr)
                t2 = time.perf_counter(); logits = sess.run(None, {inp: x})[0].reshape(-1)[:3]
                t3 = time.perf_counter()
                p = softmax(logits); j = int(p.argmax())
                pm, ej = pw.window(t0, t3) if pw else (float("nan"), float("nan"))
                row = dict(session=s, idx=k, file=it["file"], true=it["true"], pred=CLASSES[j],
                           pytorch_pred=it.get("pytorch_pred", ""), confidence=round(float(p[j]), 5),
                           p_downy=round(float(p[0]), 5), p_rust=round(float(p[1]), 5), p_healthy=round(float(p[2]), 5),
                           decode_ms=round((t1 - t0) * 1e3, 3), preprocess_ms=round((t2 - t1) * 1e3, 3),
                           inference_ms=round((t3 - t2) * 1e3, 3), end_to_end_ms=round((t3 - t0) * 1e3, 3),
                           soc_temp_c=soc_temp() if k % 25 == 0 else "", power_mw_mean=round(pm, 1), energy_mj=round(ej, 3))
                if w is None:
                    w = csv.DictWriter(f, list(row)); w.writeheader()
                w.writerow(row)
                if k % 50 == 0:
                    print(f"  session {s}  {k}/{len(items)}  inference {row['inference_ms']:.0f} ms  "
                          f"e2e {row['end_to_end_ms']:.0f} ms  {soc_temp()} C")
            f.flush()
            sessions.append(dict(session=s, seconds=round(time.perf_counter() - t_s, 2), soc_temp_start_c=temp0,
                                 soc_temp_end_c=soc_temp(), peak_rss_mb=peak_rss_mb(), throttled=throttled()))
            print(f"session {s} done: {sessions[-1]}")
    if pw:
        pw.stop()
    meta = dict(onnx=os.path.basename(a.onnx), onnx_sha256=sha, onnx_runtime=ort.__version__,
                opencv=cv2.__version__, numpy=np.__version__, python=platform.python_version(),
                device=rd("/proc/device-tree/model") or platform.platform(), kernel=platform.release(),
                os=(dict(l.split("=", 1) for l in rd("/etc/os-release").splitlines() if "=" in l).get("PRETTY_NAME", "")
                    .strip('"')), cpu_cores=os.cpu_count(), threads=a.threads, warmup=a.warmup,
                n_images=len(items), n_sessions=a.sessions, model_load_ms=round(load_ms, 1),
                rss_before_model_mb=rss0, rss_after_model_load_mb=rss_model, sessions=sessions,
                power_measured=bool(a.ina219))
    json.dump(meta, open(os.path.join(a.out, "pi_meta.json"), "w"), indent=2)
    report(a.out)


# ------------------------------------------------------------------ report
def report(out):
    rows = list(csv.DictReader(open(os.path.join(out, "pi_log.csv"))))
    meta = json.load(open(os.path.join(out, "pi_meta.json")))
    rep = os.path.join(out, "report"); os.makedirs(rep, exist_ok=True)
    s1 = [r for r in rows if r["session"] == "1"]                       # predictions are deterministic: use session 1
    n = len(s1)
    cm = {t: {p: sum(1 for r in s1 if r["true"] == t and r["pred"] == p) for p in CLASSES} for t in CLASSES}
    k = sum(cm[c][c] for c in CLASSES); lo, hi = wilson(k, n)
    acc, f1s = [], []
    for c in CLASSES:
        tp = cm[c][c]; fn = sum(cm[c].values()) - tp; fp = sum(cm[t][c] for t in CLASSES) - tp
        pr = 100 * tp / (tp + fp) if tp + fp else float("nan"); rc = 100 * tp / (tp + fn) if tp + fn else float("nan")
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0; f1s.append(f1)
        acc.append([c, tp + fn, f"{pr:.2f}", f"{rc:.2f}", f"{f1:.2f}"])
    acc.append(["Overall", n, "", f"accuracy {100 * k / n:.2f} (95% CI {lo:.1f}–{hi:.1f}); {k}/{n}", f"macro {np.mean(f1s):.2f}"])
    write(os.path.join(rep, "table_accuracy"), ["Class", "n", "Precision (%)", "Recall (%)", "F1 (%)"], acc)
    write(os.path.join(rep, "table_confusion"), ["True \\ Predicted"] + CLASSES, [[t] + [cm[t][p] for p in CLASSES] for t in CLASSES])

    have_pt = all(r["pytorch_pred"] for r in s1)
    agree = sum(r["pred"] == r["pytorch_pred"] for r in s1) if have_pt else None
    consistent = all(len({r["pred"] for r in rows if r["idx"] == i}) == 1 for i in {r["idx"] for r in rows})

    L = {}
    lat = []
    for key, name in [("decode_ms", "Image decoding"), ("preprocess_ms", "Pre-processing"),
                      ("inference_ms", "Inference (session run)"), ("end_to_end_ms", "End-to-end"),
                      ("power_mw_mean", "Mean power (mW)"), ("energy_mj", "Energy per image (mJ)")]:
        st = stats([float(r[key]) for r in rows if r[key] not in ("", "nan")])
        if st:
            L[key] = st
            lat.append([name, st["n"], f"{st['mean']:.2f} ± {st['sd']:.2f}", f"{st['median']:.2f}",
                        f"{st['p95']:.2f}", f"{st['p99']:.2f}"])
    write(os.path.join(rep, "table_latency"), ["Stage (ms)", "n", "Mean ± SD", "Median", "95th pct.", "99th pct."], lat)
    for s in meta["sessions"]:
        s.setdefault("n_images", sum(1 for r in rows if r["session"] == str(s["session"])))
    per_s = [[s["session"], s["n_images"], f"{np.mean([float(r['inference_ms']) for r in rows if r['session'] == str(s['session'])]):.2f}",
              f"{np.mean([float(r['end_to_end_ms']) for r in rows if r['session'] == str(s['session'])]):.2f}",
              s["peak_rss_mb"], s["soc_temp_start_c"], s["soc_temp_end_c"], s["throttled"]] for s in meta["sessions"]]
    write(os.path.join(rep, "table_system"), ["Session", "Images", "Mean inference (ms)", "Mean end-to-end (ms)",
                                              "Peak RSS (MB)", "SoC temp. start (°C)", "SoC temp. end (°C)", "Throttling"], per_s)
    full = [p for p in per_s if p[1] == meta["n_images"]]                     # between-session CV only over complete sessions
    sm = [float(p[2]) for p in full]
    cv_between = 100 * np.std(sm, ddof=1) / np.mean(sm) if len(sm) > 1 else float("nan")
    sess_desc = " + ".join(str(s["n_images"]) for s in meta["sessions"])

    # figure
    try:
        import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
        fig, ax = plt.subplots(1, 2, figsize=(10, 4), dpi=300, layout="constrained", width_ratios=[1, 1.3])
        m = np.array([[cm[t][p] for p in CLASSES] for t in CLASSES]); ax[0].imshow(m, cmap="Blues")
        for i in range(3):
            for j in range(3):
                ax[0].text(j, i, m[i, j], ha="center", va="center", fontsize=11, color="white" if m[i, j] > m.max() / 2 else "black")
        lab = ["Downy\nmildew", "Rust", "Healthy"]
        ax[0].set_xticks(range(3)); ax[0].set_xticklabels(lab); ax[0].set_yticks(range(3)); ax[0].set_yticklabels(lab)
        ax[0].set_xlabel("Predicted"); ax[0].set_ylabel("True"); ax[0].set_title("(a)", loc="left", fontweight="bold")
        inf = [float(r["inference_ms"]) for r in rows]; e2e = [float(r["end_to_end_ms"]) for r in rows]
        bins = np.linspace(min(inf), np.percentile(e2e, 99.5), 50)
        ax[1].hist(inf, bins=bins, alpha=0.75, label="Inference"); ax[1].hist(e2e, bins=bins, alpha=0.6, label="End-to-end")
        ax[1].axvline(np.median(inf), color="C0", ls="--", lw=1); ax[1].axvline(np.median(e2e), color="C1", ls="--", lw=1)
        ax[1].set_xlabel("Latency per image (ms)"); ax[1].set_ylabel("Images"); ax[1].legend(frameon=False)
        ax[1].set_title("(b)", loc="left", fontweight="bold")
        fig.savefig(os.path.join(rep, "fig_pi_benchmark.png"), dpi=300); plt.close(fig)
    except ImportError:
        pass

    peak = max(s["peak_rss_mb"] for s in meta["sessions"])
    e, i_ = L["end_to_end_ms"], L["inference_ms"]
    txt = [
        f"**Set-up.** {meta['device']}; {meta['os']}, kernel {meta['kernel']}; Python {meta['python']}, ONNX Runtime "
        f"{meta['onnx_runtime']} (CPU, FP32, {meta['threads']} threads, batch 1), OpenCV {meta['opencv']}; model "
        f"{meta['onnx']} (SHA-256 {meta['onnx_sha256'][:16]}…); {meta['n_images']} stored test images; {meta['warmup']} "
        f"warm-up inferences; {meta['n_sessions']} sessions; power {'measured with INA219' if meta['power_measured'] else 'not measured'}.",
        "",
        f"**Draft text.** On the {meta['device']}, the ONNX model classified {k} of {n} held-out test images correctly "
        f"(accuracy {100 * k / n:.2f}%, 95% Wilson CI {lo:.1f}–{hi:.1f}%; macro-F1 {np.mean(f1s):.2f}%)"
        + (f", and its top-1 prediction agreed with the PyTorch model for {agree} of {n} images" if have_pt else "")
        + (". Predictions were identical in all sessions. " if consistent else ". Predictions differed between sessions. ")
        + f"Over {e['n']} measurements ({len(meta['sessions'])} session(s): {sess_desc} images), inference took "
        f"{i_['mean']:.1f} ± {i_['sd']:.1f} ms (median {i_['median']:.1f}, 95th percentile {i_['p95']:.1f}, 99th {i_['p99']:.1f} ms) "
        f"and end-to-end processing (decoding, pre-processing and inference) {e['mean']:.1f} ± {e['sd']:.1f} ms "
        f"(median {e['median']:.1f}, 95th percentile {e['p95']:.1f} ms), i.e. about {1000 / e['mean']:.2f} images per second. "
        f"Peak resident memory was {peak:.1f} MB; model loading took {meta['model_load_ms']:.0f} ms. "
        + (f"Mean inference time varied by {cv_between:.2f}% (CV) between sessions. " if not math.isnan(cv_between) else "")
        + f"SoC temperature ranged from {min(s['soc_temp_start_c'] for s in meta['sessions'])} to "
        f"{max(s['soc_temp_end_c'] for s in meta['sessions'])} °C; throttling flags: "
        f"{', '.join(sorted({s['throttled'] for s in meta['sessions']})) or 'n/a'}."
        + (f" Energy per image was {L['energy_mj']['mean']:.1f} ± {L['energy_mj']['sd']:.1f} mJ." if "energy_mj" in L else ""),
    ]
    open(os.path.join(rep, "results_text.md"), "w").write("\n".join(txt) + "\n")
    for t in ("table_accuracy", "table_confusion", "table_latency", "table_system"):
        print(open(os.path.join(rep, t + ".md")).read())
    print("\n".join(txt)); print(f"\nreport in {rep}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx"); ap.add_argument("--set"); ap.add_argument("--out", default="pi_bench")
    ap.add_argument("--sessions", type=int, default=3); ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--threads", type=int, default=4); ap.add_argument("--ina219", action="store_true")
    ap.add_argument("--report", metavar="OUT_DIR", help="only rebuild the report of an existing run")
    a = ap.parse_args()
    report(a.report) if a.report else run(a)
