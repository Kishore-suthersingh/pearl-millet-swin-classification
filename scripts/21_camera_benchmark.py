"""Camera-to-decision benchmark of the ONNX classifier on the Raspberry Pi 5 (Reviewer 3).

Captures leaf images with the Pi camera module (Picamera2), classifies each one with the same
ONNX model and preprocessing as the stored-image benchmark, and logs per image:
capture time, preprocessing time, inference time, camera-to-decision time, prediction,
confidence and, optionally, INA219 power and energy.

On the Raspberry Pi 5 (inside a venv created with --system-site-packages so Picamera2 is visible):

    python3 -m venv --system-site-packages ~/camvenv && source ~/camvenv/bin/activate
    pip install onnxruntime "opencv-python-headless<4.11" numpy pi-ina219   # OpenCV 5.x segfaults on some UVC webcams
    python 21_camera_benchmark.py --onnx swin_dpca.onnx --out cam_run --label rust   --n 30
    python 21_camera_benchmark.py --onnx swin_dpca.onnx --out cam_run --label downy  --n 30
    python 21_camera_benchmark.py --onnx swin_dpca.onnx --out cam_run --label healthy --n 30
    python 21_camera_benchmark.py --summarize cam_run      # (re)build summary + paper report for all batches
  After every batch the paper-ready report is rebuilt in <out>/report/ (see 23_camera_report.py).

  --label  : true class of the leaves photographed in this batch (healthy | rust | downy | unknown)
  --n      : number of images; press Enter before each capture (point the camera at the next leaf)
  --auto S : capture automatically every S seconds instead of waiting for Enter
  --usb 0  : use a USB webcam (/dev/video0) through OpenCV instead of a Pi camera module
  --ina219 : also sample board power (INA219 at 0x40, 0.1 ohm shunt), as in the stored-image benchmark
  --source : what was photographed: live_leaf (a real plant/leaf) or recapture (a displayed/printed image)
  --note   : free text stored with every row of the batch (e.g. image source URL/licence, lighting)

Re-capture test (photographing displayed/printed public images; run 22_dup_check.py on them first):
    python 21_camera_benchmark.py --onnx swin_dpca.onnx --out cam_recap --source recapture --label rust --n 20         --note "monitor 27in, office light"

Dry run without a camera (any PC): classify stored images through the same code path
    python 21_camera_benchmark.py --onnx model.onnx --out dry --images some_folder --label healthy
"""
import argparse, csv, glob, hashlib, json, os, platform, sys, threading, time
import numpy as np
import cv2

CLASSES = ["Downy Mildew", "Rust", "Healthy"]                 # class_names.json order
LABELS = {"downy": "Downy Mildew", "rust": "Rust", "healthy": "Healthy", "unknown": ""}
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
FIELDS = ["idx", "time", "true", "pred", "confidence", "p_downy", "p_rust", "p_healthy",
          "capture_ms", "preprocess_ms", "inference_ms", "total_ms",
          "power_mw_mean", "energy_mj", "frame_w", "frame_h", "source", "note", "image"]
PAPER_ONNX_SHA256_PREFIX = "b74485c54dbd17ce"                    # model used in the manuscript benchmark


def preprocess(rgb, size=224):
    """Same as the evaluation transform: stretch-resize to 224x224 (INTER_LINEAR), /255, ImageNet mean/std."""
    x = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.0
    return ((x - MEAN) / STD).transpose(2, 0, 1)[None].astype(np.float32)


def softmax(z):
    z = z - z.max(); e = np.exp(z); return e / e.sum()


class PowerLogger:
    """Background INA219 sampler; energy over a window by trapezoidal integration."""
    def __init__(self):
        from ina219 import INA219
        self.ina = INA219(0.1, address=0x40)
        self.ina.configure(self.ina.RANGE_16V)
        self.samples, self.run = [], True
        self.t = threading.Thread(target=self._loop, daemon=True); self.t.start()

    def _loop(self):
        while self.run:
            self.samples.append((time.perf_counter(), self.ina.power()))      # mW

    def window(self, t0, t1):
        s = [(t, p) for t, p in self.samples if t0 <= t <= t1]
        if len(s) < 2:
            return float("nan"), float("nan")
        t, p = np.array(s).T
        trapz = getattr(np, "trapezoid", None) or np.trapz
        return float(p.mean()), float(trapz(p, t))                            # mW, mJ

    def stop(self):
        self.run = False; self.t.join(timeout=1)


class Camera:
    def __init__(self, w, h):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        self.cam.configure(self.cam.create_still_configuration(main={"size": (w, h), "format": "RGB888"}))
        self.cam.start(); time.sleep(2.0)                                     # auto-exposure / white balance settle

    def grab(self):
        bgr = self.cam.capture_array("main")                                  # Picamera2 'RGB888' is BGR in memory
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def close(self):
        self.cam.stop()


class USBCam:
    """USB webcam via OpenCV/V4L2. Buffered frames are discarded so every capture is a fresh frame."""
    def __init__(self, dev, w, h):
        self.dev, self.cap = dev, None
        # try the requested size as MJPG, then as the camera's native format, then the camera default
        for fourcc, size in (("MJPG", (w, h)), (None, (w, h)), (None, None)):
            self._open(fourcc, size)
            if self._test():
                break
        else:
            sys.exit(f"webcam {dev} gives no frames; check `v4l2-ctl -d /dev/video{dev} --list-formats-ext`")
        for _ in range(30):                                                   # auto-exposure / white balance settle
            self.cap.read()

    def _open(self, fourcc, size):
        if self.cap is not None:
            self.cap.release()
        self.cap = (cv2.VideoCapture(self.dev, cv2.CAP_V4L2) if platform.system() == "Linux"
                    else cv2.VideoCapture(self.dev))
        if fourcc:
            self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        if size:
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0]); self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

    def _test(self):
        return self.cap.isOpened() and any(self.cap.read()[0] for _ in range(5))

    def grab(self):
        for _ in range(4):                                                    # drop stale buffered frames
            self.cap.grab()
        ok, bgr = self.cap.read()
        if not ok:
            sys.exit("webcam read failed")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    def close(self):
        self.cap.release()


class Folder:
    def __init__(self, folder):
        self.files = sorted(p for p in glob.glob(os.path.join(folder, "**", "*"), recursive=True)
                            if p.lower().endswith((".jpg", ".jpeg", ".png")))
        self.i = 0

    def grab(self):
        p = self.files[self.i % len(self.files)]; self.i += 1
        return cv2.cvtColor(cv2.imread(p), cv2.COLOR_BGR2RGB)

    def close(self):
        pass


def device_info(a):
    """Board model and webcam name (Linux), for the report."""
    def rd(path):
        try:
            return open(path).read().strip(chr(0) + " \n")
        except OSError:
            return ""
    return dict(device=rd("/proc/device-tree/model") or platform.platform(),
                camera_name=rd(f"/sys/class/video4linux/video{a.usb}/name") if a.usb is not None else "")


def run(a):
    import onnxruntime as ort
    os.makedirs(os.path.join(a.out, "frames"), exist_ok=True)
    so = ort.SessionOptions(); so.intra_op_num_threads = a.threads
    sess = ort.InferenceSession(a.onnx, so, providers=["CPUExecutionProvider"]); inp = sess.get_inputs()[0].name
    sha = hashlib.sha256(open(a.onnx, "rb").read()).hexdigest()
    print(f"ONNX sha256 {sha[:16]}  ->", "matches the paper's model" if sha.startswith(PAPER_ONNX_SHA256_PREFIX)
          else "WARNING: NOT the model used in the paper")
    if a.images:
        src = Folder(a.images)
    elif a.usb is not None:
        src = USBCam(a.usb, a.width, a.height)
    else:
        src = Camera(a.width, a.height)
    pw = PowerLogger() if a.ina219 else None
    true = LABELS[a.label]

    for _ in range(a.warmup):                                                 # warm-up, not logged
        sess.run(None, {inp: preprocess(src.grab())})

    log = os.path.join(a.out, "camera_log.csv"); new = not os.path.exists(log)
    start = sum(1 for _ in open(log)) - 1 if not new else 0
    with open(log, "a", newline="") as f:
        w = csv.DictWriter(f, FIELDS)
        if new:
            w.writeheader()
        for k in range(a.n):
            if a.auto:
                time.sleep(a.auto)
            elif not a.images:
                input(f"[{k + 1}/{a.n}] point the camera at a {a.label} leaf and press Enter ")
            t0 = time.perf_counter(); rgb = src.grab()
            t1 = time.perf_counter(); x = preprocess(rgb)
            t2 = time.perf_counter(); logits = sess.run(None, {inp: x})[0].reshape(-1)[:3]
            t3 = time.perf_counter()
            p = softmax(logits); j = int(p.argmax())
            pm, ej = pw.window(t0, t3) if pw else (float("nan"), float("nan"))
            idx = start + k
            name = f"{idx:04d}_{a.label}_{CLASSES[j].replace(' ', '')}.jpg"
            cv2.imwrite(os.path.join(a.out, "frames", name), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
            row = dict(idx=idx, time=time.strftime("%Y-%m-%d %H:%M:%S"), true=true, pred=CLASSES[j],
                       confidence=round(float(p[j]), 4), p_downy=round(float(p[0]), 4), p_rust=round(float(p[1]), 4),
                       p_healthy=round(float(p[2]), 4), capture_ms=round((t1 - t0) * 1e3, 2),
                       preprocess_ms=round((t2 - t1) * 1e3, 2), inference_ms=round((t3 - t2) * 1e3, 2),
                       total_ms=round((t3 - t0) * 1e3, 2), power_mw_mean=round(pm, 1), energy_mj=round(ej, 2),
                       frame_w=rgb.shape[1], frame_h=rgb.shape[0], source=a.source, note=a.note, image=name)
            w.writerow(row); f.flush()
            print(f"  {name}: {CLASSES[j]} ({p[j]:.2f})  capture {row['capture_ms']} ms, "
                  f"inference {row['inference_ms']} ms, total {row['total_ms']} ms")
    src.close()
    if pw:
        pw.stop()
    meta = dict(onnx=os.path.basename(a.onnx), onnx_sha256=sha, onnx_runtime=ort.__version__,
                platform=platform.platform(), threads=a.threads, frame=[a.width, a.height],
                matches_paper_model=sha.startswith(PAPER_ONNX_SHA256_PREFIX),
                camera="folder" if a.images else (f"USB webcam /dev/video{a.usb} (OpenCV V4L2)" if a.usb is not None
                                                  else "Pi camera module (Picamera2)"),
                frame_actual=[int(rgb.shape[1]), int(rgb.shape[0])] if a.n else None, **device_info(a))
    json.dump(meta, open(os.path.join(a.out, "camera_meta.json"), "w"), indent=2)


def summarize(out):
    rows = list(csv.DictReader(open(os.path.join(out, "camera_log.csv"))))
    s_all = {}
    for src in sorted({r.get("source", "") for r in rows}):
        s_all[src or "all"] = _summary([r for r in rows if r.get("source", "") == src])
    json.dump(s_all, open(os.path.join(out, "camera_summary.json"), "w"), indent=2)
    print(json.dumps(s_all, indent=2))


def _summary(rows):
    num = lambda k: np.array([float(r[k]) for r in rows])
    s = {"n_images": len(rows)}
    for k in ("capture_ms", "preprocess_ms", "inference_ms", "total_ms", "power_mw_mean", "energy_mj"):
        v = num(k); v = v[~np.isnan(v)]
        if len(v):
            s[k] = dict(mean=round(float(v.mean()), 2), sd=round(float(v.std(ddof=1)) if len(v) > 1 else 0.0, 2),
                        median=round(float(np.median(v)), 2), p95=round(float(np.percentile(v, 95)), 2))
    lab = [r for r in rows if r["true"]]
    if lab:
        cm = {t: {p: 0 for p in CLASSES} for t in CLASSES}
        for r in lab:
            cm[r["true"]][r["pred"]] += 1
        correct = sum(cm[c][c] for c in CLASSES)
        s["labelled_images"] = len(lab)
        s["accuracy_percent"] = round(100 * correct / len(lab), 2)
        s["correct"] = correct
        s["per_class_recall_percent"] = {c: round(100 * cm[c][c] / max(1, sum(cm[c].values())), 1)
                                         for c in CLASSES if sum(cm[c].values())}
        s["confusion_matrix_rows_true"] = cm
    return s


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx"); ap.add_argument("--out", default="cam_run")
    ap.add_argument("--label", default="unknown", choices=list(LABELS))
    ap.add_argument("--n", type=int, default=30); ap.add_argument("--auto", type=float, default=0)
    ap.add_argument("--warmup", type=int, default=10); ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--width", type=int, default=1280); ap.add_argument("--height", type=int, default=960)
    ap.add_argument("--ina219", action="store_true")
    ap.add_argument("--source", default="live_leaf", choices=["live_leaf", "recapture", "folder"])
    ap.add_argument("--note", default="")
    ap.add_argument("--usb", type=int, metavar="INDEX", help="use a USB webcam (/dev/videoINDEX, usually 0) instead of Picamera2")
    ap.add_argument("--images", help="dry run: read images from this folder instead of the camera")
    ap.add_argument("--summarize", metavar="OUT_DIR")
    a = ap.parse_args()
    if a.summarize:
        summarize(a.summarize)
        report_dir = a.summarize
    else:
        if not a.onnx:
            sys.exit("--onnx is required")
        run(a)
        summarize(a.out)
        report_dir = a.out
    import importlib.util                                                     # paper-ready tables, figure and text
    spec = importlib.util.spec_from_file_location("camrep", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                                        "23_camera_report.py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    print("\n================ results for the paper ================")
    m.report(report_dir)
