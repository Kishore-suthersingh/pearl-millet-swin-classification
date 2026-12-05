"""Sequentially train the ablation / attention-comparison variants.

Each variant runs in its OWN subprocess so a GPU fault kills one variant, not
the whole sweep, and completed variants are skipped on re-run (resumable).
All variants use settings identical to runs/cls_full so the ablation is a
controlled comparison.

    python scripts/14_run_variants.py
    python scripts/14_run_variants.py --only none,se
"""
import _bootstrap  # noqa: F401
import argparse
import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "data", "pearl_millet_cls")

# name -> extra CLI flags (settings otherwise identical to runs/cls_full)
VARIANTS = {
    "none":  ["--no_attention"],
    "se":    ["--attention", "se"],
    "eca":   ["--attention", "eca"],
    "cbam":  ["--attention", "cbam"],
    "coord": ["--attention", "coord"],
}
COMMON = ["--epochs", "15", "--batch_size", "16", "--num_workers", "0",
          "--lr", "1e-4", "--seed", "42", "--img_size", "224"]


def done(out_dir):
    return os.path.exists(os.path.join(out_dir, "result.json"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    ap.add_argument("--cooldown", type=int, default=90,
                    help="seconds to idle between runs (lets the GPU cool)")
    args = ap.parse_args()

    names = [n.strip() for n in args.only.split(",") if n.strip()] or list(VARIANTS)
    results = {}
    for i, name in enumerate(names):
        out_dir = os.path.join(ROOT, "runs", f"cls_{name}")
        if done(out_dir):
            print(f"[skip] {name}: already complete", flush=True)
            results[name] = "skipped"
            continue
        cmd = [sys.executable, "-u", os.path.join(ROOT, "scripts", "10_train_cls.py"),
               "--data_root", DATA, "--out_dir", out_dir] + COMMON + VARIANTS[name]
        print(f"\n{'='*70}\n[{i+1}/{len(names)}] {name}\n{' '.join(cmd)}\n{'='*70}", flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=ROOT)
        mins = (time.time() - t0) / 60
        ok = rc == 0 and done(out_dir)
        results[name] = f"{'ok' if ok else 'FAILED rc=' + str(rc)} ({mins:.1f} min)"
        print(f"[{name}] {results[name]}", flush=True)
        if i < len(names) - 1 and args.cooldown:
            print(f"cooling down {args.cooldown}s...", flush=True)
            time.sleep(args.cooldown)

    print("\n=== sweep summary ===", flush=True)
    for k, v in results.items():
        print(f"  {k:8s} {v}", flush=True)
    with open(os.path.join(ROOT, "runs", "sweep_status.json"), "w") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
