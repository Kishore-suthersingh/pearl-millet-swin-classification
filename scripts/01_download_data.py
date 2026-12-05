"""Download the Roboflow Pearl Millet dataset and print a class summary.

    python scripts/01_download_data.py --api_key YOUR_KEY --out_dir data/pearl_millet_cls
    # or:  set ROBOFLOW_API_KEY=...  then  python scripts/01_download_data.py
"""
import _bootstrap  # noqa: F401
import argparse
import os
from collections import Counter

from asasan.data.download import download
from asasan.data.classification import index_classification


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--api_key", default=os.environ.get("ROBOFLOW_API_KEY"))
    ap.add_argument("--out_dir", default="data/pearl_millet_cls")
    ap.add_argument("--workspace", default="leaf-chalmers")
    ap.add_argument("--project", default="pearl-millet-il2bp")
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--fmt", default="folder")
    args = ap.parse_args()
    if not args.api_key:
        raise SystemExit("Provide --api_key or set ROBOFLOW_API_KEY.")

    download(args.api_key, args.out_dir, args.workspace, args.project, args.version, args.fmt)
    records, names = index_classification(args.out_dir, verbose=True)
    counts = Counter(r.class_name for r in records)
    print(f"\nTotal images: {len(records)}")
    for n in names:
        print(f"  {n:14s}: {counts.get(n, 0)}")


if __name__ == "__main__":
    main()
