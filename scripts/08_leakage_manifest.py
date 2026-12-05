"""Build the split manifest and verify no data leakage (reviewer rev3 comment #7).

Fast (no training): confirms that no image group or near-duplicate average-hash
appears in more than one split, and writes the test-set manifest.

    python scripts/08_leakage_manifest.py --data_root data/pearl_millet --out_dir runs/manifest
"""
import _bootstrap  # noqa: F401
import argparse
import os
import json

from asasan.utils.seed import seed_everything
from asasan.data.build import build_records
from asasan.data.classification import index_classification
from asasan.data.splits import stratified_group_split, write_manifest, leakage_report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", default="data/pearl_millet_cls")
    ap.add_argument("--out_dir", default="runs/manifest")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    seed_everything(args.seed)
    os.makedirs(args.out_dir, exist_ok=True)

    if os.path.isdir(os.path.join(args.data_root, "images")):
        records = build_records(args.data_root)          # images/ + masks/ layout
    else:
        records, _ = index_classification(args.data_root, verbose=True)
    split, labels, groups, hashes = stratified_group_split(records, (0.8, 0.1, 0.1), args.seed)
    df = write_manifest(records, split, labels, groups, hashes,
                        os.path.join(args.out_dir, "manifest.csv"))
    report = leakage_report(df)
    with open(os.path.join(args.out_dir, "leakage_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    # Test-set-only manifest, for the paper's supplementary material.
    df[df["split"] == "test"].to_csv(os.path.join(args.out_dir, "test_manifest.csv"), index=False)
    print(json.dumps(report, indent=2))
    print(f"\nManifests written to {args.out_dir}")


if __name__ == "__main__":
    main()
