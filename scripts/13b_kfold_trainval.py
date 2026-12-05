"""5-fold group CV restricted to the TRAIN+VAL subsets (test subset excluded), as Reviewer 1 requested.
Place next to the repo scripts (needs the asasan package). Reuses run_config from 13_kfold_cls.py.

  python 13b_kfold_trainval.py --data_root data/pearl_millet_cls --out_dir runs/kfold_trainval --folds 5 --compare none
"""
import _bootstrap  # noqa: F401
import argparse, copy, importlib, json, os
from asasan.config import Config
from asasan.cli import add_common_args, cfg_from_args
from asasan.utils.seed import seed_everything
from asasan.data.classification import index_classification
from asasan.data.splits import stratified_group_split_labeled, kfold_group_splits_labeled
from asasan.pipeline_cls import _subset
kf = importlib.import_module('13_kfold_cls')
ap = add_common_args(argparse.ArgumentParser()); ap.add_argument('--folds', type=int, default=5)
ap.add_argument('--compare', default='none', choices=['skip', 'none']); args = ap.parse_args()
base = cfg_from_args(args); seed_everything(base.seed)
records, class_names = index_classification(base.data_root); labels = [r.label for r in records]
split, *_ = stratified_group_split_labeled(records, labels, tuple(base.split), base.seed)   # same split as the paper
tv = _subset(records, split, 'train') + _subset(records, split, 'val'); tv_labels = [r.label for r in tv]
print(f'train+val images: {len(tv)} (test subset excluded)')
folds, _, _ = kfold_group_splits_labeled(tv, tv_labels, args.folds, base.seed)
os.makedirs(base.out_dir, exist_ok=True)
full = copy.deepcopy(base); full.use_attention = True; full.attention = 'dpca'
f_d = kf.run_config(full, tv, tv_labels, folds, class_names, 'dpca', base.out_dir); rep = {'dpca': {m: kf.summarize(f_d[m]) for m in kf.METRICS}, 'dpca_per_fold': f_d}
if args.compare == 'none':
    bl = copy.deepcopy(base); bl.use_attention = False
    f_p = kf.run_config(bl, tv, tv_labels, folds, class_names, 'plain', base.out_dir)
    rep['plain'] = {m: kf.summarize(f_p[m]) for m in kf.METRICS}; rep['paired'] = {m: kf.paired_tests(f_d[m], f_p[m]) for m in kf.METRICS}
json.dump(rep, open(os.path.join(base.out_dir, 'kfold_trainval_report.json'), 'w'), indent=2); print(json.dumps(rep['dpca'], indent=2))
