"""Group-level (cluster) confidence interval for test accuracy / macro-F1.
Answers: Wilson CI treats 549 images as independent; they are not (augmented copies share a group).

Inputs (from your existing runs):
  --manifest  runs/<run>/manifest.csv      (needs: sample_id, split, and a group column)
  --pred      runs/<run>/predictions.csv   (needs: sample_id, true label, predicted label)
Column names are auto-detected; override with --id_col/--group_col/--true_col/--pred_col.

  python cluster_bootstrap_ci.py --manifest runs/cls_full/manifest.csv --pred runs/cls_full/predictions.csv
Prints: groups per split (for Table 4) and the cluster-bootstrap 95% CI.
"""
import argparse, numpy as np, pandas as pd
from sklearn.metrics import f1_score

def pick(df, name, cands):
    if name: return name
    low = {c.lower(): c for c in df.columns}
    for c in cands:
        for k, v in low.items():
            if c in k: return v
    raise SystemExit(f"cannot find a column like {cands} in {list(df.columns)}")

ap = argparse.ArgumentParser()
ap.add_argument('--manifest', required=True); ap.add_argument('--pred', required=True)
ap.add_argument('--id_col'); ap.add_argument('--group_col'); ap.add_argument('--true_col'); ap.add_argument('--pred_col')
ap.add_argument('--B', type=int, default=10000); ap.add_argument('--seed', type=int, default=42)
a = ap.parse_args()
man = pd.read_csv(a.manifest); pr = pd.read_csv(a.pred)
idc = a.id_col or ('sample_id' if 'sample_id' in man.columns and 'sample_id' in pr.columns else pick(pr, None, ['id', 'name', 'path']))
gc = pick(man, a.group_col, ['group']); tc = pick(pr, a.true_col, ['true', 'label', 'target', 'gt']); pc = pick(pr, a.pred_col, ['pred'])
print('groups per split:'); print(man.groupby('split')[gc].nunique().to_string()); print('total groups:', man[gc].nunique())
df = pr.merge(man[[idc, gc, 'split']], on=idc, how='left')
df = df[df['split'] == 'test'] if 'split' in df and (df['split'] == 'test').any() else df
assert df[gc].notna().all(), 'some predictions have no group'
y, p = df[tc].to_numpy(), df[pc].to_numpy(); g = df[gc].to_numpy()
ug = np.unique(g); idx = {u: np.where(g == u)[0] for u in ug}
rng = np.random.default_rng(a.seed); accs = []; f1s = []
for _ in range(a.B):
    pick_g = rng.choice(ug, size=len(ug), replace=True)
    ii = np.concatenate([idx[u] for u in pick_g])
    accs.append((y[ii] == p[ii]).mean() * 100); f1s.append(f1_score(y[ii], p[ii], average='macro') * 100)
lo, hi = np.percentile(accs, [2.5, 97.5]); flo, fhi = np.percentile(f1s, [2.5, 97.5])
print(f'test images {len(df)} in {len(ug)} groups; accuracy {100*(y==p).mean():.2f}%')
print(f'cluster-bootstrap 95% CI accuracy: {lo:.2f}-{hi:.2f}%   macro-F1: {flo:.2f}-{fhi:.2f}%')
