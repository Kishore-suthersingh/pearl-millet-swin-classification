"""ADSI: (1) LAR-only baseline, per-cue AUCs; (2) sensitivity of the healthy-vs-diseased AUC to the weights.
Input: runs/<run>/adsi_proxy.csv written by 15_adsi_proxy.py (columns: class, adsi, lar, cdi, ei, te).

  python adsi_sensitivity.py --csv runs/cls_full/adsi_proxy.csv
"""
import argparse, numpy as np, pandas as pd
from scipy.stats import mannwhitneyu
ap = argparse.ArgumentParser(); ap.add_argument('--csv', required=True); ap.add_argument('--n', type=int, default=5000)
a = ap.parse_args(); df = pd.read_csv(a.csv)
dis = (df['class'] != 'Healthy').to_numpy(); cues = ['lar', 'cdi', 'ei', 'te']; X = df[cues].to_numpy()
def auc(s):
    u, _ = mannwhitneyu(s[dis], s[~dis], alternative='greater'); return u / (dis.sum() * (~dis).sum())
print('AUC, ADSI (0.40/0.25/0.20/0.15):', round(auc(X @ np.array([.4, .25, .2, .15])), 3))
for c in cues: print(f'AUC, {c.upper()} alone:', round(auc(df[c].to_numpy()), 3))
rng = np.random.default_rng(42); w = rng.dirichlet(np.ones(4), a.n); A = np.array([auc(X @ wi) for wi in w])
print(f'random simplex weights (n={a.n}): AUC min {A.min():.3f}  5th pct {np.percentile(A,5):.3f}  median {np.median(A):.3f}  max {A.max():.3f}')
base = np.array([.4, .25, .2, .15]); P = []
for _ in range(a.n):
    wi = base * rng.uniform(.8, 1.2, 4); P.append(auc(X @ (wi / wi.sum())))
P = np.array(P); print(f'weights perturbed +/-20%: AUC min {P.min():.3f}  max {P.max():.3f}')
