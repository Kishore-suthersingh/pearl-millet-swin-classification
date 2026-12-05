"""Fold summaries and paired significance tests for cross-validation."""
import numpy as np
from scipy import stats


def summarize(values):
    v = np.asarray(values, dtype=float)
    n = len(v)
    sd = float(v.std(ddof=1)) if n > 1 else 0.0
    half = float(stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)) if n > 1 else 0.0
    return {"mean": float(v.mean()), "std": sd, "ci95_low": float(v.mean() - half),
            "ci95_high": float(v.mean() + half), "n": n, "values": v.tolist()}


def paired_tests(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    if np.allclose(d, 0):
        t_p = w_p = 1.0
    else:
        t_p = float(stats.ttest_rel(a, b).pvalue) if d.std(ddof=1) > 0 else 0.0
        w_p = float(stats.wilcoxon(a, b, zero_method="zsplit").pvalue)
    return {"mean_diff": float(d.mean()), "paired_t_p": t_p, "wilcoxon_p": w_p}
