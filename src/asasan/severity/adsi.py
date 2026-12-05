"""Adaptive Disease Severity Index, Eqs. (12)-(16). Post-hoc, no trainable parameters."""
from dataclasses import dataclass

import cv2
import numpy as np

LEVELS = ["Healthy", "Mild", "Moderate", "Severe"]
GLCM_LEVELS = 32


@dataclass
class ADSIResult:
    score: float
    level: str
    lar: float
    cdi: float
    ei: float
    te: float


def default_leaf_mask(rgb: np.ndarray, lesion: np.ndarray) -> np.ndarray:
    """Green tissue (HSV hue 30-90, S >= 40, V >= 60) plus the lesion; whole frame if tiny."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    leaf = ((h >= 30) & (h <= 90) & (s >= 40) & (v >= 60)) | lesion
    return leaf if leaf.sum() >= 0.01 * leaf.size else np.ones_like(lesion)


def edge_irregularity(lesion: np.ndarray) -> float:
    contours, _ = cv2.findContours(lesion.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    num = den = 0.0
    for c in contours:
        a, p = cv2.contourArea(c), cv2.arcLength(c, True)
        if a < 4 or p <= 0:
            continue
        num += a * (1 - min(1.0, 4 * np.pi * a / p ** 2))
        den += a
    return num / den if den else 0.0


def texture_entropy(gray: np.ndarray, lesion: np.ndarray) -> float:
    """Entropy of the symmetric GLCM over lesion-pixel pairs (4 directions), / log(L^2)."""
    q = (gray.astype(np.int32) * GLCM_LEVELS) // 256
    glcm = np.zeros((GLCM_LEVELS, GLCM_LEVELS), np.float64)
    for dy, dx in ((0, 1), (1, 1), (1, 0), (1, -1)):
        h, w = q.shape
        ys, ye = 0, h - dy
        xs, xe = max(0, -dx), w - max(0, dx)
        a, b = q[ys:ye, xs:xe], q[ys + dy:ye + dy, xs + dx:xe + dx]
        m = lesion[ys:ye, xs:xe] & lesion[ys + dy:ye + dy, xs + dx:xe + dx]
        if m.any():
            np.add.at(glcm, (a[m], b[m]), 1)
            np.add.at(glcm, (b[m], a[m]), 1)
    if glcm.sum() == 0:
        return 0.0
    p = glcm[glcm > 0] / glcm.sum()
    return float(-(p * np.log(p)).sum() / np.log(GLCM_LEVELS ** 2))


def severity_level(score, thresholds=(0.2, 0.5, 0.8)) -> str:
    return LEVELS[int(np.searchsorted(np.asarray(thresholds), score, side="right"))]


def compute_adsi(rgb, lesion, weights=None, thresholds=None, leaf_mask=None) -> ADSIResult:
    weights = np.asarray(weights or [0.40, 0.25, 0.20, 0.15], float)
    thresholds = thresholds or [0.2, 0.5, 0.8]
    lesion = lesion.astype(bool)
    if not lesion.any():
        return ADSIResult(0.0, severity_level(0.0, thresholds), 0.0, 0.0, 0.0, 0.0)
    leaf = default_leaf_mask(rgb, lesion) if leaf_mask is None else (leaf_mask.astype(bool) | lesion)
    lar = float(lesion.sum() / max(leaf.sum(), 1))
    g = rgb[..., 1].astype(np.float64)
    healthy = leaf & ~lesion
    g_h = g[healthy].mean() if healthy.any() else g[~lesion].mean() if (~lesion).any() else 0.0
    cdi = float(np.clip((g_h - g[lesion].mean()) / g_h, 0, 1)) if g_h > 0 else 0.0
    ei = edge_irregularity(lesion)
    te = texture_entropy(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), lesion)
    score = float(np.clip(weights @ np.array([lar, cdi, ei, te]), 0, 1))
    return ADSIResult(score, severity_level(score, thresholds), lar, cdi, ei, te)


def fit_weights_to_expert(cues: np.ndarray, expert: np.ndarray) -> np.ndarray:
    """Non-negative least-squares weights for the four cues, normalised to sum to 1."""
    from scipy.optimize import nnls
    w, _ = nnls(np.asarray(cues, float), np.asarray(expert, float))
    return w / w.sum() if w.sum() > 0 else np.full(cues.shape[1], 1 / cues.shape[1])
