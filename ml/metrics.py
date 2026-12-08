"""Formal Quantitative Evaluation Metrics (Section 7.2 of the research monograph)."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import cohen_kappa_score, f1_score, roc_auc_score


def compute_macro_f1(y_true: np.ndarray, y_pred: np.ndarray, ignore_index: int = -1) -> float:
    mask = y_true != ignore_index
    if mask.sum() == 0:
        return 0.0
    return float(f1_score(y_true[mask], y_pred[mask], average="macro", zero_division=0))


def compute_qwk(y_true: np.ndarray, y_pred: np.ndarray, ignore_index: int = -1) -> float:
    """Cohen's Quadratic Weighted Kappa (kappa_w)."""
    mask = y_true != ignore_index
    if mask.sum() < 2:
        return 0.0
    yt = y_true[mask]
    yp = y_pred[mask]
    if len(np.unique(yt)) < 2:
        return 0.0
    return float(cohen_kappa_score(yt, yp, weights="quadratic"))


def compute_auc_roc(y_true: np.ndarray, y_prob: np.ndarray, ignore_index: int = -1) -> float:
    mask = y_true != ignore_index
    if mask.sum() < 2:
        return 0.0
    yt = y_true[mask]
    yp = y_prob[mask]
    if len(np.unique(yt)) < 2:
        return 0.0
    return float(roc_auc_score(yt, yp))


def compute_ece(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10, ignore_index: int = -1) -> float:
    """Expected Calibration Error (Eq. 17) across B=10 bins."""
    mask = y_true != ignore_index
    if mask.sum() == 0:
        return 0.0
    yt = y_true[mask].astype(np.float64)
    yp = np.clip(y_prob[mask].astype(np.float64), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        in_bin = (yp >= lo) & (yp <= hi if b == n_bins - 1 else yp < hi)
        cnt = int(in_bin.sum())
        if cnt > 0:
            acc = float(yt[in_bin].mean())
            conf = float(yp[in_bin].mean())
            ece += (cnt / n) * abs(acc - conf)
    return float(ece)


def compute_mk_mae(y_true: np.ndarray, y_pred: np.ndarray, mask: np.ndarray | None = None) -> float:
    """Morphokinetic Mean Absolute Error (Eq. 18) in hours post-fertilization."""
    if mask is not None:
        diff = np.abs(y_true[mask] - y_pred[mask])
    else:
        diff = np.abs(y_true - y_pred)
    return float(np.mean(diff)) if diff.size > 0 else 0.0
