"""Correlation and error metrics for calibration quality assessment."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy import stats


def spearman(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Spearman rank correlation. Returns None if n<2 or either side constant."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = len(xa)
    if n < 2:
        return None
    if np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return None
    corr, _ = stats.spearmanr(xa, ya)
    return float(corr)


def kendall(x: Sequence[float], y: Sequence[float]) -> Optional[float]:
    """Kendall tau correlation. Returns None if n<2 or either side constant."""
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    n = len(xa)
    if n < 2:
        return None
    if np.std(xa) == 0.0 or np.std(ya) == 0.0:
        return None
    corr, _ = stats.kendalltau(xa, ya)
    return float(corr)


def mape(y_true: Sequence[float], y_pred: Sequence[float]) -> Optional[float]:
    """Mean absolute percentage error. Only considers entries where y_true > 0."""
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_pred, dtype=np.float64)
    mask = yt > 0
    if not np.any(mask):
        return None
    return float(np.mean(np.abs((yt[mask] - yp[mask]) / yt[mask])))
