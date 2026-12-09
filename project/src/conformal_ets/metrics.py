"""Pure-NumPy point and probabilistic forecasting evaluation metrics."""

from __future__ import annotations

import numpy as np

__all__ = [
    "mae",
    "rmse",
    "smape",
    "coverage",
    "pinball_loss",
    "interval_score",
    "wis",
]


def mae(y_true, y_pred) -> float:
    """Mean Absolute Error."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.mean(np.abs(yt - yp)))


def rmse(y_true, y_pred) -> float:
    """Root Mean Squared Error."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    return float(np.sqrt(np.mean((yt - yp) ** 2)))


def smape(y_true, y_pred, eps: float = 1e-12) -> float:
    """Symmetric Mean Absolute Percentage Error (in percent, 0-200)."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yp = np.asarray(y_pred, dtype=np.float64).ravel()
    denom = np.maximum(np.abs(yt) + np.abs(yp), eps)
    return float(200.0 * np.mean(np.abs(yt - yp) / denom))


def coverage(y_true, lower, upper) -> float:
    """Empirical coverage rate ``mean(lower <= y_true <= upper)``."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    return float(np.mean((yt >= lo) & (yt <= hi)))


def pinball_loss(y_true, y_quant, tau: float) -> float:
    """Mean quantile (pinball) loss at quantile level ``tau`` in ``(0, 1)``."""
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    yq = np.asarray(y_quant, dtype=np.float64).ravel()
    d = yt - yq
    return float(np.mean(np.where(d >= 0.0, tau * d, (tau - 1.0) * d)))


def interval_score(y_true, lower, upper, alpha: float) -> float:
    """Winkler / Gneiting-Raftery Interval Score at miscoverage level ``alpha``."""
    if not 0.0 < float(alpha) < 1.0:
        raise ValueError("alpha must be strictly between 0 and 1.")
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    lo = np.asarray(lower, dtype=np.float64).ravel()
    hi = np.asarray(upper, dtype=np.float64).ravel()
    width = hi - lo
    pen = (2.0 / float(alpha)) * (np.maximum(lo - yt, 0.0) + np.maximum(yt - hi, 0.0))
    return float(np.mean(width + pen))


def wis(y_true, intervals, predictions, alphas) -> float:
    """Weighted Interval Score (Bracher et al. 2021) across miscoverage levels.

    Parameters
    ----------
    y_true : array-like of shape ``(T,)``
        Observed outcomes.
    intervals : array-like of shape ``(T, 2)`` or ``(T, 2, A)``
        Prediction intervals matching ``alphas``.
    predictions : array-like of shape ``(T,)``
        Point (median) forecasts.
    alphas : float or sequence of float
        Miscoverage levels corresponding to ``intervals``.
    """
    yt = np.asarray(y_true, dtype=np.float64).ravel()
    pt = np.asarray(predictions, dtype=np.float64).ravel()
    iv = np.asarray(intervals, dtype=np.float64)
    if iv.ndim == 2:
        iv = iv[:, :, None]
    al = np.atleast_1d(np.asarray(alphas, dtype=np.float64))
    K = len(al)
    total = 0.5 * np.abs(yt - pt)
    for k in range(K):
        a = float(al[k])
        lo = iv[:, 0, k]
        hi = iv[:, 1, k]
        w_k = (hi - lo) + (2.0 / a) * (np.maximum(lo - yt, 0.0) + np.maximum(yt - hi, 0.0))
        total = total + 0.5 * a * w_k
    return float(np.mean(total / (K + 0.5)))
