"""conformal-ets: Fast, distribution-free conformal exponential smoothing for Python."""

from __future__ import annotations

__version__ = "0.1.1"

from conformal_ets._core import (
    ConformalAutoETS,
    ConformalDampedHolt,
    ConformalHolt,
    ConformalHoltWinters,
    ConformalMultHoltWinters,
    ConformalSES,
    ConformalSTLF,
    ConformalMSTL,
    ConformalTBATS,
    ConformalTheta,
    ConformalTSB,
    ETSResult,
    ForecastResult,
)
from conformal_ets.metrics import (
    coverage,
    interval_score,
    mae,
    pinball_loss,
    rmse,
    smape,
    wis,
)

__all__ = [
    "__version__",
    "ConformalAutoETS",
    "ConformalSES",
    "ConformalHolt",
    "ConformalDampedHolt",
    "ConformalHoltWinters",
    "ConformalMultHoltWinters",
    "ConformalSTLF",
    "ConformalMSTL",
    "ConformalTheta",
    "ConformalTBATS",
    "ConformalTSB",
    "ETSResult",
    "ForecastResult",
    "mae",
    "rmse",
    "smape",
    "coverage",
    "pinball_loss",
    "interval_score",
    "wis",
]
