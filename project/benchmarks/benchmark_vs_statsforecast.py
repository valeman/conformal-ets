#!/usr/bin/env python3
"""Reproducible head-to-head benchmark: conformal-ets vs statsforecast (Hyndman ETS).

Evaluates strictly causal rolling-origin forecasting (batch_size=10) across a
diverse multi-regime benchmark suite covering:
  - Damped trend + multiplicative seasonality + heavy-tailed noise (m=12)
  - Heteroscedastic double-seasonality hourly load (m=24, super-season=168)
  - Volatility-clustering financial/macro series with regime shifts
  - Isolated outlier spikes (15-sigma)
  - Intermittent / sparse positive demand (TSB regime)
  - Classic Box-Jenkins Airline Passengers (144 monthly observations)

Metrics tracked:
  - Probabilistic accuracy: Weighted Interval Score (WIS) across 50/80/90/95%
  - Point accuracy: Mean Absolute Error (MAE)
  - Calibration: empirical 90% and 95% coverage
  - Speed: average CPU milliseconds per series

Usage:
    pip install "conformal-ets[fast,bench]"
    python benchmarks/benchmark_vs_statsforecast.py
"""

from __future__ import annotations

import time
import warnings

import numpy as np

warnings.filterwarnings("ignore")

from conformal_ets import (
    ConformalAutoETS,
    ConformalDampedHolt,
    ConformalHolt,
    ConformalHoltWinters,
    ConformalMSTL,
    ConformalSES,
    ConformalTheta,
    coverage,
    mae,
    wis,
)

# Classic Box-Jenkins International Airline Passengers (monthly totals in thousands, 1949-1960)
AIRLINE_PASSENGERS = np.array(
    [
        112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118,
        115, 126, 141, 135, 125, 149, 170, 170, 158, 133, 114, 140,
        145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166,
        171, 180, 193, 181, 183, 218, 230, 242, 209, 191, 172, 194,
        196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201,
        204, 188, 235, 227, 234, 264, 302, 293, 259, 229, 203, 229,
        242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278,
        284, 277, 317, 313, 318, 374, 413, 405, 355, 306, 271, 306,
        315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336,
        340, 318, 362, 348, 363, 435, 491, 505, 404, 359, 310, 337,
        360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405,
        417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
    ],
    dtype=np.float64,
)


def build_benchmark_suite(seed: int = 42) -> list[tuple[str, np.ndarray, int, int]]:
    """Return list of (name, series, seasonal_period, test_len)."""
    rng = np.random.default_rng(seed)
    suite: list[tuple[str, np.ndarray, int, int]] = [
        ("airline_passengers", AIRLINE_PASSENGERS, 12, 36),
    ]

    # 1. Multiplicative seasonal + damped trend + heavy-tailed Student-t noise (m=12)
    for i in range(6):
        n = 180
        t = np.arange(n, dtype=np.float64)
        level = 100.0 + 35.0 * (1.0 - 0.985 ** t)
        seas = 1.0 + 0.25 * np.sin(2 * np.pi * t / 12 + i) + 0.08 * np.cos(4 * np.pi * t / 12)
        noise = rng.standard_t(df=3.5, size=n) * (0.04 * level)
        suite.append((f"mult_seas_t_{i}", np.maximum(1.0, level * seas + noise), 12, 40))

    # 2. Heteroscedastic double-seasonality hourly load (m=24, super-season=168)
    for i in range(6):
        n = 420
        t = np.arange(n, dtype=np.float64)
        daily = 20.0 * np.sin(2 * np.pi * t / 24 + i)
        weekly = 10.0 * np.cos(2 * np.pi * t / 168)
        phase_vol = 1.5 + 3.0 * (0.5 + 0.5 * np.sin(2 * np.pi * t / 24))
        y = 120.0 + daily + weekly + rng.normal(0.0, phase_vol)
        suite.append((f"hourly_hetero_{i}", y, 24, 60))

    # 3. Volatility-clustering + regime shift + isolated 15-sigma spike
    for i in range(6):
        n = 200
        y = np.empty(n)
        y[0] = 50.0
        sig = 1.0
        for t in range(1, n):
            sig = np.sqrt(0.15 + 0.25 * (y[t - 1] - y[max(0, t - 2)]) ** 2 + 0.65 * sig * sig)
            drift = 0.25 if t < 130 else -0.15
            y[t] = y[t - 1] + drift + rng.normal(0.0, min(sig, 8.0))
        y[70] += 30.0
        suite.append((f"garch_spike_{i}", y, 1, 50))

    # 4. Intermittent demand series
    for i in range(5):
        n = 180
        active = rng.random(n) < 0.30
        y = np.where(active, rng.gamma(2.0, 5.0, size=n), 0.0)
        suite.append((f"intermittent_{i}", y, 1, 40))

    return suite


def eval_statsforecast_model(cls_name: str, y_train: np.ndarray, y_test: np.ndarray, m: int, alphas: np.ndarray, batch_size: int = 10):
    from statsforecast.models import (
        AutoETS,
        DynamicOptimizedTheta,
        Holt,
        HoltWinters,
        SimpleExponentialSmoothingOptimized,
    )

    levels = [int(round(100 * (1.0 - float(a)))) for a in alphas]
    T = len(y_test)
    A = len(alphas)
    lo = np.empty((A, T))
    hi = np.empty((A, T))
    pt = np.empty(T)
    m_sf = m if (m > 1 and len(y_train) >= 2 * m and m <= 24) else 1
    cur = y_train.copy()
    for b0 in range(0, T, batch_size):
        b1 = min(b0 + batch_size, T)
        h_in = cur[-min(len(cur), 400):]
        if cls_name == "AutoETS":
            mdl = AutoETS(season_length=m_sf)
        elif cls_name == "SES":
            mdl = AutoETS(model="ANN", season_length=1)
        elif cls_name == "Holt":
            mdl = Holt(season_length=1)
        elif cls_name == "HoltWinters":
            mdl = HoltWinters(season_length=m_sf) if m_sf > 1 else Holt(season_length=1)
        elif cls_name == "DOTM":
            mdl = DynamicOptimizedTheta(season_length=m_sf)
        else:
            raise ValueError(cls_name)
        mdl.fit(h_in)
        for idx in range(b0, b1):
            if idx == b0:
                res = mdl.predict(h=1, level=levels)
            elif hasattr(mdl, "forward"):
                res = mdl.forward(y=np.concatenate([h_in, y_test[b0:idx]]), h=1, level=levels)
            else:
                res = mdl.forecast(y=np.concatenate([h_in, y_test[b0:idx]]), h=1, level=levels)
            pt[idx] = float(res["mean"][0])
            for j, lv in enumerate(levels):
                lo[j, idx] = float(res.get(f"lo-{lv}", [pt[idx]])[0])
                hi[j, idx] = float(res.get(f"hi-{lv}", [pt[idx]])[0])
        cur = np.concatenate([cur, y_test[b0:b1]])
    lo = np.sort(lo, axis=0)
    hi = np.sort(hi, axis=0)[::-1]
    iv = np.stack([lo.T, hi.T], axis=1)
    return iv, pt


def main() -> None:
    alphas = np.array([0.05, 0.10, 0.20, 0.50])
    suite = build_benchmark_suite(seed=42)

    # Warm up Numba JIT once before timing
    _ = ConformalAutoETS(seasonal_period=12).fit(AIRLINE_PASSENGERS[:100]).run(AIRLINE_PASSENGERS[100:110], alpha=alphas, batch_size=10)

    conformal_models = [
        ("ConformalAutoETS", lambda m: ConformalAutoETS(seasonal_period=m)),
        ("ConformalDampedHolt", lambda m: ConformalDampedHolt()),
        ("ConformalSES", lambda m: ConformalSES()),
        ("ConformalHolt", lambda m: ConformalHolt()),
        ("ConformalHoltWinters", lambda m: ConformalHoltWinters(seasonal_period=m)),
        ("ConformalMSTL", lambda m: ConformalMSTL(seasonal_periods=(24, 168) if m == 24 else (m if m > 1 else None))),
        ("ConformalTheta", lambda m: ConformalTheta()),
    ]

    try:
        import statsforecast  # noqa: F401
        has_sf = True
    except ImportError:
        has_sf = False
        print("Note: install statsforecast (`pip install conformal-ets[bench]`) to include Hyndman ES baselines.\n")

    print(f"Benchmarking {len(suite)} multi-regime series (batch_size=10, levels=50/80/90/95%):")
    print(f"{'Method':<24} {'WIS':>9} {'MAE':>9} {'Cov90':>7} {'Cov95':>7} {'ms/ser':>9}")
    print("-" * 70)

    for name, factory in conformal_models:
        wises, maes, c90s, c95s, times = [], [], [], [], []
        for _, y, m, h_te in suite:
            y_tr, y_te = y[:-h_te], y[-h_te:]
            t0 = time.perf_counter()
            res = factory(m).fit(y_tr).run(y_te, alpha=alphas, batch_size=10)
            times.append((time.perf_counter() - t0) * 1000.0)
            wises.append(res.wis)
            maes.append(res.mae)
            c90s.append(res.coverage[1])
            c95s.append(res.coverage[0])
        print(f"{name:<24} {np.mean(wises):>9.3f} {np.mean(maes):>9.3f} {np.mean(c90s):>7.3f} {np.mean(c95s):>7.3f} {np.mean(times):>9.1f}")

    if has_sf:
        print("-" * 70)
        for sf_name in ("AutoETS", "SES", "Holt", "HoltWinters", "DOTM"):
            wises, maes, c90s, c95s, times = [], [], [], [], []
            for _, y, m, h_te in suite:
                y_tr, y_te = y[:-h_te], y[-h_te:]
                t0 = time.perf_counter()
                iv, pt = eval_statsforecast_model(sf_name, y_tr, y_te, m, alphas, batch_size=10)
                times.append((time.perf_counter() - t0) * 1000.0)
                wises.append(wis(y_te, iv, pt, alphas))
                maes.append(mae(y_te, pt))
                c90s.append(coverage(y_te, iv[:, 0, 1], iv[:, 1, 1]))
                c95s.append(coverage(y_te, iv[:, 0, 0], iv[:, 1, 0]))
            print(f"{'statsforecast.' + sf_name:<24} {np.mean(wises):>9.3f} {np.mean(maes):>9.3f} {np.mean(c90s):>7.3f} {np.mean(c95s):>7.3f} {np.mean(times):>9.1f}")


if __name__ == "__main__":
    main()
