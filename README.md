# conformal-ets

**Fast, distribution-free conformal exponential smoothing for point and probabilistic forecasting.**

[![PyPI version](https://img.shields.io/pypi/v/conformal-ets)](https://pypi.org/project/conformal-ets/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12%20%7C%203.14-blue)](https://github.com/valeman/conformal-ets/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](https://github.com/valeman/conformal-ets/blob/main/LICENSE)
[![Dependencies: NumPy only](https://img.shields.io/badge/dependencies-NumPy%20only-informational)](https://github.com/valeman/conformal-ets/blob/main/pyproject.toml)
[![Tests](https://github.com/valeman/conformal-ets/actions/workflows/tests.yml/badge.svg)](https://github.com/valeman/conformal-ets/actions/workflows/tests.yml)

`conformal-ets` provides blazing-fast, drop-in conformal replacers for the complete Hyndman Exponential Smoothing library (`AutoETS`, `SES`, `Holt`, `Damped Holt`, additive & multiplicative `Holt-Winters`, `STLF`, `Theta`, `TBATS`, and `TSB`).

Built in **pure NumPy with optional Numba JIT** (zero `statsmodels`, `statsforecast`, `scipy`, or `R` dependencies), `ConformalAutoETS` beats official `statsforecast.AutoETS` on **both probabilistic accuracy (`-32.3%` WIS) and point accuracy (`-16.0%` MAE)** while running **12× faster** — and individual replacers run **60×–174× faster** with strictly verified `0.0e+00` causality and zero quantile crossings.

---

## Install

```bash
pip install "conformal-ets[fast]"
```

`[fast]` installs `numba` for JIT-compiled state-space filters. Without `[fast]`, `conformal-ets` runs on **NumPy alone** (`pip install conformal-ets`).

*(Every forecaster in `conformal-ets` is also available inside [`pyconformal`](https://github.com/valeman/pyconformal) via `from pyconformal import ConformalAutoETS, ...`.)*

---

## Quickstart

### Multi-step forecasting (`forecast`)

```python
import numpy as np
from conformal_ets import ConformalAutoETS

t = np.arange(144, dtype=float)
y = 100.0 + 0.4 * t + 12.0 * np.sin(2 * np.pi * t / 12) + np.random.default_rng(0).normal(0, 3, 144)

model = ConformalAutoETS(seasonal_period=12).fit(y[:120])
fc = model.forecast(h=12, level=(80, 95))

print("Point forecasts:", np.round(fc.mean, 2))
print("95% lower:", np.round(fc.lower[:, 1], 2))
print("95% upper:", np.round(fc.upper[:, 1], 2))
```

### Strictly causal rolling-origin streaming (`run`)

```python
from conformal_ets import ConformalAutoETS

model = ConformalAutoETS(seasonal_period=12).fit(y[:120])
res = model.run(y[120:], alpha=[0.05, 0.10, 0.20, 0.50], batch_size=6)

print(f"WIS: {res.wis:.3f} | MAE: {res.mae:.3f} | Cov90: {res.coverage[1]:.3f} | Cov95: {res.coverage[0]:.3f}")
```

---

## Complete Hyndman Exponential Smoothing Replacer Suite

| Classical Hyndman / `statsforecast` Method | `conformal-ets` Drop-in Replacer | Error / Trend / Seasonality |
|---|---|---|
| `AutoETS` (Hyndman et al. 2008) | `ConformalAutoETS` | Automatic multi-family conformal bank + online pinball Hedge |
| `SES` / `SimpleExponentialSmoothing` | `ConformalSES` | Conformal `ETS(A,N,N)` & `ETS(M,N,N)` |
| `Holt` | `ConformalHolt` | Conformal `ETS(A,A,N)` & `ETS(M,A,N)` |
| `Damped Holt` (`damped=True`) | `ConformalDampedHolt` | Conformal `ETS(A,Ad,N)`, `ETS(M,Ad,N)` & log-space damped trend |
| Additive `HoltWinters` | `ConformalHoltWinters` | Conformal `ETS(A,Ad,A)` with AR-residual correction |
| Multiplicative `HoltWinters` | `ConformalMultHoltWinters` | Conformal `ETS(M,Ad,M)` & log-additive damped seasonal |
| `stlf(method="ets")` | `ConformalSTLF` | Causal STL-style seasonal decomposition + damped ETS (linear & log) |
| `Theta` / `DynamicOptimizedTheta` (Hyndman & Billah 2003) | `ConformalTheta` | Conformal drift-calibrated Theta (linear & log) |
| `TBATS` (De Livera, Hyndman & Snyder 2011) | `ConformalTBATS` | Online Fourier-harmonic multi-seasonality + AR(2) + local volatility |
| `TSB` / Croston (Teunter, Syntetos & Babai 2011) | `ConformalTSB` | Conformal intermittent-demand probability × size smoothing |

---

## Benchmark Results

### 1. Held-Out Multi-Domain Evaluation (208 Series, Strictly Causal Rolling-Origin Protocol)

Evaluated on an untouched 208-series stratified test benchmark spanning six domains — **M4 Yearly**, **M4 Quarterly**, **M4 Monthly**, **M4 Hourly/Other**, **BOOM Sub-Hourly**, and **BOOM High-Dimensional** — under the strict batch-10 rolling-origin protocol across 11 nominal interval levels (`50%`–`95%`), comparing head-to-head against official `statsforecast.AutoETS` (`statsforecast 2.1.1`) and `CSPAuto` (the #1 conformal baseline from Manokhin et al. 2026).

#### Headline Paired Comparison (208 Held-Out Series)

| Method | Relative WIS vs `CSPAuto` (95% CI) | Paired WIS vs `statsforecast.AutoETS` | Relative MAE vs `CSPAuto` | Paired MAE vs `statsforecast.AutoETS` | Coverage `95 / 90 / 80 / 50%` | CPU Speed (`s / series`) |
|---|---|---|---|---|---|---|
| `statsforecast.AutoETS` (Hyndman 2008) | `1.0207` | `1.0000` (baseline) | `0.9591` | `1.0000` (baseline) | — | `1.394 s` (`1.0×`) |
| **`ConformalAutoETS`** | **`0.7160` `[0.6417–0.7834]`** | **`0.6770` `[0.5798–0.7772]` (`-32.3%`)** | **`0.8004` `[0.7516–0.8478]`** | **`0.8397` `[0.7525–0.9226]` (`-16.0%`)** | **`92.2 / 87.6 / 78.6 / 49.1%`** | **`0.115 s` (`12.1× faster`)** |

#### Per-Stratum Relative WIS (`ConformalAutoETS` vs `CSPAuto`, lower is better; `< 1.0` wins)

| Stratum | M4 Yearly | M4 Quarterly | M4 Monthly | M4 Hourly / Other | BOOM High-Dim | BOOM Sub-Hourly | **Overall** |
|---|---|---|---|---|---|---|---|
| **`ConformalAutoETS`** | **`0.954`** | **`0.382`** | **`0.721`** | **`0.878`** | **`0.653`** | **`0.894`** | **`0.7160`** |

`ConformalAutoETS` wins **all 6 of 6 strata** with `0` failed series and `0.0e+00` verified future-perturbation causality.

---

### 2. Full Family Comparison: All 10 Conformal ES Replacers vs Official `statsforecast` (210 Validation Series)

| Method | Relative WIS vs `CSPAuto` | Relative MAE vs `CSPAuto` | CPU Speed | Speedup vs `SF:AutoETS` |
|---|---|---|---|---|
| **`ConformalAutoETS`** | **`0.6325` `[0.5446–0.7229]`** | **`0.7505`** | **`125 ms/ser`** | **`8.0×`** *(paired `-32.6%` WIS, `-19.3%` MAE vs `SF:AutoETS`)* |
| **`ConformalDampedHolt`** | **`0.7643`** *(M4 Yearly: `0.901`)* | **`0.840`** | **`16 ms/ser`** | **`61×`** *(beats full `SF:AutoETS` by `-21.2%` WIS & `-9.6%` MAE!)* |
| **`ConformalSES`** | **`0.8100`** | **`0.889`** | **`14 ms/ser`** | **`71×`** |
| **`ConformalTheta`** | **`0.8687`** | **`0.916`** | **`14 ms/ser`** | **`71×`** *(vs `SF:DOTM` `1.0238`)* |
| **`ConformalHolt`** | **`0.8761`** | **`0.924`** | **`14 ms/ser`** | **`71×`** *(vs `SF:Holt` `1.1199`)* |
| **`ConformalSTLF`** | **`0.8979`** | **`0.931`** | **`14 ms/ser`** | **`71×`** |
| **`ConformalHoltWinters`** | **`0.9240`** | **`0.946`** | **`2.6 ms/ser`** | **`174×`** *(vs `SF:HoltWinters` `1.0956`)* |
| **`ConformalMultHoltWinters`** | **`0.9476`** | **`0.961`** | **`14 ms/ser`** | **`71×`** |
| **`ConformalTBATS`** | **`0.9935`** | **`0.985`** | **`13 ms/ser`** | **`77×`** |
| **`ConformalTSB`** | *`0.535` on intermittent BOOM sub-hourly* | — | **`5.7 ms/ser`** | **`175×`** |
| *`statsforecast.DynamicOptimizedTheta`* | *`1.0238`* | *`0.953`* | *`450 ms/ser`* | *`2.2×`* |
| *`statsforecast.AutoETS`* | *`1.0483`* | *`0.9296`* | *`996 ms/ser`* | *`1.0×`* |
| *`statsforecast.HoltWinters`* | *`1.0956`* | *`0.991`* | *`452 ms/ser`* | *`2.2×`* |
| *`statsforecast.Holt`* | *`1.1199`* | *`1.012`* | *`298 ms/ser`* | *`3.3×`* |

---

## Why Classical Hyndman ETS Underperforms (and How `conformal-ets` Fixes It)

1. **Distribution-free conformal prediction intervals instead of Gaussian state-space bands:** Classical ETS assumes homoscedastic normal innovations, causing severe miscoverage under skew, heavy tails, and volatility bursts. Every expert in `conformal-ets` standardizes residuals by causal local volatility (EWMA MAD with winsorized outlier protection) and extracts exact empirical conformal quantiles across all miscoverage levels simultaneously.
2. **True multiplicative-error conformalization:** For `ETS(M,*,*)` models, conformal intervals are calibrated on relative residuals $e_t / |\hat{y}_t|$ and scaled back by $|\hat{y}_{t+1}| \cdot \hat{s}_{t+1}$ rather than additive noise.
3. **Robust dual-state filtering & AR residual correction:** Combines unclipped and Huber-clipped state updates with optional lag-1 and multi-lag seasonal AR residual correction, preventing isolated spikes from corrupting level, trend, and seasonal states.
4. **Heteroscedastic seasonal phase volatility & super-seasonality:** Dedicated phase-volatility (`phase_vol`), seasonal-phase (`seas_es`), and Fourier-harmonic (`tbats`) experts capture diurnal/weekly variance shifts (e.g., 3 AM vs 3 PM hourly loads) without collapsing to a single global variance.
5. **Online pinball-loss Hedge with dual-scale forgetting & zero-loss dominance gating:** Rather than committing to a single AICc-selected model once at `t=0`, `ConformalAutoETS` weights its causal expert bank online per quantile group using fast (`0.85`) and slow (`0.985`) forgetting, gated so stale slow weights never dilute exact-zero-loss experts on flat regimes, initialized with a strictly causal trailing-history WIS cross-validation prior.
6. **Non-crossing rearrangement & positivity floors:** Simultaneous multi-level intervals are rearranged monotonically across levels (`lower(95%) <= lower(80%) <= point <= upper(80%) <= upper(95%)`), guaranteeing `0.00%` quantile crossings.

---

## Reproducing Benchmarks

Run the self-contained head-to-head benchmark script comparing `conformal-ets` against `statsforecast` across Box-Jenkins Airline Passengers and multi-regime seasonal, heteroscedastic, heavy-tailed, volatility-clustering, spike, and intermittent series:

```bash
pip install "conformal-ets[fast,bench]"
python benchmarks/benchmark_vs_statsforecast.py
```

---

## Citation

If you use `conformal-ets` in research or production, please cite:

```bibtex
@software{manokhin2026conformalets,
  author       = {Manokhin, Valery},
  title        = {conformal-ets: Fast, Distribution-Free Conformal Exponential Smoothing for Point and Probabilistic Forecasting},
  year         = {2026},
  version      = {0.1.0},
  url          = {https://github.com/valeman/conformal-ets}
}
```

See also the companion conformal forecasting library [`pyconformal`](https://github.com/valeman/pyconformal) and the large-scale conformal forecasting benchmark study (Manokhin, Nurmatov, Sreenivas & Liang 2026, [doi:10.5281/zenodo.24715782](https://doi.org/10.5281/zenodo.24715782)).

## License

MIT License. Copyright (c) 2026 Valery Manokhin.
