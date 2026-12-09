<div align="center">

# conformal-ets

**Fast, distribution-free conformal exponential smoothing for point and probabilistic forecasting.**

[![PyPI version](https://img.shields.io/pypi/v/conformal-ets?color=2563eb&style=flat-square)](https://pypi.org/project/conformal-ets/)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12%20%7C%203.14-3b82f6?style=flat-square)](https://github.com/valeman/conformal-ets/blob/main/pyproject.toml)
[![Tests](https://github.com/valeman/conformal-ets/actions/workflows/tests.yml/badge.svg)](https://github.com/valeman/conformal-ets/actions/workflows/tests.yml)
[![Dependencies: NumPy only](https://img.shields.io/badge/dependencies-NumPy%20only-0d9488?style=flat-square)](https://github.com/valeman/conformal-ets/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-16a34a?style=flat-square)](https://github.com/valeman/conformal-ets/blob/main/LICENSE)

Drop-in conformal replacers for the complete Hyndman Exponential Smoothing library (`AutoETS`, `SES`, `Holt`, `Damped Holt`, additive & multiplicative `Holt-Winters`, `STLF`, `MSTL`, `Theta`, `TBATS`, and `TSB`) — **pure NumPy + optional Numba JIT** with zero `statsmodels`, `statsforecast`, `scipy`, or `R` dependencies.

[Install](#install) · [Quickstart](#quickstart) · [Benchmarks](#benchmark-results) · [All 11 Models](#complete-hyndman-es-replacer-suite) · [Why It Works](#why-conformal-ets-beats-classical-ets) · [Citation](#citation)

</div>

---

| **-32.3% Probabilistic WIS** | **-16.0% Point MAE** | **12×–174× Faster (CPU)** | **0.00% Crossings · 0.0e+00 Leakage** |
| :---: | :---: | :---: | :---: |
| Paired vs `statsforecast.AutoETS` on 208 held-out series | Paired vs `statsforecast.AutoETS` on 208 held-out series | `115 ms/ser` (`ConformalAutoETS`), `2.6–16 ms/ser` individual | Strictly causal online calibration, pure NumPy core |

<p align="center">
  <img src="https://raw.githubusercontent.com/valeman/conformal-ets/main/project/assets/hero_benchmark.svg" alt="ConformalAutoETS vs statsforecast.AutoETS held-out benchmark summary" width="100%"/>
</p>

<p align="center">
  <img src="https://raw.githubusercontent.com/valeman/conformal-ets/main/project/assets/strata_and_forecast.svg" alt="Per-stratum WIS wins across all 6 strata and live ConformalAutoETS forecast fan chart on Airline Passengers" width="100%"/>
</p>

---

## Install

```bash
pip install "conformal-ets[fast]"
```

`[fast]` installs `numba` for JIT-compiled state-space filters. Without `[fast]`, `conformal-ets` runs on **NumPy alone** (`pip install conformal-ets`).

> **Companion ecosystem:** Every forecaster in `conformal-ets` is also included in [`pyconformal`](https://github.com/valeman/pyconformal) (`pip install "pyconformal[fast]"` → `from pyconformal import ConformalAutoETS`).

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

## Complete Hyndman ES Replacer Suite

| Classical Hyndman / `statsforecast` Method | `conformal-ets` Drop-in Replacer | Underlying Conformal State-Space Formulation |
|---|---|---|
| `AutoETS` (Hyndman et al. 2008) | **`ConformalAutoETS`** | Automatic multi-family conformal bank + online pinball Hedge |
| `SES` / `SimpleExponentialSmoothing` | **`ConformalSES`** | Conformal `ETS(A,N,N)` & `ETS(M,N,N)` |
| `Holt` | **`ConformalHolt`** | Conformal `ETS(A,A,N)` & `ETS(M,A,N)` |
| `Damped Holt` (`damped=True`) | **`ConformalDampedHolt`** | Conformal `ETS(A,Ad,N)`, `ETS(M,Ad,N)` & log-damped trend |
| Additive `HoltWinters` | **`ConformalHoltWinters`** | Conformal `ETS(A,Ad,A)` with AR-residual correction |
| Multiplicative `HoltWinters` | **`ConformalMultHoltWinters`** | Conformal `ETS(M,Ad,M)` & log-additive damped seasonal |
| `stlf(method="ets")` | **`ConformalSTLF`** | Causal STL-style seasonal decomposition + damped ETS (linear & log) |
| `mstl()` + ETS / `statsforecast.MSTL` (Bandara et al. 2021) | **`ConformalMSTL`** | Strictly causal multi-seasonal decomposition (e.g. `(24, 168)`) + damped AR(1) ETS |
| `Theta` / `DynamicOptimizedTheta` | **`ConformalTheta`** | Conformal drift-calibrated Theta (linear & log) |
| `TBATS` (De Livera et al. 2011) | **`ConformalTBATS`** | Online Fourier-harmonic multi-seasonality + AR(2) + local volatility |
| `TSB` / Croston (Teunter et al. 2011) | **`ConformalTSB`** | Conformal intermittent-demand probability × size smoothing |

---

## Benchmark Results

### Held-Out Multi-Domain Evaluation (208 Series, Strictly Causal Batch-10 Protocol)

Evaluated on an untouched 208-series stratified test benchmark spanning six domains (**M4 Yearly**, **M4 Quarterly**, **M4 Monthly**, **M4 Hourly/Other**, **BOOM Sub-Hourly**, and **BOOM High-Dimensional**) across 11 nominal interval levels (`50%`–`95%`), comparing head-to-head against official `statsforecast.AutoETS` (`statsforecast 2.1.1`) and `CSPAuto` (the #1 conformal baseline from [Manokhin, Nurmatov, Sreenivas & Liang 2026, doi:10.5281/zenodo.24715782](https://doi.org/10.5281/zenodo.24715782)).

| Method | Rel. WIS vs `CSPAuto` (95% CI) | Paired WIS vs `SF:AutoETS` | Rel. MAE vs `CSPAuto` | Paired MAE vs `SF:AutoETS` | Coverage `95 / 90 / 80 / 50%` | CPU Speed |
|---|---|---|---|---|---|---|
| `statsforecast.AutoETS` | `1.0207` | `1.0000` *(baseline)* | `0.9591` | `1.0000` *(baseline)* | — | `1.394 s/ser` (`1.0×`) |
| **`ConformalAutoETS`** | **`0.7160`** `[0.6417–0.7834]` | **`0.6770`** `[0.5798–0.7772]` (**`-32.3%`**) | **`0.8004`** `[0.7516–0.8478]` | **`0.8397`** `[0.7525–0.9226]` (**`-16.0%`**) | **`92.2 / 87.6 / 78.6 / 49.1%`** | **`0.115 s/ser`** (**`12.1× faster`**) |

**Per-Stratum Relative WIS (`ConformalAutoETS` vs `CSPAuto`, `< 1.00` wins — 6/6 strata won):**

| M4 Quarterly | BOOM High-Dim | M4 Monthly | M4 Hourly / Other | BOOM Sub-Hourly | M4 Yearly | **Overall** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`0.382`** | **`0.653`** | **`0.721`** | **`0.878`** | **`0.894`** | **`0.954`** | **`0.7160`** |

<details>
<summary><b>Full 10-Model Validation Breakdown vs Official <code>statsforecast</code> (210 Series)</b></summary>

<br/>

| Method | Relative WIS vs `CSPAuto` | Relative MAE vs `CSPAuto` | CPU Speed | Speedup vs `SF:AutoETS` |
|---|---|---|---|---|
| **`ConformalAutoETS`** | **`0.6325`** `[0.5446–0.7229]` | **`0.7505`** | **`125 ms/ser`** | **`8.0×`** *(paired `-32.6%` WIS, `-19.3%` MAE vs `SF:AutoETS`)* |
| **`ConformalDampedHolt`** | **`0.7643`** *(M4 Yearly: `0.901`)* | **`0.840`** | **`16 ms/ser`** | **`61×`** *(beats full `SF:AutoETS` by `-21.2%` WIS & `-9.6%` MAE)* |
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

</details>

### Reproducing Benchmarks Locally

Run the self-contained 24-series multi-regime benchmark script (Airline Passengers + multiplicative seasonal heavy-tail + heteroscedastic hourly + GARCH/spike + intermittent demand):

```bash
pip install "conformal-ets[fast,bench]"
python project/benchmarks/benchmark_vs_statsforecast.py
```

---

## Why `conformal-ets` Beats Classical ETS

1. **Distribution-free local-volatility conformal intervals:** Replaces homoscedastic Gaussian state-space bands with causal EWMA-MAD volatility-standardized conformal quantiles — robust to skew, heavy tails, and volatility bursts.
2. **True multiplicative-error conformalization:** Calibrates `ETS(M,*,*)` experts on relative residuals `e_t / |ŷ_t|` and scales intervals back by `|ŷ_{t+1}| · s_{t+1}` rather than assuming additive homoscedastic noise.
3. **Robust dual-state filtering & AR residual correction:** Pairs unclipped and Huber-clipped state updates with optional lag-1 and multi-lag seasonal AR error correction so isolated spikes cannot corrupt states.
4. **Heteroscedastic seasonal phase volatility & super-seasonality:** Dedicated phase-volatility, seasonal-phase, and Fourier-harmonic experts capture diurnal/weekly variance shifts (e.g., 3 AM vs 3 PM hourly loads).
5. **Online pinball-loss Hedge with dual-scale forgetting & zero-loss gating:** Adapts expert weights online per quantile group with fast (`0.85`) and slow (`0.985`) forgetting, gated against stale-weight dilution on flat regimes and initialized by a strictly causal trailing-history WIS cross-validation prior.
6. **Non-crossing rearrangement & positivity floors:** Guarantees `0.00%` quantile crossings across arbitrary confidence levels.

---

## Citation

If you use `conformal-ets` in research or production, please cite:

```bibtex
@software{manokhin2026conformalets,
  author       = {Manokhin, Valery},
  title        = {conformal-ets: Fast, Distribution-Free Conformal Exponential Smoothing for Point and Probabilistic Forecasting},
  year         = {2026},
  version      = {0.1.1},
  url          = {https://github.com/valeman/conformal-ets}
}
```

See also the companion library [`pyconformal`](https://github.com/valeman/pyconformal) and the large-scale conformal forecasting study (Manokhin, Nurmatov, Sreenivas & Liang 2026, [doi:10.5281/zenodo.24715782](https://doi.org/10.5281/zenodo.24715782)).

## License

MIT License. Copyright (c) 2026 Valery Manokhin.
