<div align="center">

# conformal-ets

**Fast, distribution-free conformal exponential smoothing for point and probabilistic forecasting.**

[![PyPI version](https://img.shields.io/pypi/v/conformal-ets?color=2563eb&style=flat-square)](https://pypi.org/project/conformal-ets/)
[![Paper PDF](https://img.shields.io/badge/paper-PDF-b91c1c?style=flat-square)](https://github.com/valeman/conformal-ets/blob/main/project/paper/conformal_ets_paper.pdf)
[![Python](https://img.shields.io/badge/python-3.10%20%7C%203.12%20%7C%203.14-3b82f6?style=flat-square)](https://github.com/valeman/conformal-ets/blob/main/pyproject.toml)
[![Tests](https://github.com/valeman/conformal-ets/actions/workflows/tests.yml/badge.svg)](https://github.com/valeman/conformal-ets/actions/workflows/tests.yml)
[![Dependencies: NumPy only](https://img.shields.io/badge/dependencies-NumPy%20only-0d9488?style=flat-square)](https://github.com/valeman/conformal-ets/blob/main/pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-16a34a?style=flat-square)](https://github.com/valeman/conformal-ets/blob/main/LICENSE)

Drop-in conformal replacers for the complete Hyndman Exponential Smoothing library — AutoETS, SES, Holt, Damped Holt, additive & multiplicative Holt-Winters, STLF, MSTL, Theta, TBATS, and TSB — built in **pure NumPy with optional Numba JIT** and zero statsmodels, statsforecast, SciPy, or R dependencies.

[Install](#install) · [Quickstart](#quickstart) · [Benchmarks](#benchmark-results) · [All 11 Models](#complete-hyndman-es-replacer-suite) · [Paper](#research-paper) · [Citation](#citation)

</div>

---

| **#1 of 84 on 2,811 Datasets** | **#1 of 89 Zero-BOOM Core** | **−32.3% WIS · −16.0% MAE** | **12×–272× Faster · 0 Faults** |
| :---: | :---: | :---: | :---: |
| 0.560 rel. WIS vs Split (−44.0%), 91.8% wins, 0 faults | 0.630 rel. WIS on 158 non-BOOM datasets, 92.8% wins | Paired vs statsforecast AutoETS on 208 held-out series | Also #1 standalone on UCFB v1.1 Track B (0.6483 CRPS) |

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

The `[fast]` extra installs Numba for JIT-compiled state-space filters. Without it, conformal-ets runs on **NumPy alone** (`pip install conformal-ets`).

> **Companion ecosystem:** Every model in conformal-ets is also bundled inside the unified [conformalforecasting](https://github.com/valeman/conformalforecasting) suite (`pip install "conformalforecasting[fast]"`) and evaluated live on [conformalbenchmark.org](https://conformalbenchmark.org).

---

## Quickstart

### Multi-step forecasting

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

### Strictly causal rolling-origin streaming

```python
from conformal_ets import ConformalAutoETS, ConformalMSTL

model = ConformalAutoETS(seasonal_period=12).fit(y[:120])
res = model.run(y[120:], alpha=[0.05, 0.10, 0.20, 0.50], batch_size=6)
print(f"WIS: {res.wis:.3f} | MAE: {res.mae:.3f} | Cov90: {res.coverage[1]:.3f} | Cov95: {res.coverage[0]:.3f}")

# Multi-seasonal hourly data (daily + weekly cycles)
mstl = ConformalMSTL(seasonal_periods=(24, 168)).fit(hourly_train)
fc_hourly = mstl.forecast(h=24, level=(80, 95))
```

---

## Complete Hyndman ES Replacer Suite

| Classical Hyndman / statsforecast Method | conformal-ets Drop-in Replacer | Underlying Conformal State-Space Formulation |
|---|---|---|
| AutoETS (Hyndman et al. 2008) | **ConformalAutoETS** | Automatic multi-family conformal bank + online pinball Hedge |
| SES / SimpleExponentialSmoothing | **ConformalSES** | Conformal ETS(A,N,N) & ETS(M,N,N) |
| Holt | **ConformalHolt** | Conformal ETS(A,A,N) & ETS(M,A,N) |
| Damped Holt | **ConformalDampedHolt** | Conformal ETS(A,Ad,N), ETS(M,Ad,N) & log-damped trend |
| Additive Holt-Winters | **ConformalHoltWinters** | Conformal ETS(A,Ad,A) with AR-residual correction |
| Multiplicative Holt-Winters | **ConformalMultHoltWinters** | Conformal ETS(M,Ad,M) & log-additive damped seasonal |
| STLF (STL + ETS) | **ConformalSTLF** | Causal STL-style seasonal decomposition + damped ETS (linear & log) |
| MSTL + ETS (Bandara et al. 2021) | **ConformalMSTL** | Strictly causal multi-seasonal decomposition + damped AR(1) ETS |
| Theta / DynamicOptimizedTheta | **ConformalTheta** | Conformal drift-calibrated Theta (linear & log) |
| TBATS (De Livera et al. 2011) | **ConformalTBATS** | Online Fourier-harmonic multi-seasonality + AR(2) + local volatility |
| TSB / Croston (Teunter et al. 2011) | **ConformalTSB** | Conformal intermittent-demand probability × size smoothing |

---

## Benchmark Results

### Large-Scale 2,811-Dataset Streaming Benchmark (84 Methods) & Zero-BOOM 158-Dataset Core (89 Methods)

Across all **2,983 non-held datasets** evaluated under the strictly causal batch-10 streaming protocol, **ConformalAutoETS** finishes with **0 failed series, 0 NaNs, 0 infinite bounds, and 0 refusals**, ranking **#1 overall** on both the full 5-collection balanced leaderboard (*Set A*, 2,811 common datasets weighted equally at 20% per collection: BOOM 2,659, LOTSA 57, TIME 48, classic `fpp` 25, `fev`/GiftEval/Chronos 22) and the zero-BOOM 4-collection core (*Set V1*, 158 common datasets weighted equally at 25% per collection):

| Method | Set A Rel. WIS (2,811 ds, 95% CI) | Set A MASE | Set A Win % | Set A Cov95 | Set V1 Rel. WIS (158 Zero-BOOM ds) | Set V1 Win % | Faults |
|---|---:|---:|---:|---:|---:|---:|---:|
| **ConformalAutoETS** | **0.560** (0.514–0.609) | **0.568** | **91.8%** | 93.2% | **0.630** (0.571–0.687) | 92.8% | **0** |
| ConformalAutoForecast | 0.580 (0.533–0.630) | 0.587 | **91.8%** | 94.3% | **0.630** (0.574–0.685) | **93.5%** | **0** |
| ConformalAutoARIMA | 0.593 (0.546–0.643) | 0.599 | 90.3% | 94.4% | 0.647 (0.588–0.702) | 91.5% | **0** |
| ConformalAutoTheta | 0.614 (0.567–0.666) | 0.625 | 87.2% | 94.7% | 0.672 (0.610–0.730) | 88.7% | **0** |
| ConformalAutoMFLES | 0.618 (0.568–0.670) | 0.628 | 87.5% | 94.3% | 0.674 (0.613–0.733) | 88.2% | **0** |
| ConformalAutoTBATS | 0.641 (0.587–0.699) | 0.654 | 82.4% | 94.4% | 0.712 (0.645–0.781) | 81.7% | **0** |
| CSP_auto_plus2 | 0.642 (0.593–0.698) | 0.639 | 85.6% | 94.0% | 0.705 (0.643–0.767) | 85.8% | 0 |
| AgACI_EnbPI | 0.776 (0.726–0.825) | 0.787 | 79.3% | 92.7% | 0.776 (0.718–0.829) | 81.5% | 0 |
| BCACI_clip | 0.780 (0.736–0.824) | 0.838 | 71.9% | 93.2% | 0.818 (0.766–0.863) | 72.9% | 0 |
| Laplace_skaters | 0.943 (0.838–1.082) | 0.835 | 59.3% | 95.0% | 1.038 (0.917–1.188) | 57.6% | 0 |
| SplitConformal *(baseline)* | 1.000 | 1.000 | 52.4% | 89.9% | 1.000 | 55.4% | 0 |

### UCFB v1.1 Dual-Horizon Benchmark ([conformalbenchmark.org](https://conformalbenchmark.org))

- **Track A (One-Step Online, 336 units across 7 equal-weight pillars, 18 methods):** **#3 overall** at **0.6550 rel. WIS** (0.5920–0.7179, DM t = −8.52, BH-FDR p = 3.37e-15, inside 90% MCS at p = 0.727, 300/336 wins vs SplitConformal, **0 faults**) in **0.191 s median** (**48× faster** than Laplace_skaters at 9.228 s); **0.6368 rel. WIS** (115/128 wins) on the 128-unit sealed lockbox.
- **Track B (Multi-Step Batch Rollouts, 242 views / 2,534 windows, 13 methods):** **#2 overall and #1 standalone statistical model** at **0.6483 rel. CRPS** vs Laplace_0.17.0 (0.5811–0.7192, DM t = −7.98, BH-FDR p = 3.75e-13, inside 90% MCS at p = 0.108, **93.0% Cov95**, **0 faults**, **9.3× faster** than Laplace); **0.6055 rel. CRPS** with **95.2% empirical 95% coverage** on the 88-view / 847-window sealed lockbox.

### Held-Out Multi-Domain Evaluation (208 Series, Strictly Causal Batch-10 Protocol)

Evaluated on an untouched 208-series stratified test benchmark spanning six domains (**M4 Yearly**, **M4 Quarterly**, **M4 Monthly**, **M4 Hourly/Other**, **BOOM Sub-Hourly**, and **BOOM High-Dimensional**) across 11 nominal interval levels (50%–95%), comparing head-to-head against official statsforecast AutoETS (v2.1.1) and CSPAuto — the #1 conformal baseline across 50,143 series from [Manokhin, Nurmatov, Sreenivas & Liang (2026), doi:10.5281/zenodo.24715782](https://doi.org/10.5281/zenodo.24715782).

| Method | Rel. WIS vs CSPAuto (95% CI) | Paired WIS vs SF:AutoETS | Rel. MAE vs CSPAuto | Paired MAE vs SF:AutoETS | Coverage 95 / 90 / 80 / 50% | CPU Speed |
|---|---|---|---|---|---|---|
| statsforecast AutoETS | 1.0207 | 1.0000 *(baseline)* | 0.9591 | 1.0000 *(baseline)* | — | 1.394 s/ser (1.0×) |
| **ConformalAutoETS** | **0.7160** (0.6417–0.7834) | **0.6770** (0.5798–0.7772, **−32.3%**) | **0.8004** (0.7516–0.8478) | **0.8397** (0.7525–0.9226, **−16.0%**) | **92.2 / 87.6 / 78.6 / 49.1%** | **0.115 s/ser (12.1× faster)** |

**Per-Stratum Relative WIS (ConformalAutoETS vs CSPAuto — values below 1.00 win; 6 of 6 strata won):**

| M4 Quarterly | BOOM High-Dim | M4 Monthly | M4 Hourly / Other | BOOM Sub-Hourly | M4 Yearly | **Overall** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0.382** | **0.653** | **0.721** | **0.878** | **0.894** | **0.954** | **0.7160** |

**Double-Seasonal (24, 168) MSTL Comparison (Heavy-Tailed Heteroscedastic Hourly Streams):**

| Method | WIS | MAE | Empirical 90% Coverage | CPU Speed |
|---|---|---|---|---|
| statsforecast MSTL | 2.585 | 4.413 | 68.3% *(−21.7% undercoverage)* | 14,366 ms/ser (1.0×) |
| **ConformalMSTL** | **2.481** | 4.495 | **90.0%** *(exact target)* | **52.8 ms/ser (272× faster)** |

<details>
<summary><b>Full 10-Model Validation Breakdown vs Official statsforecast (210 Series)</b></summary>

<br/>

| Method | Relative WIS vs CSPAuto | Relative MAE vs CSPAuto | CPU Speed | Speedup vs SF:AutoETS |
|---|---|---|---|---|
| **ConformalAutoETS** | **0.6325** (0.5446–0.7229) | **0.7505** | **125 ms/ser** | **8.0×** *(paired −32.6% WIS, −19.3% MAE)* |
| **ConformalDampedHolt** | **0.7643** *(M4 Yearly: 0.901)* | **0.840** | **16 ms/ser** | **61×** *(beats full SF:AutoETS by −21.2% WIS)* |
| **ConformalSES** | **0.8100** | **0.889** | **14 ms/ser** | **71×** |
| **ConformalTheta** | **0.8687** | **0.916** | **14 ms/ser** | **71×** *(vs SF:DOTM 1.0238)* |
| **ConformalHolt** | **0.8761** | **0.924** | **14 ms/ser** | **71×** *(vs SF:Holt 1.1199)* |
| **ConformalSTLF** | **0.8979** | **0.931** | **14 ms/ser** | **71×** |
| **ConformalHoltWinters** | **0.9240** | **0.946** | **2.6 ms/ser** | **174×** *(vs SF:HoltWinters 1.0956)* |
| **ConformalMultHoltWinters** | **0.9476** | **0.961** | **14 ms/ser** | **71×** |
| **ConformalTBATS** | **0.9935** | **0.985** | **13 ms/ser** | **77×** |
| **ConformalTSB** | *0.535 on intermittent BOOM sub-hourly* | — | **5.7 ms/ser** | **175×** |
| *statsforecast DOTM* | *1.0238* | *0.953* | *450 ms/ser* | *2.2×* |
| *statsforecast AutoETS* | *1.0483* | *0.9296* | *996 ms/ser* | *1.0×* |
| *statsforecast HoltWinters* | *1.0956* | *0.991* | *452 ms/ser* | *2.2×* |
| *statsforecast Holt* | *1.1199* | *1.012* | *298 ms/ser* | *3.3×* |

</details>

### Reproducing Benchmarks Locally

Run the self-contained 24-series multi-regime benchmark script (Box-Jenkins Airline Passengers + multiplicative heavy-tailed seasonal + heteroscedastic hourly + GARCH/spike + intermittent demand):

```bash
pip install "conformal-ets[fast,bench]"
python project/benchmarks/benchmark_vs_statsforecast.py
```

---

## Why conformal-ets Beats Classical ETS

1. **Distribution-free local-volatility conformal intervals:** Replaces homoscedastic Gaussian state-space bands with causal EWMA-MAD volatility-standardized conformal quantiles — robust to skewness, heavy tails, and volatility clustering.
2. **True multiplicative-error conformalization:** Calibrates ETS(M,\*,\*) experts on relative residuals eₜ / |ŷₜ| and scales intervals back proportionally by |ŷₜ₊₁| · σ̂ₜ₊₁ rather than assuming additive noise.
3. **Robust dual-state filtering & AR residual correction:** Pairs unclipped and Huber-clipped state updates with lag-1 and multi-lag seasonal AR residual correction so isolated spikes cannot corrupt level, trend, or seasonal states.
4. **Heteroscedastic seasonal phase volatility & causal MSTL:** Dedicated phase-volatility, seasonal-phase, Fourier-harmonic, and strictly causal multi-seasonal decomposition experts capture diurnal and weekly variance shifts without expensive two-sided LOESS refits.
5. **Online pinball-loss Hedge with dual-scale forgetting & zero-loss gating:** Adapts expert weights online per quantile group with fast (0.85) and slow (0.985) forgetting, gated against stale-weight dilution on flat regimes and initialized by a strictly causal trailing-history WIS cross-validation prior.
6. **Non-crossing rearrangement & positivity floors:** Guarantees 0.00% quantile crossings across arbitrary confidence levels.

---

## Research Paper

The companion technical paper — **ConformalETS: Distribution-Free Conformal Exponential Smoothing for Accurate, Fast, and Calibrated Probabilistic Forecasting** (Valery Manokhin, December 2026) — includes the complete mathematical formulation, four structural propositions (strict causality, non-crossing, zero-loss dominance stability, bounded single-spike influence), full benchmark tables, and vector figures:

- **PDF:** [project/paper/conformal_ets_paper.pdf](https://github.com/valeman/conformal-ets/blob/main/project/paper/conformal_ets_paper.pdf)
- **LaTeX source & figure script:** [project/paper/conformal_ets_paper.tex](https://github.com/valeman/conformal-ets/blob/main/project/paper/conformal_ets_paper.tex) · [project/paper/make_figures.py](https://github.com/valeman/conformal-ets/blob/main/project/paper/make_figures.py)

---

## Citation

If you use conformal-ets in research or production, please cite:

```bibtex
@article{manokhin2026conformalets,
  author  = {Manokhin, Valery},
  title   = {ConformalETS: Distribution-Free Conformal Exponential Smoothing for Accurate, Fast, and Calibrated Probabilistic Forecasting},
  year    = {2026},
  url     = {https://github.com/valeman/conformal-ets}
}
```

See also the unified [conformalforecasting](https://github.com/valeman/conformalforecasting) suite, the live dual-horizon benchmark portal [conformalbenchmark.org](https://conformalbenchmark.org), and the large-scale conformal forecasting study ([Manokhin, Nurmatov, Sreenivas & Liang 2026, doi:10.5281/zenodo.24715782](https://doi.org/10.5281/zenodo.24715782)).

## License

MIT License. Copyright (c) 2026 Valery Manokhin.
