"""Test suite for standalone conformal-ets."""

from __future__ import annotations

import ast
import copy
import inspect
import pathlib
import pickle
import sys

import numpy as np
import pytest

import conformal_ets as ce
from conformal_ets import (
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
    coverage,
    interval_score,
    mae,
    pinball_loss,
    rmse,
    smape,
    wis,
)

ALL_CLASSES = [
    ConformalAutoETS,
    ConformalSES,
    ConformalHolt,
    ConformalDampedHolt,
    ConformalHoltWinters,
    ConformalMultHoltWinters,
    ConformalSTLF,
    ConformalMSTL,
    ConformalTheta,
    ConformalTBATS,
    ConformalTSB,
]


def _seasonal_series(n: int = 160, m: int = 12, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=np.float64)
    trend = 50.0 + 0.15 * t
    seas = 8.0 * np.sin(2.0 * np.pi * t / m) + 3.0 * np.cos(4.0 * np.pi * t / m)
    return trend + seas + rng.normal(0.0, 1.5, size=n)


def _intermittent_series(n: int = 120, seed: int = 1) -> np.ndarray:
    rng = np.random.default_rng(seed)
    active = rng.random(n) < 0.35
    sizes = rng.gamma(2.0, 4.0, size=n)
    return np.where(active, sizes, 0.0)


def test_numpy_only_imports():
    """Package must import only stdlib, numpy, optional numba, and itself."""
    src = pathlib.Path(ce.__file__).parent
    allowed = set(sys.stdlib_module_names) | {"numpy", "numba", "conformal_ets"}
    bad = []
    for p in sorted(src.glob("*.py")):
        if p.name.startswith("."):
            continue
        for node in ast.walk(ast.parse(p.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Import):
                for a in node.names:
                    m = a.name.split(".")[0]
                    if m not in allowed:
                        bad.append((p.name, m))
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                m = node.module.split(".")[0]
                if m not in allowed:
                    bad.append((p.name, m))
    assert bad == []


@pytest.mark.parametrize("cls", ALL_CLASSES)
def test_strict_causality(cls):
    """Perturbing future observations y[k:] must change predictions before k by exactly 0.0."""
    y = _intermittent_series(120, seed=7) if cls is ConformalTSB else _seasonal_series(140, m=12, seed=3)
    y_train, y_test = y[:90], y[90:].copy()
    y_pert = y_test.copy()
    k = 20
    y_pert[k:] += 1e4

    kwargs = {"seasonal_period": 12} if cls in (ConformalAutoETS, ConformalHoltWinters, ConformalMultHoltWinters, ConformalSTLF, ConformalTBATS) else {}
    r1 = cls(**kwargs).fit(y_train).run(y_test, alpha=[0.05, 0.1, 0.2, 0.5], batch_size=5)
    r2 = cls(**kwargs).fit(y_train).run(y_pert, alpha=[0.05, 0.1, 0.2, 0.5], batch_size=5)

    assert isinstance(r1, ETSResult)
    assert np.all(np.isfinite(r1.intervals))
    assert np.all(np.isfinite(r1.predictions))
    np.testing.assert_array_equal(r1.intervals[:k], r2.intervals[:k])
    np.testing.assert_array_equal(r1.predictions[:k], r2.predictions[:k])
    assert np.isfinite(r1.wis) and r1.wis >= 0.0
    assert np.isfinite(r1.mae) and r1.mae >= 0.0
    assert np.isfinite(r1.rmse) and r1.rmse >= r1.mae - 1e-12


@pytest.mark.parametrize("cls", ALL_CLASSES)
def test_non_crossing_and_unsorted_alphas(cls):
    """Prediction intervals must never cross and must be invariant to alpha order."""
    y = _intermittent_series(110, seed=2) if cls is ConformalTSB else _seasonal_series(130, m=12, seed=4)
    kwargs = {"seasonal_period": 12} if cls in (ConformalAutoETS, ConformalHoltWinters, ConformalMultHoltWinters, ConformalSTLF, ConformalTBATS) else {}
    r_asc = cls(**kwargs).fit(y[:90]).run(y[90:110], alpha=[0.05, 0.1, 0.2, 0.5], batch_size=4)
    r_desc = cls(**kwargs).fit(y[:90]).run(y[90:110], alpha=[0.5, 0.1, 0.2, 0.05], batch_size=4)

    lo = r_asc.intervals[:, 0, :]
    hi = r_asc.intervals[:, 1, :]
    assert np.all(lo[:, :-1] <= lo[:, 1:] + 1e-12)
    assert np.all(hi[:, :-1] >= hi[:, 1:] - 1e-12)
    assert np.all(lo <= r_asc.predictions[:, None] + 1e-12)
    assert np.all(hi >= r_asc.predictions[:, None] - 1e-12)

    np.testing.assert_allclose(r_desc.intervals[:, :, 3], r_asc.intervals[:, :, 0], rtol=0, atol=1e-12)
    np.testing.assert_allclose(r_desc.intervals[:, :, 1], r_asc.intervals[:, :, 1], rtol=0, atol=1e-12)
    np.testing.assert_allclose(r_desc.intervals[:, :, 2], r_asc.intervals[:, :, 2], rtol=0, atol=1e-12)
    np.testing.assert_allclose(r_desc.intervals[:, :, 0], r_asc.intervals[:, :, 3], rtol=0, atol=1e-12)


@pytest.mark.parametrize("cls", ALL_CLASSES)
def test_forecast_multistep_non_mutating(cls):
    """forecast(h, level=...) produces valid intervals without mutating fitted state."""
    y = _intermittent_series(110, seed=5) if cls is ConformalTSB else _seasonal_series(130, m=12, seed=6)
    kwargs = {"seasonal_period": 12} if cls in (ConformalAutoETS, ConformalHoltWinters, ConformalMultHoltWinters, ConformalSTLF, ConformalTBATS) else {}
    m1 = cls(**kwargs).fit(y[:100])
    m2 = cls(**kwargs).fit(y[:100])

    fc = m1.forecast(h=12, level=(80, 95))
    assert isinstance(fc, ForecastResult)
    assert fc.mean.shape == (12,)
    assert fc.intervals.shape == (12, 2, 2)
    assert np.all(fc.lower[:, 1] <= fc.lower[:, 0] + 1e-12)
    assert np.all(fc.upper[:, 1] >= fc.upper[:, 0] - 1e-12)

    r1 = m1.run(y[100:110], alpha=0.1, batch_size=2)
    r2 = m2.run(y[100:110], alpha=0.1, batch_size=2)
    np.testing.assert_array_equal(r1.intervals, r2.intervals)
    np.testing.assert_array_equal(r1.predictions, r2.predictions)


@pytest.mark.parametrize("cls", ALL_CLASSES)
def test_zero_arg_init_pickle_deepcopy_and_docstrings(cls):
    """Every class supports zero-arg construction, docstrings, pickle, deepcopy, get_params."""
    assert (cls.__dict__.get("__doc__") or "").strip()
    inst = cls()
    assert isinstance(inst.get_params(), dict)
    rt = pickle.loads(pickle.dumps(inst))
    dc = copy.deepcopy(inst)
    assert type(rt) is cls and type(dc) is cls
    assert rt.get_params() == inst.get_params()
    try:
        from sklearn.base import clone

        cloned = clone(inst)
        assert type(cloned) is cls and cloned.get_params() == inst.get_params()
    except ImportError:
        pass


def test_conformal_mstl_double_seasonality():
    """ConformalMSTL handles explicit double seasonal periods (24, 168) strictly causally."""
    rng = np.random.default_rng(12)
    n = 460
    t = np.arange(n, dtype=np.float64)
    y = 100.0 + 18.0 * np.sin(2.0 * np.pi * t / 24.0) + 10.0 * np.cos(2.0 * np.pi * t / 168.0) + rng.normal(0.0, 2.0, n)
    y_tr, y_te = y[:380], y[380:]
    y_pert = y_te.copy()
    y_pert[30:] += 5000.0

    r1 = ConformalMSTL(seasonal_periods=(24, 168)).fit(y_tr).run(y_te, alpha=[0.05, 0.1, 0.5], batch_size=8)
    r2 = ConformalMSTL(seasonal_periods=(24, 168)).fit(y_tr).run(y_pert, alpha=[0.05, 0.1, 0.5], batch_size=8)
    np.testing.assert_array_equal(r1.intervals[:30], r2.intervals[:30])
    np.testing.assert_array_equal(r1.predictions[:30], r2.predictions[:30])
    assert r1.mae < 4.0
    assert 0.75 <= r1.coverage[1] <= 1.0


def test_edge_cases_and_metrics():
    """Constant, short, negative, and spike series plus pure-NumPy metrics."""
    y_const = np.full(40, 17.5)
    rc = ConformalAutoETS().fit(y_const[:30]).run(y_const[30:], alpha=0.1)
    np.testing.assert_allclose(rc.predictions, 17.5, atol=1e-10)
    assert rc.mae == pytest.approx(0.0, abs=1e-10)
    assert rc.wis == pytest.approx(0.0, abs=1e-10)

    rs = ConformalAutoETS().fit([1.0, 2.0, 3.0]).run([4.0, 5.0], alpha=0.1)
    assert np.all(np.isfinite(rs.intervals))

    y_sp = _seasonal_series(110, m=12, seed=9)
    y_sp[55] = 4000.0
    rsp = ConformalAutoETS(seasonal_period=12).fit(y_sp[:80]).run(y_sp[80:], alpha=0.1, batch_size=5)
    assert np.all(np.isfinite(rsp.intervals))

    assert coverage([1.0, 2.0], [0.5, 2.5], [1.5, 3.5]) == pytest.approx(0.5)
    assert mae([1.0, 3.0], [2.0, 1.0]) == pytest.approx(1.5)
    assert rmse([1.0, 3.0], [2.0, 1.0]) == pytest.approx(np.sqrt(2.5))
    assert smape([10.0, 10.0], [10.0, 10.0]) == pytest.approx(0.0)
    assert pinball_loss([1.0, 2.0], [1.0, 2.0], 0.5) == pytest.approx(0.0)
    assert interval_score([1.0, 2.0], [0.0, 1.0], [2.0, 3.0], 0.1) == pytest.approx(2.0)
    assert wis([1.0, 2.0], np.array([[0.0, 2.0], [1.0, 3.0]]), [1.0, 2.0], 0.1) == pytest.approx(0.1 / 1.5)
