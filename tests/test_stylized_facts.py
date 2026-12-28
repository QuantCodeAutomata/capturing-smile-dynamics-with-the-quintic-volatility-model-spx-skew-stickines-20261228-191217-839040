"""Unit tests of the stylized-fact statistics (paper Section 4, Figures 8-9) on synthetic data."""

from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest
from scipy.signal import lfilter

from src.config import SF_DAYS_PER_YEAR, SF_PARAMS, SF_XI0
from src.spx_mc import QuinticParams, simulate_long_path
from src.stylized_facts import (
    abs_return_acf,
    aggregated_moments,
    leverage_correlation,
    power_law_fit,
    realized_variance_from_intraday,
    zumbach_curves,
)


def test_acf_iid_is_zero() -> None:
    r = np.random.default_rng(0).standard_normal(50_000)
    acf = abs_return_acf(r, np.arange(5, 251))
    assert np.max(np.abs(acf)) < 0.03


def test_power_law_fit_recovers_exponent() -> None:
    lags = np.arange(5, 251, dtype=float)
    a, b = power_law_fit(lags, 0.6 * lags ** -0.35)
    assert a == pytest.approx(0.6, rel=1e-4)
    assert b == pytest.approx(0.35, rel=1e-4)


def test_gaussian_aggregated_moments_near_zero() -> None:
    r = np.random.default_rng(1).standard_normal(20_000)
    m = aggregated_moments(r, (1, 10), n_boot=50, seed=2)
    assert np.all(np.abs(m.skew) < 0.1)
    assert np.all(np.abs(m.kurt) < 0.2)
    assert np.all(m.skew_lo <= m.skew) and np.all(m.skew <= m.skew_hi)
    assert np.all(m.kurt_lo <= m.kurt_hi)


def test_leverage_correlation_sign() -> None:
    rng = np.random.default_rng(3)
    n = 50_000
    eps = rng.standard_normal(n)
    # volatility driven by past returns with a negative loading: built-in leverage
    log_vol = np.zeros(n)
    for t in range(1, n):
        log_vol[t] = 0.95 * log_vol[t - 1] - 0.1 * eps[t - 1]
    r = np.exp(log_vol) * eps
    lags, lev = leverage_correlation(r, 10)
    assert lev[lags == 1][0] < -0.05
    assert np.mean(lev[(lags >= 1) & (lags <= 10)]) < -0.03
    assert abs(np.mean(lev[lags < 0])) < 0.03


def test_zumbach_zero_for_time_reversible() -> None:
    rng = np.random.default_rng(4)
    n = 100_000
    # stochastic volatility with an exogenous (time-reversible) AR(1) log-vol and intraday RV
    log_vol = lfilter([1.0], [1.0, -0.97], 0.08 * rng.standard_normal(n))
    intra = np.exp(log_vol)[:, None] * rng.standard_normal((n, 20)) / np.sqrt(20)
    r, rv = intra.sum(axis=1), (intra**2).sum(axis=1)
    z = zumbach_curves(r, 252 * rv, 10)
    assert abs(z.z[-1]) < 0.1
    assert z.rho_plus[0] > 0.1


def test_zumbach_positive_for_garch() -> None:
    rng = np.random.default_rng(5)
    n, m = 40_000, 20
    omega, a, b = 0.05, 0.1, 0.85
    h = 1.0
    r, rv = np.empty(n), np.empty(n)
    for t in range(n):
        intra = np.sqrt(h / m) * rng.standard_normal(m)
        r[t], rv[t] = intra.sum(), (intra**2).sum()
        h = omega + a * r[t] ** 2 + b * h
    z = zumbach_curves(r, 252 * rv, 10)
    assert z.z[-1] > 0.1
    single = zumbach_curves(r, 252 * rv, 10, normalization="single")
    assert np.all(np.isfinite(single.z))


def test_realized_variance_session_filter() -> None:
    local = pd.date_range("2015-03-02 04:00", "2015-03-02 19:55", freq="5min", tz="America/New_York")
    rng = np.random.default_rng(6)
    close = 100 * np.exp(np.cumsum(0.001 * rng.standard_normal(local.size)))
    bars = pd.DataFrame({"timestamp": local.tz_convert("UTC"), "close": close})
    rv = realized_variance_from_intraday(bars)
    session = (local.hour * 60 + local.minute >= 570) & (local.hour * 60 + local.minute < 960)
    assert session.sum() == 78
    expected = np.sum(np.diff(np.log(close[session])) ** 2)
    assert len(rv) == 1
    assert rv.iloc[0] == pytest.approx(expected)
    assert rv.index[0] == pd.Timestamp("2015-03-02")


def test_simulate_long_path_shapes() -> None:
    r, rv = simulate_long_path(300, 12, SF_DAYS_PER_YEAR, QuinticParams(**SF_PARAMS), SF_XI0, seed=7,
                               chunk_days=128)
    assert r.shape == (300,) and rv.shape == (300,)
    assert np.all(rv > 0) and np.all(np.isfinite(r))


@pytest.mark.market_data
@pytest.mark.skipif(not os.environ.get("DATALOADER_API_KEY"), reason="DATALOADER_API_KEY is not set")
def test_spy_5m_session_has_78_bars() -> None:
    from data.data_loader import load_ohlcv

    bars, _ = load_ohlcv(["SPY"], "2015-03-02", "2015-03-06", "5m")
    rv = realized_variance_from_intraday(bars)
    assert len(rv) == 5
    assert np.all(rv > 0) and np.all(rv < 1e-3)
