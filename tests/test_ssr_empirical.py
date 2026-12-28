"""Unit tests of the empirical SSR building blocks (paper Section 3.2, Figure 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.black import bs_call
from src.ssr_empirical import (constant_maturity, constant_maturity_changes, expiry_day_smile,
                               filter_outliers, parity_forward, rolling_beta, rolling_ssr,
                               smile_fit, summarize, term_structure_screen)


def test_parity_forward_recovers_forward_and_discount() -> None:
    fwd, disc, t, vol = 2500.0, 0.98, 0.5, 0.2
    strikes = np.arange(2200.0, 2801.0, 25.0)
    calls = disc * bs_call(fwd, vol, t, strikes)
    puts = calls - disc * (fwd - strikes)
    f_hat, d_hat = parity_forward(strikes, calls, puts)
    assert f_hat == pytest.approx(fwd, rel=1e-10)
    assert d_hat == pytest.approx(disc, rel=1e-10)


def test_parity_forward_falls_back_to_unit_discount() -> None:
    strikes = np.array([2475.0, 2500.0])
    calls, puts = np.array([60.0, 45.0]), np.array([30.0, 40.0])
    f_hat, d_hat = parity_forward(strikes, calls, puts)
    assert d_hat == 1.0
    assert f_hat == pytest.approx(np.median([2475 + 30, 2500 + 5]))


def test_smile_fit_exact_on_quadratic_smile() -> None:
    k = np.linspace(-0.1, 0.1, 11)
    vols = 0.2 - 0.6 * k + 1.5 * k**2
    atm, slope = smile_fit(k, vols, half_width=0.1)
    assert atm == pytest.approx(0.2, abs=1e-12)
    assert slope == pytest.approx(-0.6, abs=1e-10)


def test_smile_fit_requires_both_sides() -> None:
    k = np.linspace(-0.1, -0.01, 8)
    assert np.isnan(smile_fit(k, 0.2 - 0.5 * k, half_width=0.2)[0])


def test_expiry_day_smile_recovers_atm_and_skew() -> None:
    fwd, disc, t = 3000.0, 0.99, 0.25
    strikes = np.arange(2700.0, 3301.0, 25.0)
    k = np.log(strikes / fwd)
    vols = 0.18 - 0.5 * k + 0.8 * k**2
    calls = disc * bs_call(fwd, vols, t, strikes)
    puts = calls - disc * (fwd - strikes)
    res = expiry_day_smile(strikes, calls, puts, t)
    assert res["forward"] == pytest.approx(fwd, rel=1e-8)
    assert res["discount"] == pytest.approx(disc, rel=1e-8)
    assert res["atm_iv"] == pytest.approx(0.18, abs=1e-6)
    assert res["skew_slope"] == pytest.approx(-0.5, abs=1e-4)


def test_constant_maturity_exact_for_flat_vol() -> None:
    t = np.array([0.05, 0.2, 0.4, 0.9, 1.2])
    for tenor in (1 / 12, 0.25, 0.5, 1.0):
        sigma, skew = constant_maturity(t, np.full(5, 0.2), np.full(5, -0.3), tenor)
        assert sigma == pytest.approx(0.2, abs=1e-14)
        assert skew == pytest.approx(-0.3, abs=1e-14)


def test_constant_maturity_linear_total_variance() -> None:
    t = np.array([0.2, 0.3])
    v = np.array([0.2, 0.25])
    sigma, _ = constant_maturity(t, v, np.array([-0.4, -0.3]), 0.25)
    w = 0.5 * 0.2**2 * 0.2 + 0.5 * 0.25**2 * 0.3
    assert sigma == pytest.approx(np.sqrt(w / 0.25), abs=1e-14)


def test_constant_maturity_flat_extrapolation() -> None:
    sigma, skew = constant_maturity(np.array([0.1, 0.2]), np.array([0.15, 0.18]),
                                    np.array([-0.9, -0.6]), 1.0)
    assert (sigma, skew) == (0.18, -0.6)


def _synthetic(n: int = 600, beta: float = -0.6, seed: int = 0) -> tuple[pd.Series, pd.Series]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    d_logs = pd.Series(rng.normal(0, 0.01, n), index=idx)
    d_iv = beta * d_logs + pd.Series(rng.normal(0, 0.001, n), index=idx)
    return d_iv, d_logs


def test_rolling_beta_matches_ols_on_window() -> None:
    d_iv, d_logs = _synthetic()
    d_iv.iloc[[10, 200, 201]] = np.nan
    beta = rolling_beta(d_iv, d_logs, 120)
    t = 300
    x, y = d_logs.iloc[t - 119:t + 1], d_iv.iloc[t - 119:t + 1]
    ok = x.notna() & y.notna()
    expected = np.cov(x[ok], y[ok])[0, 1] / np.var(x[ok], ddof=1)
    assert beta.iloc[t] == pytest.approx(expected, rel=1e-9)
    assert beta.iloc[:59].isna().all()


def test_rolling_ssr_recovers_known_ratio() -> None:
    d_iv, d_logs = _synthetic(beta=-0.6)
    skew = pd.Series(-0.4, index=d_logs.index)
    ssr = rolling_ssr(d_iv, d_logs, skew, 120).dropna()
    assert ssr.mean() == pytest.approx(1.5, abs=0.02)
    assert (ssr > 0).all()


def test_rolling_ssr_has_no_look_ahead() -> None:
    d_iv, d_logs = _synthetic()
    skew = pd.Series(-0.4, index=d_logs.index)
    base = rolling_ssr(d_iv, d_logs, skew, 120)
    shocked_iv, shocked_logs = d_iv.copy(), d_logs.copy()
    shocked_iv.iloc[400:] *= -5.0
    shocked_logs.iloc[400:] += 0.05
    shocked = rolling_ssr(shocked_iv, shocked_logs, skew, 120)
    pd.testing.assert_series_equal(base.iloc[:400], shocked.iloc[:400])
    assert not np.isclose(base.iloc[400], shocked.iloc[400])


def test_filter_outliers_removes_spike_only() -> None:
    rng = np.random.default_rng(1)
    idx = pd.bdate_range("2016-01-01", periods=400)
    s = pd.Series(1.3 + 0.05 * rng.standard_normal(400), index=idx)
    s.iloc[300] = 5.0
    filtered = filter_outliers(s, 120, 2.0)
    assert idx[300] not in filtered.index
    assert len(filtered) >= 0.9 * len(s)


def test_filter_outliers_uses_past_only() -> None:
    idx = pd.bdate_range("2016-01-01", periods=300)
    s = pd.Series(np.linspace(1.0, 1.5, 300), index=idx)
    future = s.copy()
    future.iloc[250:] = 10.0
    a, b = filter_outliers(s, 120, 2.0), filter_outliers(future, 120, 2.0)
    pd.testing.assert_series_equal(a[a.index < idx[250]], b[b.index < idx[250]], check_freq=False)


def test_summarize_share_in_range() -> None:
    stats = summarize(pd.Series([0.5, 1.0, 1.5, 2.5]), (0.9, 2.0))
    assert stats["share_in_range"] == 0.5
    assert stats["median"] == 1.25


def test_term_structure_screen_rejects_single_bad_print() -> None:
    t = np.array([0.1, 0.3, 0.6, 0.9, 1.2])
    v = np.array([0.15, 0.16, 0.17, 0.25, 0.18])
    keep = term_structure_screen(t, v, 0.015, 0.10)
    assert keep.tolist() == [True, True, True, False, True]
    assert term_structure_screen(t[:2], v[:2], 0.015, 0.10).all()


def test_constant_maturity_changes_ignore_expiry_set_switches() -> None:
    days = pd.bdate_range("2017-01-02", periods=4)
    expiries = pd.to_datetime(["2017-06-16", "2017-12-15", "2018-01-19", "2018-06-15"])
    level = {days[0]: 0.15, days[1]: 0.16, days[2]: 0.16, days[3]: 0.14}
    rows = []
    for d in days:
        for e in expiries:
            if e == expiries[2] and d in (days[1], days[3]):
                continue  # this expiry trades only on some days
            t = (e - d).days / 365.0
            rows.append({"date": d, "expiry": e, "maturity": t,
                         "atm_iv": level[d] + 0.02 * t, "skew_slope": -0.3})
    d_iv = constant_maturity_changes(pd.DataFrame(rows), 1.0, days)
    expected = [np.nan, 0.01, 0.0, -0.02]
    np.testing.assert_allclose(d_iv.to_numpy(), expected, atol=2e-4)
