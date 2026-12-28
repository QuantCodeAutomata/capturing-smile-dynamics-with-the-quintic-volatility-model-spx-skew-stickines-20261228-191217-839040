"""Stylized facts of index returns (paper Section 4, Figures 8-9).

Statistics follow Cont (2001) for volatility clustering, aggregational
moments and the leverage effect, and Chicheportiche & Bouchaud (2014, Eq. 25)
for the Zumbach effect.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from scipy.stats import kurtosis, skew

SESSION_OPEN = "09:30"  # regular session start (New York time)
SESSION_CLOSE = "16:00"  # regular session end (New York time)


def session_bars(bars_5m: pd.DataFrame) -> pd.DataFrame:
    """Keep regular-session 5-minute bars whose start lies in [09:30, 16:00) New York time.

    Timestamps are bar starts in UTC; the last regular bar starts at 15:55.
    """
    local = pd.to_datetime(bars_5m["timestamp"], utc=True).dt.tz_convert("America/New_York")
    minutes = local.dt.hour * 60 + local.dt.minute
    keep = (minutes >= 9 * 60 + 30) & (minutes < 16 * 60)
    out = bars_5m.loc[keep].copy()
    out["session_date"] = local[keep].dt.tz_localize(None).dt.normalize()
    return out


def realized_variance_from_intraday(bars_5m: pd.DataFrame) -> pd.Series:
    """Daily realized variance sum_i r_{t,i}^2 of regular-session 5-minute log returns.

    Returns are taken between consecutive bar closes within the same session
    day, so the overnight return is excluded (paper Section 4). Not annualized.
    """
    bars = session_bars(bars_5m).sort_values("timestamp")
    log_close = np.log(bars["close"].to_numpy(float))
    day = bars["session_date"].to_numpy()
    r = np.diff(log_close)
    same_day = day[1:] == day[:-1]
    rv = pd.Series(r[same_day] ** 2, index=pd.DatetimeIndex(day[1:][same_day])).groupby(level=0).sum()
    rv.index.name = "date"
    return rv


def autocorrelation(x: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Sample autocorrelation of x at the given positive lags (full-sample mean and variance)."""
    x = np.asarray(x, float) - np.mean(x)
    denom = np.dot(x, x)
    return np.array([np.dot(x[:-k], x[k:]) / denom for k in np.asarray(lags, int)])


def abs_return_acf(r: np.ndarray, lags: np.ndarray) -> np.ndarray:
    """Autocorrelation of absolute returns |r_t| (volatility clustering, Cont 2001)."""
    return autocorrelation(np.abs(np.asarray(r, float)), lags)


def power_law_fit(lags: np.ndarray, acf: np.ndarray) -> tuple[float, float]:
    """Least-squares fit acf(tau) ~ a tau^(-b); returns (a, b) (Cont 2001, Section 4)."""
    lags = np.asarray(lags, float)
    acf = np.asarray(acf, float)
    (a, b), _ = curve_fit(lambda t, a, b: a * t ** (-b), lags, acf, p0=(acf[0] * lags[0] ** 0.3, 0.3),
                          maxfev=20_000)
    return float(a), float(b)


def aggregate(r: np.ndarray, tau: int) -> np.ndarray:
    """Overlapping tau-day sums of daily log returns."""
    c = np.concatenate([[0.0], np.cumsum(r)])
    return c[tau:] - c[:-tau]


class AggregatedMoments(NamedTuple):
    """Skewness and excess kurtosis of tau-day returns with bootstrap percentile CIs."""

    horizons: np.ndarray
    skew: np.ndarray
    skew_lo: np.ndarray
    skew_hi: np.ndarray
    kurt: np.ndarray
    kurt_lo: np.ndarray
    kurt_hi: np.ndarray


def _block_bootstrap_index(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of one moving-block bootstrap resample of length n (blocks of length `block`)."""
    n_blocks = -(-n // block)
    starts = rng.integers(0, n - block + 1, n_blocks)
    return (starts[:, None] + np.arange(block)[None, :]).ravel()[:n]


def aggregated_moments(r: np.ndarray, horizons: tuple[int, ...], n_boot: int, seed: int,
                       level: float = 0.95) -> AggregatedMoments:
    """Skewness and excess kurtosis of overlapping tau-day log returns (Cont 2001,
    aggregational Gaussianity; paper Figure 8).

    The bootstrap scheme is not specified in the paper: CIs are percentile intervals
    of a moving-block bootstrap of the daily returns with block length max(tau, 1),
    the aggregated statistic being recomputed on each resampled series.
    """
    r = np.asarray(r, float)
    rng = np.random.default_rng(seed)
    q = [(1 - level) / 2, (1 + level) / 2]
    out = {k: [] for k in ("skew", "skew_lo", "skew_hi", "kurt", "kurt_lo", "kurt_hi")}
    for tau in horizons:
        agg = aggregate(r, tau)
        out["skew"].append(skew(agg))
        out["kurt"].append(kurtosis(agg))
        bs_s, bs_k = np.empty(n_boot), np.empty(n_boot)
        for b in range(n_boot):
            agg_b = aggregate(r[_block_bootstrap_index(r.size, max(tau, 1), rng)], tau)
            bs_s[b], bs_k[b] = skew(agg_b), kurtosis(agg_b)
        lo, hi = np.quantile(bs_s, q)
        out["skew_lo"].append(lo)
        out["skew_hi"].append(hi)
        lo, hi = np.quantile(bs_k, q)
        out["kurt_lo"].append(lo)
        out["kurt_hi"].append(hi)
    return AggregatedMoments(np.asarray(horizons), **{k: np.asarray(v) for k, v in out.items()})


def _lagged_corr(a: np.ndarray, b: np.ndarray, lag: int) -> float:
    """Pearson correlation of a_t and b_{t+lag} over the overlapping sample."""
    if lag >= 0:
        x, y = a[: a.size - lag], b[lag:]
    else:
        x, y = a[-lag:], b[: b.size + lag]
    return float(np.corrcoef(x, y)[0, 1])


def leverage_correlation(r: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """Leverage correlation L(tau) = corr(r_t, r_{t+tau}^2) for tau in [-max_lag, max_lag]
    (Cont 2001, leverage effect; paper Figure 8). Returns (lags, L)."""
    r = np.asarray(r, float)
    lags = np.arange(-max_lag, max_lag + 1)
    return lags, np.array([_lagged_corr(r, r**2, int(k)) for k in lags])


class ZumbachCurves(NamedTuple):
    """rho_tilde(+tau), rho_tilde(-tau) and Z(tau) for tau = 1..max_lag."""

    lags: np.ndarray
    rho_plus: np.ndarray
    rho_minus: np.ndarray
    z: np.ndarray


def zumbach_curves(r: np.ndarray, rv_annualized: np.ndarray, max_lag: int,
                   normalization: str = "product") -> ZumbachCurves:
    """Zumbach effect statistics (Chicheportiche & Bouchaud 2014, Eq. 25; paper p.12, Figure 9).

    With s_t = sigma_tilde_t^2 the annualized realized variance of day t and r_t the daily return,
      C(+tau) = < (s_t - <s>) r_{t-tau}^2 >   (past squared return vs future realized variance),
      C(-tau) = < (s_t - <s>) r_{t+tau}^2 >   (past realized variance vs future squared return),
    normalized by
      'product': sqrt( <(s - <s>)^2> <(r^2 - <r^2>)^2> )  (Pearson correlation normalization), or
      'single':  sqrt( <(s - <s>)^2 (r^2 - <r^2>)^2> )    (the single bracket printed in the paper,
                 with the same lag pairing as the numerator).
    Z(tau) = sum_{i=1}^{tau} (rho_tilde(i) - rho_tilde(-i)).
    """
    if normalization not in ("product", "single"):
        raise ValueError("normalization must be 'product' or 'single'")
    r2 = np.asarray(r, float) ** 2
    s = np.asarray(rv_annualized, float)
    if r2.shape != s.shape:
        raise ValueError("r and rv_annualized must be aligned day by day")
    sc = s - s.mean()
    r2c = r2 - r2.mean()
    lags = np.arange(1, max_lag + 1)

    def rho(x_s: np.ndarray, x_r2c: np.ndarray, x_r2: np.ndarray) -> float:
        num = np.mean(x_s * x_r2)
        if normalization == "product":
            den = np.sqrt(np.mean(sc**2) * np.mean(r2c**2))
        else:
            den = np.sqrt(np.mean(x_s**2 * x_r2c**2))
        return float(num / den)

    n = s.size
    rho_plus = np.array([rho(sc[k:], r2c[: n - k], r2[: n - k]) for k in lags])
    rho_minus = np.array([rho(sc[: n - k], r2c[k:], r2[k:]) for k in lags])
    return ZumbachCurves(lags, rho_plus, rho_minus, np.cumsum(rho_plus - rho_minus))
