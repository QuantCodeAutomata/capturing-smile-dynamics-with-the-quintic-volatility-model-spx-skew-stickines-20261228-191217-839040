"""Empirical skew-stickiness ratio (SSR) of SPX options (paper Section 3.2, Figure 5).

Pipeline (Bergomi 2015; Bourgey, Delemotte and De Marco 2024):
  1. per day and listed expiry: put-call-parity forward F and discount factor D,
     ATM implied volatility and ATM skew slope dIV/dk at k = log(K/F) = 0;
  2. a same-day term-structure screen of the ATM IVs, constant-maturity ATM IV
     and skew by interpolation in total variance, and daily ATM IV changes from
     the expiries listed on both days;
  3. rolling regression beta_t = Cov(d sigma, d log S) / Var(d log S) and
     SSR R_t = beta_t / (dIV/dk)_t, positive when both are negative;
  4. a rolling n-standard-deviation outlier filter on the SSR series.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.black import implied_vol


def parity_forward(strikes: np.ndarray, calls: np.ndarray, puts: np.ndarray,
                   d_bounds: tuple[float, float] = (0.85, 1.02),
                   n_near: int = 8) -> tuple[float, float]:
    """Forward F and discount factor D of one expiry on one day from put-call parity.

    C(K) - P(K) = D (F - K): an OLS regression of C - P on K over the ``n_near``
    strikes with the smallest |C - P| (closest to the money) gives slope -D and
    intercept D F. If fewer than 3 pairs are available or D falls outside
    ``d_bounds`` (stale last-trade prices), D = 1 and F = median(K + C - P) over
    the same strikes (not specified in the paper). Returns (nan, nan) without pairs.
    """
    strikes, calls, puts = (np.asarray(a, dtype=float) for a in (strikes, calls, puts))
    ok = np.isfinite(strikes) & np.isfinite(calls) & np.isfinite(puts)
    strikes, diff = strikes[ok], (calls - puts)[ok]
    if strikes.size == 0:
        return np.nan, np.nan
    near = np.argsort(np.abs(diff))[:n_near]
    k, y = strikes[near], diff[near]
    if k.size >= 3 and np.ptp(k) > 0:
        slope, intercept = np.polyfit(k, y, 1)
        d = -slope
        if d_bounds[0] <= d <= d_bounds[1]:
            return float(intercept / d), float(d)
    return float(np.median(k + y)), 1.0


def smile_fit(log_moneyness: np.ndarray, vols: np.ndarray, half_width: float,
              min_points: int = 5, min_side: int = 2) -> tuple[float, float]:
    """ATM implied vol and ATM skew slope dIV/dk at k = 0 from a local quadratic fit.

    IV(k) = a + b k + c k^2 is fitted by least squares on |k| <= ``half_width``,
    with at least ``min_points`` points and ``min_side`` points on each side of
    k = 0 (fit form and band not specified in the paper). Returns (a, b), or
    (nan, nan) when the data are insufficient.
    """
    k, v = np.asarray(log_moneyness, float), np.asarray(vols, float)
    ok = np.isfinite(k) & np.isfinite(v) & (np.abs(k) <= half_width)
    k, v = k[ok], v[ok]
    if k.size < min_points or (k < 0).sum() < min_side or (k > 0).sum() < min_side:
        return np.nan, np.nan
    c, b, a = np.polyfit(k, v, 2)
    return float(a), float(b)


def fit_half_width(maturity: float, base: float = 0.04, scale: float = 0.15) -> float:
    """Log-moneyness half-width of the local smile fit: max(base, scale sqrt(T))
    (not specified in the paper)."""
    return max(base, scale * np.sqrt(maturity))


def expiry_day_smile(strikes: np.ndarray, calls: np.ndarray, puts: np.ndarray,
                     maturity: float, rate_bounds: tuple[float, float] = (-0.01, 0.06)
                     ) -> dict[str, float]:
    """Forward, discount factor, ATM IV and ATM skew slope of one expiry on one day.

    ``calls``/``puts`` are close prices aligned with ``strikes`` (NaN where the
    contract has no bar). Out-of-the-money options (puts for K < F, calls for
    K >= F) are inverted with Black-76 on the parity forward after dividing the
    prices by D. The parity discount factor must lie in
    [exp(-r_max T), exp(-r_min T)] for ``rate_bounds`` = (r_min, r_max) (not
    specified in the paper). Returns keys forward, discount, atm_iv, skew_slope,
    n_points.
    """
    strikes, calls, puts = (np.asarray(a, dtype=float) for a in (strikes, calls, puts))
    d_bounds = (np.exp(-rate_bounds[1] * maturity), np.exp(-rate_bounds[0] * maturity))
    fwd, disc = parity_forward(strikes, calls, puts, d_bounds)
    out = {"forward": fwd, "discount": disc, "atm_iv": np.nan,
           "skew_slope": np.nan, "n_points": 0}
    if not np.isfinite(fwd) or maturity <= 0:
        return out
    h = fit_half_width(maturity)
    k = np.log(strikes / fwd)
    band = np.abs(k) <= h
    use_put = band & (strikes < fwd) & np.isfinite(puts)
    use_call = band & (strikes >= fwd) & np.isfinite(calls)
    vols = np.full(strikes.shape, np.nan)
    if use_put.any():
        vols[use_put] = implied_vol(puts[use_put] / disc, fwd, strikes[use_put], maturity, "p")
    if use_call.any():
        vols[use_call] = implied_vol(calls[use_call] / disc, fwd, strikes[use_call], maturity, "c")
    atm, slope = smile_fit(k, vols, h)
    out.update(atm_iv=atm, skew_slope=slope, n_points=int(np.isfinite(vols).sum()))
    return out


def constant_maturity(maturities: np.ndarray, atm_iv: np.ndarray, skew_slope: np.ndarray,
                      tenor: float) -> tuple[float, float]:
    """ATM IV and skew slope at constant maturity ``tenor`` from listed expiries.

    ATM total variance w = sigma^2 T and its log-moneyness slope
    dw/dk = 2 sigma T dIV/dk are interpolated linearly in T between the two
    expiries bracketing ``tenor``; sigma = sqrt(w/tenor) and
    dIV/dk = (dw/dk) / (2 sigma tenor). Without an expiry on one side, the IV and
    skew of the nearest expiry are used (flat extrapolation; not specified in
    the paper). Returns (nan, nan) when no expiry has valid data.
    """
    t, v, s = (np.asarray(a, dtype=float) for a in (maturities, atm_iv, skew_slope))
    ok = np.isfinite(t) & np.isfinite(v) & np.isfinite(s) & (t > 0) & (v > 0)
    t, v, s = t[ok], v[ok], s[ok]
    if t.size == 0:
        return np.nan, np.nan
    order = np.argsort(t)
    t, v, s = t[order], v[order], s[order]
    below, above = np.nonzero(t <= tenor)[0], np.nonzero(t >= tenor)[0]
    if below.size == 0 or above.size == 0:
        i = int(np.argmin(np.abs(t - tenor)))
        return float(v[i]), float(s[i])
    i, j = below[-1], above[0]
    if i == j:
        return float(v[i]), float(s[i])
    lam = (tenor - t[i]) / (t[j] - t[i])
    w = (1 - lam) * v[i] ** 2 * t[i] + lam * v[j] ** 2 * t[j]
    dw = (1 - lam) * 2 * v[i] * t[i] * s[i] + lam * 2 * v[j] * t[j] * s[j]
    sigma = np.sqrt(w / tenor)
    return float(sigma), float(dw / (2 * sigma * tenor))


def term_structure_screen(maturities: np.ndarray, atm_iv: np.ndarray, abs_tol: float,
                          rel_tol: float) -> np.ndarray:
    """Keep-mask of expiries whose ATM IV is consistent with the same day's term structure.

    Each expiry's ATM IV is compared with the linear interpolation in maturity
    of the other expiries' ATM IVs (flat beyond the ends); it is rejected when
    the deviation exceeds max(abs_tol, rel_tol * reference). The worst offender
    is removed first and the check is repeated on the remaining expiries, so a
    bad print does not contaminate its neighbours' references. This removes
    stale or erroneous close prints of single contracts (not specified in the
    paper). At least two expiries are always kept.
    """
    t, v = np.asarray(maturities, dtype=float), np.asarray(atm_iv, dtype=float)
    keep = np.ones(t.size, dtype=bool)
    while keep.sum() >= 3:
        idx = np.nonzero(keep)[0]
        idx = idx[np.argsort(t[idx])]
        excess = np.empty(idx.size)
        for pos, i in enumerate(idx):
            others = np.delete(idx, pos)
            ref = np.interp(t[i], t[others], v[others])
            excess[pos] = abs(v[i] - ref) - max(abs_tol, rel_tol * ref)
        worst = int(np.argmax(excess))
        if excess[worst] <= 0:
            break
        keep[idx[worst]] = False
    return keep


def constant_maturity_changes(smiles: pd.DataFrame, tenor: float,
                              calendar: pd.DatetimeIndex) -> pd.Series:
    """Daily change of the constant-maturity ATM IV from expiries listed on both days.

    ``smiles`` has columns date, expiry, maturity, atm_iv, skew_slope. For two
    consecutive days of ``calendar``, the constant-maturity IV at ``tenor`` is
    computed on each day from the expiries with valid data on both days, so
    that an expiry entering or leaving the set does not create a spurious jump.
    Not specified in the paper. Returns a Series on ``calendar`` (NaN on the
    first day and when a day has no data).
    """
    by_day = {d: g for d, g in smiles.groupby("date")}
    out = pd.Series(np.nan, index=calendar)
    for prev, cur in zip(calendar[:-1], calendar[1:]):
        if prev not in by_day or cur not in by_day:
            continue
        a, b = by_day[prev], by_day[cur]
        common = np.intersect1d(a["expiry"].to_numpy(), b["expiry"].to_numpy())
        if common.size == 0:
            continue
        a, b = a[a["expiry"].isin(common)], b[b["expiry"].isin(common)]
        iv_a = constant_maturity(a["maturity"].to_numpy(), a["atm_iv"].to_numpy(),
                                 a["skew_slope"].to_numpy(), tenor)[0]
        iv_b = constant_maturity(b["maturity"].to_numpy(), b["atm_iv"].to_numpy(),
                                 b["skew_slope"].to_numpy(), tenor)[0]
        out[cur] = iv_b - iv_a
    return out


def rolling_beta(d_iv: pd.Series, d_logs: pd.Series, window: int,
                 min_obs: int | None = None) -> pd.Series:
    """Trailing regression slope Cov(d_iv, d_logs) / Var(d_logs) over ``window`` rows.

    Only rows where both series are finite enter the window; the value at t uses
    rows t-window+1..t (no look-ahead). ``min_obs`` (default ``window // 2``)
    valid pairs are required.
    """
    x, y = d_logs.astype(float), d_iv.reindex(d_logs.index).astype(float)
    valid = x.notna() & y.notna()
    x0, y0 = x.where(valid, 0.0), y.where(valid, 0.0)
    roll = lambda s: s.rolling(window, min_periods=1).sum()  # noqa: E731
    n = roll(valid.astype(float))
    sx, sy, sxy, sxx = roll(x0), roll(y0), roll(x0 * y0), roll(x0 * x0)
    cov = sxy - sx * sy / n
    var = sxx - sx * sx / n
    beta = cov / var
    return beta.where(n >= (min_obs if min_obs is not None else window // 2))


def rolling_ssr(d_iv: pd.Series, d_logs: pd.Series, skew: pd.Series, window: int,
                min_obs: int | None = None) -> pd.Series:
    """Daily SSR R_t = beta_t / skew_t (Section 3.2).

    ``skew`` is the ATM skew slope dIV/dk (negative for SPX) on day t and beta_t
    the trailing regression slope of daily ATM IV changes on daily log-returns,
    so R_t = beta_t / (dIV/dk)_t = -beta_t / S_t with S = -dIV/dk > 0 is positive.
    """
    beta = rolling_beta(d_iv, d_logs, window, min_obs)
    return beta / skew.reindex(beta.index)


def filter_outliers(series: pd.Series, window: int, n_sd: float,
                    min_obs: int | None = None) -> pd.Series:
    """Drop points outside mean +/- n_sd standard deviations of the previous
    ``window`` values (Section 3.2 2-sigma filter; the statistics exclude the
    point itself and use no future data — not specified in the paper).

    Points with fewer than ``min_obs`` (default ``window // 2``) prior values are
    kept. Returns the filtered series without the dropped points.
    """
    s = series.dropna().astype(float)
    prior = s.shift(1).rolling(window, min_periods=min_obs if min_obs is not None else window // 2)
    mean, sd = prior.mean(), prior.std()
    outside = (s - mean).abs() > n_sd * sd
    return s[~outside.fillna(False)]


def summarize(series: pd.Series, ssr_range: tuple[float, float]) -> dict[str, float]:
    """Mean, median, 10%/90% quantiles, count and share of points in ``ssr_range``."""
    s = series.dropna()
    lo, hi = ssr_range
    return {"n_days": int(s.size), "mean": s.mean(), "median": s.median(),
            "q10": s.quantile(0.1), "q90": s.quantile(0.9),
            "share_in_range": float(((s >= lo) & (s <= hi)).mean()) if s.size else np.nan}
