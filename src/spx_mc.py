"""Monte Carlo pricing of SPX options, ATM skew and model SSR (paper Sections 2.3-2.4).

(X, Y) and the Brownian increment of W are simulated exactly as a joint Gaussian
transition; log S uses an Euler step. SPX prices use the Romano-Touzi
conditioning on W (integrating out W^perp in closed form) and the
time-change control variate of the authors' code (two_factor_quintic_ou.py,
`spx_pricing_mc`), with antithetic normals.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np
from scipy.signal import lfilter  # AR(1) recursion of the exact OU transition

from src.black import bs_call, implied_vol
from src.quintic import ForwardVariance, g0_squared, poly_eval


class QuinticParams(NamedTuple):
    """Parameters of the two-factor Quintic OU model (paper Eq. 2.1)."""

    lam_x: float
    lam_y: float
    theta: float
    rho: float
    alpha: tuple  # (alpha_0, ..., alpha_5)


def step_cholesky(dt: float, lam_x: float, lam_y: float) -> np.ndarray:
    """Cholesky factor of Cov(dW, eps_x, eps_y) over one step of length dt, where
    eps_i = int_0^dt e^{-lam_i (dt-s)} dW_s (exact OU transition with common W)."""
    def ex(a: float) -> float:
        return (1 - np.exp(-a * dt)) / a
    cov = np.array([
        [dt, ex(lam_x), ex(lam_y)],
        [ex(lam_x), ex(2 * lam_x), ex(lam_x + lam_y)],
        [ex(lam_y), ex(lam_x + lam_y), ex(2 * lam_y)],
    ])
    return psd_cholesky(cov)


def psd_cholesky(cov: np.ndarray) -> np.ndarray:
    """Lower Cholesky factor of a positive semi-definite matrix; pivots that round
    to a non-positive value (the factors are driven by one Brownian motion, so the
    step covariance is close to singular when lam*dt is small) are set to zero."""
    n = cov.shape[0]
    L = np.zeros_like(cov, dtype=float)
    for j in range(n):
        d = cov[j, j] - L[j, :j] @ L[j, :j]
        L[j, j] = np.sqrt(d) if d > 1e-14 * cov[j, j] else 0.0
        for i in range(j + 1, n):
            L[i, j] = (cov[i, j] - L[i, :j] @ L[j, :j]) / L[j, j] if L[j, j] > 0 else 0.0
    return L


def n_steps_for(T: float, steps_per_year: int, min_steps: int) -> int:
    """Time steps for maturity T: max(min_steps, int(T * steps_per_year)) as in the authors' code."""
    return max(min_steps, int(T * steps_per_year))


def simulate_terminal(T: float, params: QuinticParams, xi0: ForwardVariance, n_paths: int,
                      n_steps: int, seed: int, x0: float = 0.0,
                      y0: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Simulate to T and return (S1_T, V_T) with S_0 = 1, where
    log S1_T = int rho sigma dW - 0.5 rho^2 int sigma^2 dt and V_T = int_0^T sigma_t^2 dt.

    `n_paths` is the total number of paths (half are antithetic). The same seed
    gives the same Brownian increments, so bumped runs use common random numbers.
    """
    if n_paths % 2:
        raise ValueError("n_paths must be even (antithetic pairs)")
    lam_x, lam_y, theta, rho, alpha = params
    alpha = np.asarray(alpha, float)
    dt = T / n_steps
    times = np.arange(n_steps) * dt
    g0 = np.sqrt(g0_squared(times, xi0, lam_x, lam_y, theta, alpha))
    chol = step_cholesky(dt, lam_x, lam_y)
    rng = np.random.default_rng(seed)
    half = n_paths // 2
    x = np.full(n_paths, x0, float)
    y = np.full(n_paths, y0, float)
    log_s1 = np.zeros(n_paths)
    int_var = np.zeros(n_paths)
    for i in range(n_steps):
        g = rng.standard_normal((3, half))
        g = np.concatenate([g, -g], axis=1)
        dw, ex, ey = chol @ g
        sigma = g0[i] * poly_eval(alpha, theta * x + (1 - theta) * y)
        var_dt = sigma * sigma * dt
        log_s1 += rho * sigma * dw - 0.5 * rho * rho * var_dt
        int_var += var_dt
        x = np.exp(-lam_x * dt) * x + ex
        y = np.exp(-lam_y * dt) * y + ey
    return np.exp(log_s1), int_var


def romano_touzi_calls(s1: np.ndarray, int_var: np.ndarray, T: float, rho: float,
                       strikes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Call prices (S_0 = 1, zero rates) E[BS(S1_T, sqrt((1-rho^2) V_T / T), K)] with
    the control variate BS(S1_T, sqrt(rho^2 (Q - V_T)/T), K), whose mean is
    BS(1, sqrt(rho^2 Q / T), K) (authors' code, `spx_pricing_mc`).

    Returns (prices, standard deviations of the per-path estimator).
    """
    strikes = np.atleast_1d(np.asarray(strikes, float))
    q = np.max(int_var) + 1e-9
    prices = np.empty(strikes.size)
    stds = np.empty(strikes.size)
    vol_perp = np.sqrt((1 - rho**2) * int_var / T)
    vol_cv = np.sqrt(rho**2 * (q - int_var) / T)
    mean_cv = bs_call(1.0, np.sqrt(rho**2 * q / T), T, strikes)
    for j, k in enumerate(strikes):
        a = bs_call(s1, vol_perp, T, k)
        b = bs_call(s1, vol_cv, T, k)
        var_b = np.var(b)
        c = 0.0 if var_b < 1e-16 else min(np.cov(a, b)[0, 1] / var_b, 2.0)
        est = a - c * (b - mean_cv[j])
        prices[j] = est.mean()
        stds[j] = est.std()
    return prices, stds


def spx_smile(T: float, log_moneyness: np.ndarray, params: QuinticParams, xi0: ForwardVariance,
              n_paths: int, n_steps: int, seed: int, x0: float = 0.0,
              y0: float = 0.0) -> np.ndarray:
    """Model Black-Scholes implied volatilities at log-moneyness k = log(K/S_0) (S_0 = F_0)."""
    s1, v = simulate_terminal(T, params, xi0, n_paths, n_steps, seed, x0, y0)
    strikes = np.exp(np.asarray(log_moneyness, float))
    prices, _ = romano_touzi_calls(s1, v, T, params.rho, strikes)
    return implied_vol(prices, 1.0, strikes, T)


def atm_quantities(T: float, params: QuinticParams, xi0: ForwardVariance, n_paths: int,
                   n_steps: int, seed: int, eps: float = 1e-4, h: float = 1e-4,
                   smile_k: np.ndarray | None = None) -> dict:
    """ATM implied vol, ATM skew and model SSR at t = 0 (paper Eq. 2.12 ff.).

    ATM skew S_{0,T} = d sigma_hat / dk at k = 0 by central difference with step h;
    `skew` is reported as -S_{0,T} (positive for a downward sloping smile).
    SSR R_{0,T} = [sigma_hat^T(0, e rho/sigma_0, e rho/sigma_0) - sigma_hat^T(0,0,0)] / (e S_{0,T}),
    with sigma_0 = sqrt(xi_0(0)), using common random numbers for both runs.
    If `smile_k` is given, the unbumped run also returns implied vols at those log-moneyness.
    """
    k_atm = np.array([-h, 0.0, h])
    k_all = k_atm if smile_k is None else np.concatenate([k_atm, np.asarray(smile_k, float)])
    s1, v = simulate_terminal(T, params, xi0, n_paths, n_steps, seed)
    prices, _ = romano_touzi_calls(s1, v, T, params.rho, np.exp(k_all))
    ivs = implied_vol(prices, 1.0, np.exp(k_all), T)
    slope = (ivs[2] - ivs[0]) / (2 * h)
    sigma_0 = float(np.sqrt(xi0(np.array([0.0]))[0]))
    bump = eps * params.rho / sigma_0
    s1b, vb = simulate_terminal(T, params, xi0, n_paths, n_steps, seed, bump, bump)
    price_b, _ = romano_touzi_calls(s1b, vb, T, params.rho, np.array([1.0]))
    iv_b = implied_vol(price_b, 1.0, 1.0, T)[0]
    out = {"atm_iv": ivs[1], "skew": -slope, "ssr": (iv_b - ivs[1]) / eps / slope}
    if smile_k is not None:
        out["smile_iv"] = ivs[3:]
    return out


def simulate_long_path(n_days: int, steps_per_day: int, days_per_year: int, params: QuinticParams,
                       xi0_level: float, seed: int, chunk_days: int = 250) -> tuple[np.ndarray, np.ndarray]:
    """One long trajectory of the model on an intraday grid (paper Section 4).

    Each day of length 1/days_per_year is split into `steps_per_day` steps.
    sigma_t = g_0(t) p(Z_t) with flat xi_0 = xi0_level; log S uses the Euler
    scheme d log S = -0.5 sigma^2 dt + sigma (rho dW + sqrt(1-rho^2) dW^perp).
    Returns daily log-returns r_t and daily realized variances sum_i r_{t,i}^2
    (not annualized), computed in chunks to bound memory.
    """
    lam_x, lam_y, theta, rho, alpha = params
    alpha = np.asarray(alpha, float)
    dt = 1.0 / (days_per_year * steps_per_day)
    chol = step_cholesky(dt, lam_x, lam_y)
    rng = np.random.default_rng(seed)
    x_last, y_last = 0.0, 0.0
    t_start = 0.0
    rets, rvs = [], []
    for d0 in range(0, n_days, chunk_days):
        nd = min(chunk_days, n_days - d0)
        n = nd * steps_per_day
        g = rng.standard_normal((4, n))
        dw, ex, ey = chol @ g[:3]
        # factor value at the start of each step (left point for Euler)
        ax, ay = np.exp(-lam_x * dt), np.exp(-lam_y * dt)
        x_next, zx = lfilter([1.0], [1.0, -ax], ex, zi=[ax * x_last])
        y_next, zy = lfilter([1.0], [1.0, -ay], ey, zi=[ay * y_last])
        x = np.concatenate([[x_last], x_next[:-1]])
        y = np.concatenate([[y_last], y_next[:-1]])
        times = t_start + np.arange(n) * dt
        g0 = np.sqrt(g0_squared(times, lambda t: np.full(np.shape(t), xi0_level),
                                lam_x, lam_y, theta, alpha))
        sigma = g0 * poly_eval(alpha, theta * x + (1 - theta) * y)
        db = rho * dw + np.sqrt(1 - rho**2) * np.sqrt(dt) * g[3]
        r_intra = -0.5 * sigma**2 * dt + sigma * db
        r_intra = r_intra.reshape(nd, steps_per_day)
        rets.append(r_intra.sum(axis=1))
        rvs.append((r_intra**2).sum(axis=1))
        x_last, y_last = x_next[-1], y_next[-1]
        t_start += n * dt
    return np.concatenate(rets), np.concatenate(rvs)


def time_grid(maturities: np.ndarray, steps_per_year: int, min_steps: int) -> tuple[np.ndarray, np.ndarray]:
    """Time grid hitting every maturity: each segment [T_{i-1}, T_i] is split into
    max(min_steps, ceil((T_i - T_{i-1}) * steps_per_year)) equal steps.

    Returns (grid times including 0, index of each maturity in the grid).
    """
    maturities = np.asarray(maturities, float)
    if np.any(np.diff(maturities) <= 0) or maturities[0] <= 0:
        raise ValueError("maturities must be positive and strictly increasing")
    grid, idx, prev = [0.0], [], 0.0
    for t in maturities:
        n = max(min_steps, int(np.ceil((t - prev) * steps_per_year)))
        grid.extend(prev + (t - prev) * np.arange(1, n + 1) / n)
        idx.append(len(grid) - 1)
        prev = t
    return np.array(grid), np.array(idx)


def simulate_checkpoints(maturities: np.ndarray, params: QuinticParams, xi0: ForwardVariance,
                         n_paths: int, steps_per_year: int, min_steps: int, seed: int,
                         x0: float = 0.0, y0: float = 0.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """One simulation of (S1, V) recorded at every maturity (same scheme as
    `simulate_terminal`): returns [(S1_T, V_T) for T in maturities]."""
    if n_paths % 2:
        raise ValueError("n_paths must be even (antithetic pairs)")
    lam_x, lam_y, theta, rho, alpha = params
    alpha = np.asarray(alpha, float)
    grid, idx = time_grid(maturities, steps_per_year, min_steps)
    dts = np.diff(grid)
    g0 = np.sqrt(g0_squared(grid[:-1], xi0, lam_x, lam_y, theta, alpha))
    rng = np.random.default_rng(seed)
    half = n_paths // 2
    x = np.full(n_paths, x0, float)
    y = np.full(n_paths, y0, float)
    log_s1 = np.zeros(n_paths)
    int_var = np.zeros(n_paths)
    out, chol, last_dt, targets = [], None, None, set(idx.tolist())
    for i, dt in enumerate(dts):
        if last_dt is None or abs(dt - last_dt) > 1e-14:
            chol, last_dt = step_cholesky(dt, lam_x, lam_y), dt
        g = rng.standard_normal((3, half))
        g = np.concatenate([g, -g], axis=1)
        dw, ex, ey = chol @ g
        sigma = g0[i] * poly_eval(alpha, theta * x + (1 - theta) * y)
        var_dt = sigma * sigma * dt
        log_s1 += rho * sigma * dw - 0.5 * rho * rho * var_dt
        int_var += var_dt
        x = np.exp(-lam_x * dt) * x + ex
        y = np.exp(-lam_y * dt) * y + ey
        if i + 1 in targets:
            out.append((np.exp(log_s1), int_var.copy()))
    return out


def atm_from_simulations(maturities: np.ndarray, base: list, bumped: list, rho_eff: float,
                         eps: float, h: float, smile_k: list | None = None) -> dict:
    """ATM implied vol, ATM skew (reported as -dsigma/dk, central difference with
    step h) and SSR R_{0,T} = [sigma_hat_bumped - sigma_hat] / (eps * dsigma/dk) (paper Eq. 2.12)
    from unbumped and bumped simulations with common random numbers.

    `smile_k[i]`, if given, is an array of log-moneyness at which the unbumped run
    also returns implied vols (key `smile_iv`, a list of arrays).
    """
    res = {"atm_iv": [], "skew": [], "ssr": [], "smile_iv": []}
    k_atm = np.array([-h, 0.0, h])
    for i, T in enumerate(np.asarray(maturities, float)):
        k_all = k_atm if smile_k is None else np.concatenate([k_atm, np.asarray(smile_k[i], float)])
        s1, v = base[i]
        prices, _ = romano_touzi_calls(s1, v, T, rho_eff, np.exp(k_all))
        ivs = implied_vol(prices, 1.0, np.exp(k_all), T)
        slope = (ivs[2] - ivs[0]) / (2 * h)
        res["atm_iv"].append(ivs[1])
        res["skew"].append(-slope)
        res["smile_iv"].append(ivs[3:])
        if bumped is not None:
            s1b, vb = bumped[i]
            pb, _ = romano_touzi_calls(s1b, vb, T, rho_eff, np.array([1.0]))
            res["ssr"].append((implied_vol(pb, 1.0, 1.0, T)[0] - ivs[1]) / eps / slope)
    out = {k: np.array(v) for k, v in res.items() if k != "smile_iv" and v}
    if smile_k is not None:
        out["smile_iv"] = res["smile_iv"]
    return out


def quintic_term_structure(maturities: np.ndarray, params: QuinticParams, xi0: ForwardVariance,
                           n_paths: int, steps_per_year: int, min_steps: int, seed: int,
                           eps: float = 1e-4, h: float = 1e-4, with_ssr: bool = True,
                           smile_k: list | None = None) -> dict:
    """ATM IV, ATM skew and SSR of the Quintic model at all maturities from one
    unbumped and one bumped simulation. The bump of (X_0, Y_0) is eps*rho/sigma_0
    with sigma_0 = sqrt(xi_0(0)) (paper Eq. 2.12)."""
    base = simulate_checkpoints(maturities, params, xi0, n_paths, steps_per_year, min_steps, seed)
    bumped = None
    if with_ssr:
        bump = eps * params.rho / float(np.sqrt(xi0(np.array([0.0]))[0]))
        bumped = simulate_checkpoints(maturities, params, xi0, n_paths, steps_per_year, min_steps,
                                      seed, bump, bump)
    return atm_from_simulations(maturities, base, bumped, params.rho, eps, h, smile_k)
