"""Joint calibration to ATM implied volatility, ATM skew and SSR term structures
(paper Section 3.1, Figures 2-3), shared by the Quintic and Bergomi models.

The forward variance curve is xi_0(t) = d/dt W(t), with W a cubic spline through
integrated-variance nodes (the parameterisation of the authors' code,
two_factor_quintic_ou.py). The nodes are (0, 0), (t_s, sigma_0^2 t_s) with a short
t_s pinning xi_0(0) near the spot variance sigma_0^2, and (T_i, v_i^2 T_i). For each
model parameter vector the effective vols v_i are updated by the fixed point
v_i <- v_i * market ATM IV / model ATM IV, so that the parameter search acts on
skew and SSR while xi_0 matches the ATM level (paper Section 3.1 fits xi_0 to the
SPX ATM term structure).
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.optimize import least_squares  # scipy.optimize.least_squares (trust-region reflective)

from src.quintic import ForwardVariance, spline_forward_variance

TermStructureFn = Callable[[np.ndarray, ForwardVariance], dict]
SHORT_NODE = 1.0 / 52.0  # t_s (years) of the node pinning xi_0(0); not specified in the paper


def forward_variance_curve(maturities: np.ndarray, eff_iv: np.ndarray, atm_iv_0: float) -> ForwardVariance:
    """xi_0 from the integrated-variance spline through (0,0), (t_s/2, sigma_0^2 t_s/2), (t_s, sigma_0^2 t_s),
    (T_i, v_i^2 T_i); the two short nodes hold xi_0 near sigma_0^2 on [0, t_s]."""
    maturities = np.asarray(maturities, float)
    t_nodes = np.concatenate([[0.0, SHORT_NODE / 2, SHORT_NODE], maturities])
    w_nodes = np.concatenate([[0.0, atm_iv_0**2 * SHORT_NODE / 2, atm_iv_0**2 * SHORT_NODE], np.asarray(eff_iv, float) ** 2 * maturities])
    return spline_forward_variance(t_nodes, w_nodes)


def fit_atm_level(model_fn: TermStructureFn, maturities: np.ndarray, market_iv: np.ndarray,
                  atm_iv_0: float, n_iter: int) -> tuple[np.ndarray, dict]:
    """Fixed-point update of the effective vols by market/model ATM IV.

    Returns (effective vols, model output of the last evaluation)."""
    eff = np.array(market_iv, float)
    out = model_fn(maturities, forward_variance_curve(maturities, eff, atm_iv_0))
    for _ in range(n_iter):
        ratio = np.asarray(market_iv) / out["atm_iv"]
        if not np.all(np.isfinite(ratio)):
            break
        eff = eff * np.clip(ratio, 0.5, 2.0)
        out = model_fn(maturities, forward_variance_curve(maturities, eff, atm_iv_0))
    return eff, out


def residuals(out: dict, market_iv: np.ndarray, market_skew: np.ndarray, market_ssr: np.ndarray,
              w_iv: float, w_skew: float, w_ssr: float) -> np.ndarray:
    """Weighted relative errors of ATM IV, ATM skew and SSR; NaN model values cost 1 each."""
    parts = []
    for key, target, w in (("atm_iv", market_iv, w_iv), ("skew", market_skew, w_skew),
                           ("ssr", market_ssr, w_ssr)):
        rel = (np.asarray(out[key]) - np.asarray(target)) / np.abs(np.asarray(target))
        parts.append(w * np.nan_to_num(rel, nan=1.0, posinf=1.0, neginf=1.0))
    return np.concatenate(parts)


def calibrate_term_structure(build_fn: Callable[[np.ndarray], TermStructureFn], x0: np.ndarray,
                             bounds: tuple[np.ndarray, np.ndarray], maturities: np.ndarray,
                             market_iv: np.ndarray, market_iv_0: float, market_skew: np.ndarray,
                             market_ssr: np.ndarray, weights: tuple[float, float, float],
                             n_level_iter: int, max_nfev: int) -> dict:
    """Minimise the sum of squared `residuals` over the model parameters.

    `build_fn(x)` returns the model's term-structure function for parameter vector x.
    Returns dict with keys x (parameters), eff_iv (effective vols of the xi_0 spline), out (model ATM IV, skew,
    SSR at the optimum), cost, nfev.
    """
    cache: dict = {}

    def evaluate(x: np.ndarray) -> tuple[np.ndarray, dict]:
        key = tuple(np.round(x, 12))
        if key not in cache:
            try:
                xi, out = fit_atm_level(build_fn(x), maturities, market_iv, market_iv_0, n_level_iter)
            except (ValueError, np.linalg.LinAlgError):
                xi, out = np.array(market_iv, float), None
            cache[key] = (xi, out)
        return cache[key]

    def fun(x: np.ndarray) -> np.ndarray:
        _, out = evaluate(x)
        if out is None:
            return np.full(3 * len(maturities), 10.0)
        return residuals(out, market_iv, market_skew, market_ssr, *weights)

    sol = least_squares(fun, x0, bounds=bounds, x_scale="jac", diff_step=1e-3, max_nfev=max_nfev)
    xi, out = evaluate(sol.x)
    return {"x": sol.x, "eff_iv": xi, "out": out,
            "cost": float(np.sum(fun(sol.x) ** 2)), "nfev": int(sol.nfev)}
