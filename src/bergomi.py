"""Two-factor Bergomi model, the benchmark of paper Section 3.1 (Figures 2-3).

Forward variances xi_t(u) = xi_0(u) exp(omega x_t^u - omega^2/2 Var(x_t^u)) with
x_t^u = alpha_th [(1-th) e^{-k1(u-t)} X1_t + th e^{-k2(u-t)} X2_t],
dX_i = -k_i X_i dt + dW_i, d<W1, W2> = rho12 dt, X_i(0) = 0, and
alpha_th = 1 / sqrt((1-th)^2 + th^2 + 2 rho12 th (1-th)) (Bergomi, 2005).
The spot variance is sigma_t^2 = xi_t(t) and dS_t / S_t = sigma_t dB_t with
d<B, W_i> = rho_si dt. Custom implementation: no library implements the model.

SPX prices reuse the Romano-Touzi conditioning on (W1, W2) of `src.spx_mc`, and the
SSR uses the same bump as Eq. (2.12): the factor bump along the spot direction is
d X_i = rho_si d log S / sigma_0, i.e. X_i(0) = eps rho_si / sigma_0.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

from src.quintic import ForwardVariance
from src.spx_mc import atm_from_simulations, time_grid


class BergomiParams(NamedTuple):
    """Two-factor Bergomi parameters."""

    omega: float
    theta: float
    k1: float
    k2: float
    rho12: float
    rho_s1: float
    rho_s2: float


def spot_loadings(params: BergomiParams) -> tuple[float, float, float]:
    """Decomposition B = a1 W1 + a2 W2perp + c Wperp with W2 = rho12 W1 + sqrt(1-rho12^2) W2perp.

    Returns (a1, a2, rho_eff) where rho_eff^2 = a1^2 + a2^2 is the share of the spot
    variance spanned by (W1, W2). Raises if the correlation matrix is not valid.
    """
    a1 = params.rho_s1
    a2 = (params.rho_s2 - params.rho_s1 * params.rho12) / np.sqrt(1 - params.rho12**2)
    rho_eff2 = a1**2 + a2**2
    if not abs(params.rho12) < 1 or rho_eff2 >= 1:
        raise ValueError("invalid Bergomi correlation structure")
    return a1, a2, -np.sqrt(rho_eff2)


def _step_cholesky(dt: float, k1: float, k2: float, rho12: float) -> np.ndarray:
    """Cholesky factor of Cov(dW1, e1, dW2, e2) over a step, e_i = int e^{-k_i(dt-s)} dW_i."""
    def ex(a: float) -> float:
        return (1 - np.exp(-a * dt)) / a if a > 0 else dt
    ks = (0.0, k1, 0.0, k2)
    brown = (0, 0, 1, 1)
    cov = np.empty((4, 4))
    for i in range(4):
        for j in range(4):
            corr = 1.0 if brown[i] == brown[j] else rho12
            cov[i, j] = corr * ex(ks[i] + ks[j])
    return np.linalg.cholesky(cov + 1e-15 * np.eye(4))


def factor_variance(t: np.ndarray, params: BergomiParams) -> np.ndarray:
    """Var(x_t^t) of the spot-variance driver."""
    om, th, k1, k2, r12 = params[:5]
    a2 = 1.0 / ((1 - th) ** 2 + th**2 + 2 * r12 * th * (1 - th))
    def v(a: float) -> np.ndarray:
        return (1 - np.exp(-a * t)) / a
    return a2 * ((1 - th) ** 2 * v(2 * k1) + th**2 * v(2 * k2) + 2 * th * (1 - th) * r12 * v(k1 + k2))


def simulate_checkpoints_bergomi(maturities: np.ndarray, params: BergomiParams, xi0: ForwardVariance,
                                 n_paths: int, steps_per_year: int, min_steps: int, seed: int,
                                 x1_0: float = 0.0, x2_0: float = 0.0) -> list[tuple[np.ndarray, np.ndarray]]:
    """(S1_T, V_T) at every maturity, S1 = exp(int sigma (a1 dW1 + a2 dW2perp) - rho_eff^2/2 int sigma^2),
    V = int sigma^2 dt; exact OU transitions, Euler step for log S, antithetic normals."""
    if n_paths % 2:
        raise ValueError("n_paths must be even (antithetic pairs)")
    om, th, k1, k2, r12 = params[:5]
    a1, a2, rho_eff = spot_loadings(params)
    alpha_th = 1.0 / np.sqrt((1 - th) ** 2 + th**2 + 2 * r12 * th * (1 - th))
    grid, idx = time_grid(maturities, steps_per_year, min_steps)
    dts = np.diff(grid)
    # deterministic part of log sigma_t: 0.5 log xi0(t) - omega^2/4 Var(x_t) (X_i(0) = 0 convention);
    # a bumped start x_i(0) shifts the factor mean, kept as a state shift like the Quintic bump.
    log_sig_det = 0.5 * np.log(xi0(grid[:-1])) - 0.25 * om**2 * factor_variance(grid[:-1], params)
    rng = np.random.default_rng(seed)
    half = n_paths // 2
    x1 = np.full(n_paths, x1_0, float)
    x2 = np.full(n_paths, x2_0, float)
    log_s1 = np.zeros(n_paths)
    int_var = np.zeros(n_paths)
    out, chol, last_dt, targets = [], None, None, set(idx.tolist())
    w2perp_scale = np.sqrt(1 - r12**2)
    for i, dt in enumerate(dts):
        if last_dt is None or abs(dt - last_dt) > 1e-14:
            chol, last_dt = _step_cholesky(dt, k1, k2, r12), dt
        g = rng.standard_normal((4, half))
        g = np.concatenate([g, -g], axis=1)
        dw1, e1, dw2, e2 = chol @ g
        sigma = np.exp(log_sig_det[i] + 0.5 * om * alpha_th * ((1 - th) * x1 + th * x2))
        var_dt = sigma * sigma * dt
        dw2perp = (dw2 - r12 * dw1) / w2perp_scale
        log_s1 += sigma * (a1 * dw1 + a2 * dw2perp) - 0.5 * rho_eff**2 * var_dt
        int_var += var_dt
        x1 = np.exp(-k1 * dt) * x1 + e1
        x2 = np.exp(-k2 * dt) * x2 + e2
        if i + 1 in targets:
            out.append((np.exp(log_s1), int_var.copy()))
    return out


def bergomi_term_structure(maturities: np.ndarray, params: BergomiParams, xi0: ForwardVariance,
                           n_paths: int, steps_per_year: int, min_steps: int, seed: int,
                           eps: float = 1e-4, h: float = 1e-4, with_ssr: bool = True) -> dict:
    """ATM IV, ATM skew and SSR of the two-factor Bergomi model (same estimator as the Quintic)."""
    _, _, rho_eff = spot_loadings(params)
    base = simulate_checkpoints_bergomi(maturities, params, xi0, n_paths, steps_per_year, min_steps, seed)
    bumped = None
    if with_ssr:
        sigma_0 = float(np.sqrt(xi0(np.array([0.0]))[0]))
        b1, b2 = eps * params.rho_s1 / sigma_0, eps * params.rho_s2 / sigma_0
        bumped = simulate_checkpoints_bergomi(maturities, params, xi0, n_paths, steps_per_year,
                                              min_steps, seed, b1, b2)
    return atm_from_simulations(maturities, base, bumped, rho_eff, eps, h)
