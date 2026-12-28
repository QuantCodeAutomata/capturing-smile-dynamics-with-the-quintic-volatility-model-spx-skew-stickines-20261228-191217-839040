"""Joint calibration of the two-factor Quintic OU model to SPX smiles, VIX smiles,
VIX futures and (optionally) the SSR term structure (paper Sections 3.2-3.3, Appendix A).

SPX smiles, ATM implied vols and SSRs come from one Monte Carlo run with common
random numbers (src.spx_mc.quintic_term_structure); VIX futures and calls from the
single-sum quantization cubature (src.quintic.vix_cubature). The forward variance
curve xi_0 is the integrated-variance spline of src.term_structure_calibration,
whose effective vols are updated so that the model matches the market ATM implied
vol of each SPX maturity (the paper calibrates xi_0 together with the parameters,
Section 3.2). The parameters are fitted by scipy.optimize.least_squares with xi_0
held fixed, alternating with the xi_0 update.
"""

from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares  # scipy.optimize.least_squares (trust-region reflective)

from src.black import implied_vol
from src.quintic import ForwardVariance, vix_cubature
from src.spx_mc import QuinticParams, quintic_term_structure
from src.term_structure_calibration import forward_variance_curve

N_BASE = 4  # (lam_x, lam_y, theta, rho) precede the free alphas in the parameter vector
XI0_EFF_BOUNDS = (0.03, 0.5)  # bounds of the effective vols sqrt(int_0^T xi_0 / T) defining xi_0; not specified in the paper
SIGMA0_BOUNDS = (0.02, 0.3)  # bounds of the spot vol sigma_0 = sqrt(xi_0(0)) calibrated with xi_0; not specified in the paper


def params_from_vector(x: np.ndarray, free_alpha: tuple[int, ...],
                       alpha_fixed: tuple[float, ...]) -> QuinticParams:
    """QuinticParams from x = (lam_x, lam_y, theta, rho, alpha_i for i in free_alpha);
    the other alphas keep their value in `alpha_fixed` (alpha_5 = 1, Remark 2.1)."""
    alpha = np.array(alpha_fixed, float)
    alpha[list(free_alpha)] = x[N_BASE:]
    return QuinticParams(float(x[0]), float(x[1]), float(x[2]), float(x[3]), tuple(alpha))


def vector_from_params(params: QuinticParams, free_alpha: tuple[int, ...]) -> np.ndarray:
    """Inverse of `params_from_vector`."""
    alpha = np.asarray(params.alpha, float)
    return np.concatenate([[params.lam_x, params.lam_y, params.theta, params.rho], alpha[list(free_alpha)]])


def model_vix_smiles(params: QuinticParams, xi0: ForwardVariance, vix_T: list[float],
                     vix_strikes: list[np.ndarray], points: np.ndarray, weights: np.ndarray,
                     delta: float) -> tuple[np.ndarray, list[np.ndarray]]:
    """Model VIX futures (VIX points) and Black-76 implied vols at the given strikes."""
    futs, ivs = [], []
    for T, K in zip(vix_T, vix_strikes):
        fut, calls = vix_cubature(T, np.asarray(K, float), points, weights, xi0,
                                  params.lam_x, params.lam_y, params.theta,
                                  np.asarray(params.alpha, float), delta)
        futs.append(fut)
        ivs.append(implied_vol(calls, fut, np.asarray(K, float), T))
    return np.array(futs), ivs


def evaluate_model(params: QuinticParams, xi0: ForwardVariance, market: dict, n_paths: int,
                   steps_per_year: int, min_steps: int, seed: int, eps: float, h: float,
                   ssr_T: tuple[float, ...] = ()) -> dict:
    """Model quantities on the market grid.

    `market` keys: spx_T (list), spx_k (list of arrays of log-moneyness), and optionally
    vix_T, vix_K (list of strike arrays), quant_points, quant_weights, delta.
    Returns dict with spx_iv (list of arrays), spx_atm (array), ssr (array on ssr_T or
    empty), skew (array on spx_T), and vix_fut / vix_iv when VIX inputs are present.
    """
    spx_T = [float(t) for t in market["spx_T"]]
    union = sorted(set(np.round(spx_T + [float(t) for t in ssr_T], 10)))
    pos = {t: i for i, t in enumerate(union)}
    smile_k = [np.array([])] * len(union)
    for t, k in zip(spx_T, market["spx_k"]):
        smile_k[pos[round(t, 10)]] = np.asarray(k, float)
    out = quintic_term_structure(np.array(union), params, xi0, n_paths, steps_per_year, min_steps,
                                 seed, eps, h, with_ssr=len(ssr_T) > 0, smile_k=smile_k)
    spx_idx = [pos[round(t, 10)] for t in spx_T]
    res = {"spx_iv": [out["smile_iv"][i] for i in spx_idx],
           "spx_atm": out["atm_iv"][spx_idx], "skew": out["skew"][spx_idx],
           "ssr": out["ssr"][[pos[round(float(t), 10)] for t in ssr_T]] if ssr_T else np.array([])}
    if market.get("vix_T"):
        res["vix_fut"], res["vix_iv"] = model_vix_smiles(
            params, xi0, market["vix_T"], market["vix_K"], market["quant_points"],
            market["quant_weights"], market["delta"])
    return res


def joint_residuals(model: dict, market: dict, w_fut: float, ssr_band: tuple[float, float] | None,
                    ssr_target: np.ndarray | None, w_ssr: float) -> np.ndarray:
    """Residual vector of the joint loss.

    SPX and VIX smiles: relative implied-vol errors (model - market) / market, each
    maturity weighted by 1/sqrt(number of quotes) so that maturities count equally;
    VIX futures: w_fut * relative error; SSR: w_ssr * distance to the band [lo, hi]
    (Section 3.3) or w_ssr * (R - target). NaN model values cost 1.
    """
    parts = []
    for iv_m, iv_k in zip(model["spx_iv"], market["spx_iv"]):
        parts.append((iv_m - iv_k) / iv_k / np.sqrt(len(iv_k)))
    if "vix_iv" in model:
        for iv_m, iv_k in zip(model["vix_iv"], market["vix_iv"]):
            parts.append((iv_m - iv_k) / iv_k / np.sqrt(len(iv_k)))
        fut_k = np.asarray(market["vix_fut"], float)
        parts.append(w_fut * (model["vix_fut"] - fut_k) / fut_k)
    if ssr_band is not None:
        r = model["ssr"]
        parts.append(w_ssr * (np.maximum(ssr_band[0] - r, 0) + np.maximum(r - ssr_band[1], 0)))
    if ssr_target is not None:
        parts.append(w_ssr * (model["ssr"] - np.asarray(ssr_target, float)))
    return np.nan_to_num(np.concatenate(parts), nan=1.0, posinf=1.0, neginf=1.0)


def fit_forward_variance(params: QuinticParams, market: dict, eff_iv: np.ndarray, n_iter: int,
                         n_paths: int, steps_per_year: int, min_steps: int, seed: int,
                         eps: float, h: float) -> np.ndarray:
    """Fixed-point update eff_i <- eff_i * market ATM IV_i / model ATM IV_i of the
    effective vols defining xi_0 (see `forward_variance_curve`)."""
    T = np.asarray(market["spx_T"], float)
    atm_k = np.asarray(market["spx_atm"], float)
    eff = np.array(eff_iv, float)
    for _ in range(n_iter):
        xi0 = forward_variance_curve(T, eff, market["atm_iv_0"])
        out = evaluate_model(params, xi0, {"spx_T": market["spx_T"], "spx_k": [np.array([])] * len(T)},
                             n_paths, steps_per_year, min_steps, seed, eps, h)
        ratio = atm_k / out["spx_atm"]
        if not np.all(np.isfinite(ratio)):
            break
        eff = eff * np.clip(ratio, 0.5, 2.0)
    return eff


def calibrate_joint(x0: np.ndarray, bounds: tuple[np.ndarray, np.ndarray], free_alpha: tuple[int, ...],
                    alpha_fixed: tuple[float, ...], market: dict, n_paths: int, steps_per_year: int,
                    min_steps: int, seed: int, eps: float, h: float, n_outer: int, n_level_iter: int,
                    max_nfev: int, w_fut: float = 1.0, ssr_T: tuple[float, ...] = (),
                    ssr_band: tuple[float, float] | None = None, ssr_target: np.ndarray | None = None,
                    w_ssr: float = 1.0, eff0: np.ndarray | None = None, log=print) -> dict:
    """Least-squares fit of the parameters jointly with the xi_0 effective vols (initialized by the ATM level fixed point).

    `eff0` initializes the effective vols of xi_0 (default: ATM-level fixed point).
    Returns dict with params (QuinticParams), x, eff_iv (xi_0 effective vols), sigma_0 (sqrt(xi_0(0))), xi0,
    cost (sum of squared residuals at the optimum), nfev (total), history (cost per outer step).
    """
    T = np.asarray(market["spx_T"], float)
    n_x = len(x0)
    x = np.array(x0, float)
    # xi_0 is calibrated jointly with the parameters (Section 3.2: "seven model parameters plus
    # the forward variance curve"). Without `eff0` it starts from the ATM-level fixed point.
    if eff0 is None:
        eff = fit_forward_variance(params_from_vector(x, free_alpha, alpha_fixed), market,
                                   np.array(market["spx_atm"], float), n_level_iter, n_paths,
                                   steps_per_year, min_steps, seed, eps, h)
    else:
        eff = np.array(eff0, float)
    # The last coordinate is sigma_0 = sqrt(xi_0(0)): the short end of xi_0 lies before the first
    # SPX maturity, so it is calibrated with the rest of the curve rather than set from market quotes.
    lo = np.concatenate([bounds[0], np.full(len(T), XI0_EFF_BOUNDS[0]), [SIGMA0_BOUNDS[0]]])
    hi = np.concatenate([bounds[1], np.full(len(T), XI0_EFF_BOUNDS[1]), [SIGMA0_BOUNDS[1]]])
    z = np.clip(np.concatenate([x, eff, [market["atm_iv_0"]]]), lo + 1e-6, hi - 1e-6)
    n_xi = n_x + len(T)
    history, nfev = [], 0
    size = {}

    def fun(zz: np.ndarray) -> np.ndarray:
        p = params_from_vector(zz[:n_x], free_alpha, alpha_fixed)
        try:
            xi0_z = forward_variance_curve(T, zz[n_x:n_xi], zz[n_xi])
            m = evaluate_model(p, xi0_z, market, n_paths, steps_per_year, min_steps, seed, eps, h, ssr_T)
        except (ValueError, np.linalg.LinAlgError, FloatingPointError):
            return np.full(size["n"], 1.0)  # infeasible parameters (e.g. non-PD covariance)
        r = joint_residuals(m, market, w_fut, ssr_band, ssr_target, w_ssr)
        size["n"] = r.size
        return r

    for outer in range(n_outer):
        sol = least_squares(fun, z, bounds=(lo, hi), x_scale="jac", diff_step=1e-3, max_nfev=max_nfev)
        z, nfev = sol.x, nfev + int(sol.nfev)
        history.append(float(2 * sol.cost))
        log(f"outer {outer}: cost {2 * sol.cost:.5f} nfev {sol.nfev} x {np.round(z[:n_x], 4).tolist()} "
            f"xi0 eff vols {np.round(z[n_x:n_xi], 4).tolist()} sigma_0 {z[n_xi]:.4f}")
    x, eff, sigma_0 = z[:n_x], z[n_x:n_xi], float(z[n_xi])
    params = params_from_vector(x, free_alpha, alpha_fixed)
    xi0 = forward_variance_curve(T, eff, sigma_0)
    return {"params": params, "x": x, "eff_iv": eff, "sigma_0": sigma_0, "xi0": xi0, "cost": history[-1],
            "nfev": nfev, "history": history}
