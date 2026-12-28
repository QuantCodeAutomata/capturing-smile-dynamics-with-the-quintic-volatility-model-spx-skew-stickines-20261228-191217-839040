"""Two-factor Quintic Ornstein-Uhlenbeck volatility model (paper Section 2).

dS_t = S_t sigma_t (rho dW_t + sqrt(1-rho^2) dW_t^perp),
sigma_t = g_0(t) p(Z_t),  p(z) = sum_k alpha_k z^k,  Z_t = theta X_t + (1-theta) Y_t,
X_t = int_0^t e^{-lambda_x (t-s)} dW_s,  Y_t = int_0^t e^{-lambda_y (t-s)} dW_s,
g_0(t)^2 = xi_0(t) / E[p(Z_t)^2]   (paper Eq. 2.3-2.5).

Custom implementation (paper Section 2): no library implements this model.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.interpolate import splev, splrep
from scipy.special import comb

ForwardVariance = Callable[[np.ndarray], np.ndarray]


# ---------------------------------------------------------------------------
# Forward variance curves xi_0(t)
# ---------------------------------------------------------------------------
def flat_forward_variance(level: float) -> ForwardVariance:
    """xi_0(t) = level for all t >= 0."""
    if level <= 0:
        raise ValueError("forward variance level must be positive")
    return lambda t: np.full(np.shape(t), float(level))


def spline_forward_variance(t_nodes: np.ndarray, int_var_nodes: np.ndarray) -> ForwardVariance:
    """xi_0(t) = |d/dt W(t)| with W a cubic spline through the integrated variance
    nodes int_0^T xi_0(t) dt (the parameterisation of the authors' code,
    two_factor_quintic_ou.py, `splrep(T_nodes, int_var_nodes, k=3)`)."""
    t_nodes = np.asarray(t_nodes, float)
    int_var_nodes = np.asarray(int_var_nodes, float)
    if t_nodes.shape != int_var_nodes.shape or t_nodes.size < 4:
        raise ValueError("need at least 4 matching (t, integrated variance) nodes")
    tck = splrep(t_nodes, int_var_nodes, k=3)
    return lambda t: np.abs(splev(np.asarray(t, float), tck, der=1))


# ---------------------------------------------------------------------------
# Gaussian moments of the factors
# ---------------------------------------------------------------------------
def ou_covariance(t: np.ndarray | float, lam_x: float, lam_y: float) -> tuple:
    """Entries of Cov(X_t, Y_t): Sigma_ij = (1 - e^{-(l_i + l_j) t}) / (l_i + l_j)."""
    t = np.asarray(t, float)
    vxx = (1 - np.exp(-2 * lam_x * t)) / (2 * lam_x)
    vyy = (1 - np.exp(-2 * lam_y * t)) / (2 * lam_y)
    vxy = (1 - np.exp(-(lam_x + lam_y) * t)) / (lam_x + lam_y)
    return vxx, vyy, vxy


def var_z(t: np.ndarray | float, lam_x: float, lam_y: float, theta: float) -> np.ndarray:
    """sigma_Z^2(t) = Var(theta X_t + (1-theta) Y_t)."""
    vxx, vyy, vxy = ou_covariance(t, lam_x, lam_y)
    return theta**2 * vxx + (1 - theta) ** 2 * vyy + 2 * theta * (1 - theta) * vxy


def double_factorial(n: int) -> int:
    """n!! with the convention (-1)!! = 0!! = 1."""
    out = 1
    while n > 1:
        out *= n
        n -= 2
    return out


def gaussian_moment(k: int, var: np.ndarray | float) -> np.ndarray:
    """E[G^k] for G ~ N(0, var): 0 for odd k, (k-1)!! var^{k/2} for even k."""
    var = np.asarray(var, float)
    if k % 2:
        return np.zeros_like(var)
    return double_factorial(k - 1) * var ** (k // 2)


def poly_square_coeffs(alpha: np.ndarray) -> np.ndarray:
    """(alpha * alpha)_k = sum_{j=0}^k alpha_j alpha_{k-j}, k = 0..2*deg (Cauchy product)."""
    return np.convolve(alpha, alpha)


def mean_p_squared(t: np.ndarray | float, lam_x: float, lam_y: float, theta: float,
                   alpha: np.ndarray) -> np.ndarray:
    """E[p(Z_t)^2] = sum_k (alpha*alpha)_k E[Z_t^k] (paper Eq. 2.5)."""
    v = var_z(t, lam_x, lam_y, theta)
    c = poly_square_coeffs(np.asarray(alpha, float))
    return sum(c[k] * gaussian_moment(k, v) for k in range(0, len(c), 2))


def g0_squared(t: np.ndarray, xi0: ForwardVariance, lam_x: float, lam_y: float,
               theta: float, alpha: np.ndarray) -> np.ndarray:
    """g_0(t)^2 = xi_0(t) / E[p(Z_t)^2], so that E[sigma_t^2] = xi_0(t)."""
    t = np.asarray(t, float)
    return xi0(t) / mean_p_squared(t, lam_x, lam_y, theta, alpha)


def poly_eval(alpha: np.ndarray, z: np.ndarray) -> np.ndarray:
    """p(z) = sum_k alpha_k z^k by Horner's rule."""
    out = np.zeros_like(z, dtype=float) + alpha[-1]
    for a in alpha[-2::-1]:
        out = out * z + a
    return out


# ---------------------------------------------------------------------------
# VIX (paper Proposition 2.4, Eq. 2.8-2.11)
# ---------------------------------------------------------------------------
def vix_beta(T: float, xi0: ForwardVariance, lam_x: float, lam_y: float, theta: float,
             alpha: np.ndarray, delta: float, n_quad: int = 101) -> np.ndarray:
    """Coefficients beta_{m,l}(T) of VIX_T^2 = (100^2/Delta) sum_{m<=l} beta_{m,l} X^m Y^{l-m}.

    beta_{m,l} = C(l,m) theta^m (1-theta)^{l-m} sum_{k=l}^{2d} (alpha*alpha)_k C(k,l)
                 int_T^{T+Delta} g_0^2(s) E[(G_T^s)^{k-l}] e^{-(m lam_x + (l-m) lam_y)(s-T)} ds,
    with G_T^s ~ N(0, sigma_Z^2(s-T)). The time integral uses Gauss-Legendre
    quadrature (numpy.polynomial.legendre.leggauss).
    """
    alpha = np.asarray(alpha, float)
    c = poly_square_coeffs(alpha)
    deg2 = len(c) - 1
    nodes, wts = np.polynomial.legendre.leggauss(n_quad)
    s = T + 0.5 * (nodes + 1) * delta
    w = 0.5 * delta * wts
    g2 = g0_squared(s, xi0, lam_x, lam_y, theta, alpha)
    v_g = var_z(s - T, lam_x, lam_y, theta)
    mom = np.array([gaussian_moment(j, v_g) for j in range(deg2 + 1)])
    beta = np.zeros((deg2 + 1, deg2 + 1))
    for m in range(deg2 + 1):
        for l in range(m, deg2 + 1):
            decay = np.exp(-(m * lam_x + (l - m) * lam_y) * (s - T))
            total = 0.0
            for k in range(l, deg2 + 1):
                integral = np.sum(w * g2 * mom[k - l] * decay)
                total += c[k] * comb(k, l) * integral
            beta[m, l] = comb(l, m) * theta**m * (1 - theta) ** (l - m) * total
    return beta


def vix_from_factors(x: np.ndarray, y: np.ndarray, beta: np.ndarray, delta: float) -> np.ndarray:
    """VIX_T in index points, sqrt(h_T(x, y)) with h_T from `vix_beta`."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    deg2 = beta.shape[0] - 1
    xp = [np.ones_like(x)]
    yp = [np.ones_like(y)]
    for _ in range(deg2):
        xp.append(xp[-1] * x)
        yp.append(yp[-1] * y)
    h = np.zeros_like(x)
    for m in range(deg2 + 1):
        for l in range(m, deg2 + 1):
            if beta[m, l] != 0.0:
                h += beta[m, l] * xp[m] * yp[l - m]
    h = 100.0**2 / delta * h
    return np.sqrt(np.maximum(h, 0.0))


def factor_cholesky(T: float, lam_x: float, lam_y: float) -> np.ndarray:
    """Lower Cholesky factor L(T) of Cov(X_T, Y_T) (numpy.linalg.cholesky)."""
    vxx, vyy, vxy = ou_covariance(T, lam_x, lam_y)
    return np.linalg.cholesky(np.array([[vxx, vxy], [vxy, vyy]]))


def cubature_factors(T: float, points: np.ndarray, weights: np.ndarray, lam_x: float,
                     lam_y: float, moment_match: bool = True) -> np.ndarray:
    """Nodes (x_r, y_r) = L(T) q_r of the cubature for (X_T, Y_T).

    With ``moment_match`` each coordinate is rescaled so that its fourth moment
    under the quantizer weights equals the Gaussian 3 Var^2 (the adjustment of
    the authors' code, two_factor_quintic_ou.py `vix_pricing_quantization`);
    an optimal quantizer otherwise under-states the tails of the Gaussian.
    """
    weights = np.asarray(weights, float)
    if points.shape != (weights.size, 2):
        raise ValueError("points must be (N, 2) matching weights")
    xy = points @ factor_cholesky(T, lam_x, lam_y).T
    if moment_match:
        vxx, vyy, _ = ou_covariance(T, lam_x, lam_y)
        target = 3.0 * np.array([vxx, vyy]) ** 2
        xy = xy * (target / np.sum(weights[:, None] * xy**4, axis=0)) ** 0.25
    return xy


def vix_cubature(T: float, strikes: np.ndarray, points: np.ndarray, weights: np.ndarray,
                 xi0: ForwardVariance, lam_x: float, lam_y: float, theta: float,
                 alpha: np.ndarray, delta: float, n_quad: int = 101,
                 moment_match: bool = True) -> tuple[float, np.ndarray]:
    """VIX futures F_T and undiscounted VIX call prices by single-sum cubature
    E[f(X_T, Y_T)] ~ sum_r w_r f(L(T) q_r) on a 2D N(0, I) grid (paper Section 2.2).

    `strikes` are in VIX points; returns (F_T, calls) in VIX points.
    """
    weights = np.asarray(weights, float)
    beta = vix_beta(T, xi0, lam_x, lam_y, theta, alpha, delta, n_quad)
    xy = cubature_factors(T, points, weights, lam_x, lam_y, moment_match)
    vix = vix_from_factors(xy[:, 0], xy[:, 1], beta, delta)
    fut = float(np.sum(weights * vix))
    strikes = np.atleast_1d(np.asarray(strikes, float))
    calls = np.array([np.sum(weights * np.maximum(vix - k, 0.0)) for k in strikes])
    return fut, calls


def piecewise_linear_forward_variance(t_nodes: np.ndarray, xi_nodes: np.ndarray) -> ForwardVariance:
    """xi_0(t) linear between nodes (t_0 = 0, xi_0(0)), ..., flat after the last node."""
    t_nodes = np.asarray(t_nodes, float)
    xi_nodes = np.asarray(xi_nodes, float)
    if t_nodes.shape != xi_nodes.shape or t_nodes[0] != 0.0 or np.any(xi_nodes <= 0):
        raise ValueError("need matching nodes starting at t=0 with positive forward variance")
    return lambda t: np.interp(np.asarray(t, float), t_nodes, xi_nodes)
