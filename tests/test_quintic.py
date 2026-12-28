"""Unit tests of the two-factor Quintic OU model components (paper Section 2)."""

from __future__ import annotations

import numpy as np
import pytest

from src.black import bs_call, implied_vol
from src.quintic import (cubature_factors, factor_cholesky, flat_forward_variance, g0_squared,
                         gaussian_moment, mean_p_squared, poly_eval, poly_square_coeffs, var_z,
                         vix_beta, vix_from_factors)

LX, LY, TH = 33.754, 2.027, 0.678
ALPHA = np.array([0.0025, 0.009, -0.0594, -0.0328, 0.3239, 1.0])


def test_poly_square_coeffs_is_cauchy_product() -> None:
    a = np.array([1.0, 2.0, 3.0])
    assert np.allclose(poly_square_coeffs(a), np.convolve(a, a))
    z = np.linspace(-1, 1, 7)
    assert np.allclose(poly_eval(poly_square_coeffs(a), z), poly_eval(a, z) ** 2)


def test_gaussian_moments() -> None:
    assert gaussian_moment(0, 2.0) == pytest.approx(1.0)
    assert gaussian_moment(3, 2.0) == pytest.approx(0.0)
    assert gaussian_moment(4, 2.0) == pytest.approx(3 * 4.0)
    assert gaussian_moment(6, 0.5) == pytest.approx(15 * 0.125)


def test_mean_p_squared_matches_monte_carlo() -> None:
    t = 0.5
    rng = np.random.default_rng(0)
    z = rng.standard_normal(2_000_000) * np.sqrt(var_z(t, LX, LY, TH))
    mc = np.mean(poly_eval(ALPHA, z) ** 2)
    assert float(mean_p_squared(t, LX, LY, TH, ALPHA)) == pytest.approx(mc, rel=1e-2)


def test_g0_normalisation_gives_forward_variance() -> None:
    xi0 = flat_forward_variance(0.03)
    t = np.array([0.1, 1.0])
    g2 = g0_squared(t, xi0, LX, LY, TH, ALPHA)
    assert np.allclose(g2 * mean_p_squared(t, LX, LY, TH, ALPHA), 0.03)


def test_cholesky_reproduces_covariance() -> None:
    L = factor_cholesky(0.25, LX, LY)
    vxx = (1 - np.exp(-2 * LX * 0.25)) / (2 * LX)
    vxy = (1 - np.exp(-(LX + LY) * 0.25)) / (LX + LY)
    assert np.allclose((L @ L.T)[0], [vxx, vxy])


def test_expected_vix_squared_equals_forward_variance() -> None:
    """E[VIX_T^2] = 100^2/Delta int_T^{T+Delta} xi_0(s) ds (paper Section 2.1)."""
    xi0 = flat_forward_variance(0.03)
    delta, T = 30 / 360, 0.25
    beta = vix_beta(T, xi0, LX, LY, TH, ALPHA, delta)
    rng = np.random.default_rng(1)
    xy = rng.standard_normal((1_000_000, 2)) @ factor_cholesky(T, LX, LY).T
    vix = vix_from_factors(xy[:, 0], xy[:, 1], beta, delta)
    assert np.mean(vix**2) == pytest.approx(100**2 * 0.03, rel=1e-2)


def test_moment_matched_cubature_fourth_moment() -> None:
    rng = np.random.default_rng(2)
    pts = rng.standard_normal((500, 2)) * 0.9
    w = np.full(500, 1 / 500)
    xy = cubature_factors(0.5, pts, w, LX, LY, moment_match=True)
    vxx = (1 - np.exp(-2 * LX * 0.5)) / (2 * LX)
    assert np.sum(w * xy[:, 0] ** 4) == pytest.approx(3 * vxx**2)


def test_black_roundtrip_and_edge_cases() -> None:
    p = bs_call(100.0, 0.2, 0.5, 105.0)
    assert implied_vol(p, 100.0, 105.0, 0.5) == pytest.approx(0.2, abs=1e-8)
    assert np.isnan(implied_vol(0.0, 100.0, 105.0, 0.5))
    assert bs_call(100.0, 0.0, 0.5, 90.0) == pytest.approx(10.0)


def test_psd_cholesky_handles_near_singular_step_covariance() -> None:
    from src.spx_mc import psd_cholesky, step_cholesky
    c = np.array([[2.0, 1.0], [1.0, 3.0]])
    assert np.allclose(psd_cholesky(c), np.linalg.cholesky(c))
    singular = np.array([[1.0, 1.0], [1.0, 1.0]])
    L = psd_cholesky(singular)
    assert np.allclose(L @ L.T, singular)
    L3 = step_cholesky(1.0 / 2016, 35.09, 1.1056)
    assert np.all(np.isfinite(L3)) and L3[0, 0] > 0
