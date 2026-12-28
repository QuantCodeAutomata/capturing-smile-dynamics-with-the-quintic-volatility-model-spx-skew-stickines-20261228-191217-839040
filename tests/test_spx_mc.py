"""Tests of the SPX Monte Carlo pricer, ATM skew and model SSR (paper Section 2.3-2.4)."""

import numpy as np

from src.black import bs_call
from src.quintic import flat_forward_variance
from src.spx_mc import QuinticParams, atm_quantities, quintic_term_structure, spx_smile

CONST_VOL = QuinticParams(lam_x=30.0, lam_y=1.0, theta=0.7, rho=-0.7, alpha=(1.0, 0, 0, 0, 0, 0))
QUINTIC = QuinticParams(lam_x=33.754, lam_y=2.027, theta=0.678, rho=-0.588,
                        alpha=(0.0025, 0.009, -0.0594, -0.0328, 0.3239, 1.0))


def test_constant_polynomial_gives_flat_black_scholes_smile() -> None:
    """p(z) = 1 makes sigma_t = sqrt(xi_0): the smile is flat at sqrt(xi_0)."""
    xi0 = flat_forward_variance(0.04)
    k = np.array([-0.1, 0.0, 0.05])
    iv = spx_smile(0.5, k, CONST_VOL, xi0, n_paths=4000, n_steps=50, seed=1)
    assert np.allclose(iv, 0.2, atol=2e-3)
    price = bs_call(1.0, 0.2, 0.5, np.exp(k))
    assert np.all(price > 0)


def test_quintic_negative_rho_gives_positive_skew_and_ssr_above_one_short_end() -> None:
    """rho < 0 gives a downward sloping smile (skew > 0) and the short-end SSR is
    above 1, below its T -> 0 limit of 2 (Section 2.4)."""
    out = atm_quantities(0.1, QUINTIC, flat_forward_variance(0.098 ** 2), n_paths=20000,
                         n_steps=30, seed=3)
    assert out["skew"] > 0
    assert 1.0 < out["ssr"] < 2.0
    assert abs(out["atm_iv"] - 0.098) < 0.02


def test_ssr_decays_with_maturity_and_bump_is_deterministic() -> None:
    """Model SSR decreases with maturity for the Section 3.1 parameters, and common
    random numbers make two runs with the same seed identical."""
    T = np.array([0.1, 1.0])
    xi0 = flat_forward_variance(0.098 ** 2)
    a = quintic_term_structure(T, QUINTIC, xi0, 10000, 252, 10, seed=5)
    b = quintic_term_structure(T, QUINTIC, xi0, 10000, 252, 10, seed=5)
    assert np.allclose(np.asarray(a["ssr"]), np.asarray(b["ssr"]))
    assert a["ssr"][0] > a["ssr"][1] > 0
    assert a["skew"][0] > a["skew"][1] > 0
