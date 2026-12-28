"""Black-Scholes / Black-76 prices and implied volatilities (zero rates, forward measure)."""

from __future__ import annotations

import numpy as np
from py_vollib.black_scholes.implied_volatility import implied_volatility as _bs_iv
from scipy.special import ndtr


def bs_call(forward: np.ndarray | float, vol: np.ndarray | float, maturity: float,
            strike: np.ndarray | float) -> np.ndarray:
    """Undiscounted Black call price E[(F_T - K)^+] with total std vol*sqrt(T).

    Zero volatility returns the intrinsic value.
    """
    forward = np.asarray(forward, dtype=float)
    vol = np.asarray(vol, dtype=float)
    strike = np.asarray(strike, dtype=float)
    std = vol * np.sqrt(maturity)
    with np.errstate(divide="ignore", invalid="ignore"):
        d1 = (np.log(forward / strike) + 0.5 * std**2) / std
        price = forward * ndtr(d1) - strike * ndtr(d1 - std)
    intrinsic = np.maximum(forward - strike, 0.0)
    return np.where(std > 0, price, intrinsic)


def implied_vol(price: np.ndarray | float, forward: np.ndarray | float,
                strike: np.ndarray | float, maturity: float,
                flag: str = "c") -> np.ndarray:
    """Black implied volatility of undiscounted prices (py_vollib, Jaeckel's
    "Let's be rational" with r=0, which coincides with Black-76 on the forward).

    Prices outside the no-arbitrage bounds return NaN.
    """
    price, forward, strike = np.broadcast_arrays(
        np.asarray(price, float), np.asarray(forward, float), np.asarray(strike, float))
    out = np.full(price.shape, np.nan)
    for idx in np.ndindex(price.shape):
        p, f, k = price[idx], forward[idx], strike[idx]
        intrinsic = max(f - k, 0.0) if flag == "c" else max(k - f, 0.0)
        upper = f if flag == "c" else k
        if not np.isfinite(p) or p <= intrinsic or p >= upper:
            continue
        try:
            value = _bs_iv(p, f, k, maturity, 0.0, flag)
        except Exception:  # py_vollib raises on prices it cannot invert
            continue
        if np.isfinite(value) and 0 < value < 20:
            out[idx] = value
    return out
