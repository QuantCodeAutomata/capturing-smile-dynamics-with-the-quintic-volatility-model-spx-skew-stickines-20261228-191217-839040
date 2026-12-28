"""Market smiles of SPX and VIX options on one date (paper Section 3.2, Figure 4).

From one day of option prices per expiry: the forward F and discount factor D
by put-call parity C - P = D (F - K), undiscounted prices price / D, Black-76
implied volatilities and log-moneyness k = log(K / F). The SPX forward variance
curve xi_0 is built from the variance-swap strip of the market smiles
(Carr-Madan replication), int_0^T xi_0(t) dt = E[int_0^T sigma_t^2 dt].

Custom implementation; inputs are rows of ``data.data_loader.load_option_snapshot``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.black import bs_call, implied_vol
from src.quintic import ForwardVariance, spline_forward_variance

YEAR_DAYS = 365.25  # day count of option maturities (authors' code)
ATM_EXTRAP_MAX_K = 0.15  # max |k| of the nearest quote for one-sided ATM extrapolation; not specified in the paper


def implied_forward(strikes: np.ndarray, calls: np.ndarray, puts: np.ndarray,
                    n_near: int = 6) -> tuple[float, float]:
    """Forward F and discount factor D by least squares on C - P = D F - D K over the
    `n_near` strikes with the smallest |C - P| (closest to the money)."""
    strikes, calls, puts = (np.asarray(a, float) for a in (strikes, calls, puts))
    ok = np.isfinite(calls) & np.isfinite(puts) & (calls > 0) & (puts > 0)
    if ok.sum() < 2:
        raise ValueError("put-call parity needs at least two strikes quoted on both sides")
    k, diff = strikes[ok], (calls - puts)[ok]
    near = np.argsort(np.abs(diff))[:max(2, n_near)]
    slope, intercept = np.polyfit(k[near], diff[near], 1)
    disc = -slope
    if not 0.5 < disc <= 1.05:
        disc = 1.0  # parity regression unstable on too few strikes: zero rates
        intercept = float(np.mean(diff[near] + k[near]))
        return intercept, disc
    return intercept / disc, disc


def market_smiles(chain: pd.DataFrame, valuation_date: str, price_col: str = "close",
                  k_range: tuple[float, float] | None = None, otm_only: bool = True,
                  min_price: float = 0.0,
                  rate_curve: tuple[np.ndarray, np.ndarray] | None = None) -> pd.DataFrame:
    """Implied volatilities of one option chain on `valuation_date`.

    `chain` has columns expiration_date, strike_price, contract_type and `price_col`.
    Returns rows expiry, T (years), strike, k = log(K/F), type, price (undiscounted),
    iv, forward, discount. With `rate_curve` = (maturities in years, yields in decimals)
    the discount factor is D = exp(-r(T) T) (r linearly interpolated) and only the
    forward is taken from put-call parity, as the median of K + (C - P) / D over the
    six strikes quoted on both sides with the smallest |C - P|.
    """
    t0 = pd.Timestamp(valuation_date)
    out = []
    for expiry, grp in chain.groupby("expiration_date"):
        T = (pd.Timestamp(expiry) - t0).days / YEAR_DAYS
        wide = grp.pivot_table(index="strike_price", columns="contract_type", values=price_col,
                               aggfunc="mean")
        if not {"call", "put"} <= set(wide.columns):
            continue
        if rate_curve is None:
            fwd, disc = implied_forward(wide.index.values, wide["call"].values, wide["put"].values)
        else:
            disc = float(np.exp(-np.interp(T, *rate_curve) * T))
            both = wide.dropna()
            if both.empty:
                continue
            near = np.argsort(np.abs((both["call"] - both["put"]).values))[:6]
            fwd = float(np.median(both.index.values[near] + (both["call"] - both["put"]).values[near] / disc))
        for kind in ("call", "put"):
            s = wide[kind].dropna()
            s = s[s > min_price]
            strikes, prices = s.index.values.astype(float), s.values / disc
            if otm_only:
                keep = strikes >= fwd if kind == "call" else strikes < fwd
                strikes, prices = strikes[keep], prices[keep]
            iv = implied_vol(prices, fwd, strikes, T, "c" if kind == "call" else "p")
            out.append(pd.DataFrame({"expiry": pd.Timestamp(expiry), "T": T, "strike": strikes,
                                     "k": np.log(strikes / fwd), "type": kind, "price": prices,
                                     "iv": iv, "forward": fwd, "discount": disc}))
    if not out:
        raise ValueError("no expiry with both calls and puts")
    smiles = pd.concat(out, ignore_index=True).dropna(subset=["iv"])
    if k_range is not None:
        smiles = smiles[smiles["k"].between(*k_range)]
    return smiles.sort_values(["T", "strike"], ignore_index=True)


def variance_swap_variance(k: np.ndarray, iv: np.ndarray, T: float, n_grid: int = 4001) -> float:
    """Total variance E[int_0^T sigma^2 dt] = 2 int OTM(K) / K^2 dK (F = 1, Carr-Madan), with
    the implied vol interpolated linearly in k and extrapolated flat beyond the quotes."""
    order = np.argsort(k)
    k, iv = np.asarray(k, float)[order], np.asarray(iv, float)[order]
    width = 10.0 * np.max(iv) * np.sqrt(T)
    grid = np.linspace(-width, width, n_grid)
    vol = np.interp(grid, k, iv)
    strikes = np.exp(grid)
    calls = bs_call(1.0, vol, T, strikes)
    otm = np.where(grid >= 0, calls, calls - (1.0 - strikes))
    return float(2.0 * np.trapz(otm / strikes, grid))  # dK / K^2 = dk / K


def forward_variance_from_smiles(smiles: pd.DataFrame) -> tuple[ForwardVariance, pd.DataFrame]:
    """xi_0 from the variance-swap strip: cubic spline through (0, 0) and (T_i, w_i) of the
    integrated variance (spline parameterisation of the authors' code). The strip is
    made non-decreasing by a running maximum (calendar arbitrage free).

    Returns (xi_0, table of T, total variance, variance-swap vol)."""
    rows = []
    for T, grp in smiles.groupby("T"):
        rows.append({"T": T, "w": variance_swap_variance(grp["k"].values, grp["iv"].values, T)})
    table = pd.DataFrame(rows).sort_values("T", ignore_index=True)
    table["w"] = np.maximum.accumulate(table["w"].values)
    table["vs_vol"] = np.sqrt(table["w"] / table["T"])
    t_nodes = np.concatenate([[0.0], table["T"].values])
    w_nodes = np.concatenate([[0.0], table["w"].values])
    return spline_forward_variance(t_nodes, w_nodes), table


def thin_smile(k: np.ndarray, n_max: int) -> np.ndarray:
    """Indices of at most `n_max` quotes spread evenly over the sorted log-moneyness `k`."""
    order = np.argsort(k)
    if len(order) <= n_max:
        return order
    return order[np.unique(np.round(np.linspace(0, len(order) - 1, n_max)).astype(int))]


def joint_market(spx: pd.DataFrame, vix: pd.DataFrame | None, n_max: int) -> dict:
    """Calibration targets from `market_smiles` tables of SPX and VIX options.

    SPX: per maturity, log-moneyness and implied vols (at most `n_max` quotes) and the
    ATM implied vol, linearly interpolated in k at k = 0. VIX: per maturity, strikes
    (VIX points) and implied vols, and the VIX futures price taken as the parity forward
    of the VIX options. Returns dict with spx_T, spx_k, spx_iv, spx_atm, atm_iv_0 (ATM IV
    of the shortest maturity) and vix_T, vix_K, vix_iv, vix_fut when `vix` is given.
    """
    market: dict = {"spx_T": [], "spx_k": [], "spx_iv": [], "spx_atm": []}
    for T, grp in spx.groupby("T"):
        k, iv = grp["k"].values, grp["iv"].values
        o = np.argsort(k)
        keep = thin_smile(k, n_max)
        market["spx_T"].append(float(T))
        market["spx_k"].append(k[keep])
        market["spx_iv"].append(iv[keep])
        if k.min() < 0 < k.max():
            atm = float(np.interp(0.0, k[o], iv[o]))
        else:
            # one-sided long-dated smile: linear extrapolation from the two quotes nearest k = 0
            near = np.argsort(np.abs(k))[:2]
            if len(near) < 2 or np.abs(k[near]).min() > ATM_EXTRAP_MAX_K:
                raise ValueError(f"SPX smile at T={T:.3f} too far from the money")
            slope = (iv[near[1]] - iv[near[0]]) / (k[near[1]] - k[near[0]])
            atm = float(iv[near[0]] - slope * k[near[0]])
        market["spx_atm"].append(atm)
    market["spx_atm"] = np.array(market["spx_atm"])
    market["atm_iv_0"] = float(market["spx_atm"][0])
    if vix is not None:
        market.update({"vix_T": [], "vix_K": [], "vix_iv": [], "vix_fut": []})
        for T, grp in vix.groupby("T"):
            keep = thin_smile(grp["k"].values, n_max)
            market["vix_T"].append(float(T))
            market["vix_K"].append(grp["strike"].values[keep].astype(float))
            market["vix_iv"].append(grp["iv"].values[keep])
            market["vix_fut"].append(float(grp["forward"].iloc[0]))
        market["vix_fut"] = np.array(market["vix_fut"])
    return market


def load_joint_market(spx_expiries: tuple[str, ...], vix_expiries: tuple[str, ...] | None,
                      date: str, window: tuple[str, str], spx_logk_range: tuple[float, float],
                      vix_strike_range: tuple[float, float], n_max: int) -> tuple[dict, pd.DataFrame, pd.DataFrame | None]:
    """SPX (and VIX) smiles on `date` through `data.data_loader`, as `joint_market` targets.

    Returns (market dict, SPX `market_smiles` table, VIX table or None).
    """
    from data.data_loader import load_option_snapshot, load_treasury_curve

    rate_curve = load_treasury_curve(date)
    spx_chain = load_option_snapshot("SPX", list(spx_expiries), date, *window, 1300.0, 2800.0, "SPX")
    spx = market_smiles(spx_chain, date, k_range=spx_logk_range, rate_curve=rate_curve)
    vix = None
    if vix_expiries:
        vix_chain = load_option_snapshot("VIX", list(vix_expiries), date, *window, 0.0, 1000.0)
        vix = market_smiles(vix_chain, date, rate_curve=rate_curve)
        vix = vix[vix["strike"].between(*vix_strike_range)].reset_index(drop=True)
    return joint_market(spx, vix, n_max), spx, vix
