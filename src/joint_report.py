"""Summary tables and figures of the SPX/VIX smile calibrations (paper Sections 3.2-3.3, Appendix A)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def smile_fit_table(model: dict, market: dict) -> pd.DataFrame:
    """One row per maturity (SPX, VIX and VIX futures) with the fit errors.

    Columns: product, T (years), n_quotes, rmse_iv (absolute implied-vol RMSE),
    max_abs_iv_err, mean_rel_err (mean |model/market - 1|), market_atm / model_atm
    (SPX only), market_fut / model_fut (VIX only).
    """
    rows = []
    for i, T in enumerate(market["spx_T"]):
        err = np.asarray(model["spx_iv"][i]) - np.asarray(market["spx_iv"][i])
        rows.append({"product": "SPX", "T": T, "n_quotes": len(err),
                     "rmse_iv": float(np.sqrt(np.nanmean(err ** 2))),
                     "max_abs_iv_err": float(np.nanmax(np.abs(err))),
                     "mean_rel_err": float(np.nanmean(np.abs(err) / market["spx_iv"][i])),
                     "market_atm": float(market["spx_atm"][i]), "model_atm": float(model["spx_atm"][i])})
    for i, T in enumerate(market.get("vix_T", [])):
        err = np.asarray(model["vix_iv"][i]) - np.asarray(market["vix_iv"][i])
        rows.append({"product": "VIX", "T": T, "n_quotes": len(err),
                     "rmse_iv": float(np.sqrt(np.nanmean(err ** 2))),
                     "max_abs_iv_err": float(np.nanmax(np.abs(err))),
                     "mean_rel_err": float(np.nanmean(np.abs(err) / market["vix_iv"][i])),
                     "market_fut": float(market["vix_fut"][i]), "model_fut": float(model["vix_fut"][i])})
    return pd.DataFrame(rows)


def plot_smiles(model: dict, market: dict, title: str, path: Path, spx: bool = True) -> None:
    """Market vs model implied-vol smiles, one panel per maturity (SPX in log-moneyness,
    VIX in strike with the futures price as a vertical line)."""
    key = "spx" if spx else "vix"
    Ts = market[f"{key}_T"]
    ncol = 4
    nrow = int(np.ceil(len(Ts) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    for i, T in enumerate(Ts):
        ax = axes[i // ncol, i % ncol]
        x = market["spx_k"][i] if spx else market["vix_K"][i]
        o = np.argsort(x)
        ax.plot(np.asarray(x)[o], np.asarray(market[f"{key}_iv"][i])[o], "ro", ms=3, label="market")
        ax.plot(np.asarray(x)[o], np.asarray(model[f"{key}_iv"][i])[o], "b-", label="model")
        if not spx:
            ax.axvline(market["vix_fut"][i], color="r", ls=":", label="market future")
            ax.axvline(model["vix_fut"][i], color="b", ls=":", label="model future")
        ax.set_title(f"{key.upper()} T={T * 365.25:.0f}d")
        ax.set_xlabel("log-moneyness k" if spx else "strike (VIX points)")
        ax.set_ylabel("implied volatility")
        if i == 0:
            ax.legend(fontsize=7)
    for j in range(len(Ts), nrow * ncol):
        axes[j // ncol, j % ncol].axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_ssr(curves: dict[str, tuple[np.ndarray, np.ndarray]], band: tuple[float, float] | None,
             title: str, path: Path) -> None:
    """SSR term structures (label -> (maturities, SSR)) with the optional empirical band."""
    fig, ax = plt.subplots(figsize=(6, 4))
    for label, (T, r) in curves.items():
        ax.plot(T, r, "o-" if "paper" not in label else "x--", label=label, ms=4)
    if band is not None:
        ax.axhspan(band[0], band[1], color="grey", alpha=0.2, label=f"empirical range {band}")
    ax.set_xlabel("maturity T (years)")
    ax.set_ylabel("SSR R_{0,T}")
    ax.set_title(title)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
