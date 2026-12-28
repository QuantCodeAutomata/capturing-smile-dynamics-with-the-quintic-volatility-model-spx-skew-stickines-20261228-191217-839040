"""exp_7: stylized facts of S&P 500 returns vs the Quintic OU model (paper Section 4, Figure 8).

Empirical sample: daily closes 2000-2017 of SPY (S&P 500 proxy). Model: one
20-year path on a 5-minute grid with the Section 4 parameters. Statistics follow
Cont (2001): volatility clustering, aggregational skewness and kurtosis, leverage effect.

Run: python -m exp.exp7_stylized_facts
"""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import kurtosis, skew  # noqa: E402

from data.data_loader import load_ohlcv  # noqa: E402
from src.config import (  # noqa: E402
    EXP7_ACF_LAGS, EXP7_END, EXP7_HORIZONS, EXP7_LEV_LAGS, EXP7_N_BOOT, EXP7_START, RESULTS_DIR,
    SEED, SF_DAYS_PER_YEAR, SF_PARAMS, SF_STEPS_PER_DAY, SF_XI0, SF_YEARS,
)
from src.spx_mc import QuinticParams, simulate_long_path  # noqa: E402
from src.stylized_facts import (  # noqa: E402
    abs_return_acf, aggregate, aggregated_moments, leverage_correlation, power_law_fit,
)

SPX_PROXY = "SPY"  # S&P 500 ETF used in place of the index (index bars not available to us)
EXP7_ACF_REPORT_LAGS = (5, 10, 25, 50, 100, 150, 200, 250)  # tabulated ACF lags (days); read from Figure 8
EXP7_LEV_REPORT_LAGS = (-60, -20, -5, -1, 0, 1, 5, 20, 60)  # tabulated leverage lags (days); not specified in the paper
EXP7_LEV_MEAN_LAGS = (1, 20)  # lag range of the averaged leverage correlation (days); not specified in the paper
EXP7_N_SEEDS = 50  # extra independent 20-year model paths (seed dispersion); not specified in the paper
EXP7_PAPER = {  # values quoted in Section 4 / read from Figure 8: (spx, model)
    ("abs_acf", 5): (0.33, 0.30), ("abs_acf", 250): (0.05, 0.14),
    ("skewness", 100): (-1.55, -2.05),
    ("excess_kurtosis", 1): (8.6, 11.0), ("excess_kurtosis", 250): (1.7, 1.7),
}


def daily_log_returns(start: str, end: str) -> tuple[pd.Series, dict]:
    """Close-to-close log returns of the dividend-adjusted S&P 500 proxy."""
    bars, meta = load_ohlcv([SPX_PROXY], start, end, "1d")
    close = bars.set_index("date")["close"].astype(float).sort_index()
    return np.log(close).diff().dropna(), meta


def series_stats(r: np.ndarray, seed: int) -> dict:
    """All Figure 8 statistics of one daily return series."""
    lags = np.arange(EXP7_ACF_LAGS[0], EXP7_ACF_LAGS[1] + 1)
    acf = abs_return_acf(r, lags)
    a, b = power_law_fit(lags, acf)
    lev_lags, lev = leverage_correlation(r, EXP7_LEV_LAGS)
    mom = aggregated_moments(r, EXP7_HORIZONS, EXP7_N_BOOT, seed)
    return dict(acf_lags=lags, acf=acf, pl_a=a, pl_b=b, lev_lags=lev_lags, lev=lev, mom=mom)


def point_stats(r: np.ndarray) -> dict[tuple[str, float], float]:
    """Point estimates (no bootstrap) of the tabulated statistics, keyed by (statistic, lag)."""
    lags = np.asarray(EXP7_ACF_REPORT_LAGS)
    out = {("abs_acf", float(k)): v for k, v in zip(lags, abs_return_acf(r, lags))}
    full = np.arange(EXP7_ACF_LAGS[0], EXP7_ACF_LAGS[1] + 1)
    out[("abs_acf_powerlaw_b", np.nan)] = power_law_fit(full, abs_return_acf(r, full))[1]
    for tau in EXP7_HORIZONS:
        agg = aggregate(r, tau)
        out[("skewness", float(tau))] = skew(agg)
        out[("excess_kurtosis", float(tau))] = kurtosis(agg)
    lev_lags, lev = leverage_correlation(r, EXP7_LEV_LAGS)
    for k in EXP7_LEV_REPORT_LAGS:
        out[("leverage", float(k))] = lev[lev_lags == k][0]
    sel = (lev_lags >= EXP7_LEV_MEAN_LAGS[0]) & (lev_lags <= EXP7_LEV_MEAN_LAGS[1])
    out[(f"leverage_mean_{EXP7_LEV_MEAN_LAGS[0]}_{EXP7_LEV_MEAN_LAGS[1]}", np.nan)] = lev[sel].mean()
    return out


def seed_dispersion(n_days: int) -> pd.DataFrame:
    """5%, 50% and 95% quantiles of the point statistics over EXP7_N_SEEDS independent model paths."""
    params = QuinticParams(**SF_PARAMS)
    recs = []
    for k in range(EXP7_N_SEEDS):
        r, _ = simulate_long_path(n_days, SF_STEPS_PER_DAY, SF_DAYS_PER_YEAR, params, SF_XI0, SEED + 1000 + k)
        recs.append(point_stats(r))
    keys = list(recs[0])
    vals = np.array([[rec[key] for key in keys] for rec in recs])
    q = np.quantile(vals, [0.05, 0.5, 0.95], axis=0)
    return pd.DataFrame({"statistic": [key[0] for key in keys], "lag": [key[1] for key in keys],
                         "model_seeds_p05": q[0], "model_seeds_median": q[1], "model_seeds_p95": q[2]})


def stats_table(spx: dict, model: dict) -> pd.DataFrame:
    """Aggregate table: rows = statistic x lag/horizon; columns = spx, model, CIs, paper values."""
    rows = []

    def add(stat: str, lag: float, s: float, m: float, s_ci=(np.nan, np.nan), m_ci=(np.nan, np.nan)):
        p = EXP7_PAPER.get((stat, lag), (np.nan, np.nan))
        rows.append(dict(statistic=stat, lag=lag, spx=s, spx_lo=s_ci[0], spx_hi=s_ci[1], model=m,
                         model_lo=m_ci[0], model_hi=m_ci[1], paper_spx=p[0], paper_model=p[1]))

    for k in EXP7_ACF_REPORT_LAGS:
        i = k - EXP7_ACF_LAGS[0]
        add("abs_acf", k, spx["acf"][i], model["acf"][i])
    add("abs_acf_powerlaw_a", np.nan, spx["pl_a"], model["pl_a"])
    add("abs_acf_powerlaw_b", np.nan, spx["pl_b"], model["pl_b"])
    for j, tau in enumerate(EXP7_HORIZONS):
        ms, mm = spx["mom"], model["mom"]
        add("skewness", tau, ms.skew[j], mm.skew[j], (ms.skew_lo[j], ms.skew_hi[j]),
            (mm.skew_lo[j], mm.skew_hi[j]))
        add("excess_kurtosis", tau, ms.kurt[j], mm.kurt[j], (ms.kurt_lo[j], ms.kurt_hi[j]),
            (mm.kurt_lo[j], mm.kurt_hi[j]))
    for k in EXP7_LEV_REPORT_LAGS:
        i = k + EXP7_LEV_LAGS
        add("leverage", k, spx["lev"][i], model["lev"][i])

    def sel(d: dict) -> np.ndarray:
        return d["lev"][(d["lev_lags"] >= EXP7_LEV_MEAN_LAGS[0]) & (d["lev_lags"] <= EXP7_LEV_MEAN_LAGS[1])]

    add(f"leverage_mean_{EXP7_LEV_MEAN_LAGS[0]}_{EXP7_LEV_MEAN_LAGS[1]}", np.nan, sel(spx).mean(),
        sel(model).mean())
    return pd.DataFrame(rows)


def plot(spx: dict, model: dict, path: Path) -> None:
    """Four panels of Figure 8: volatility clustering, skewness, kurtosis, leverage."""
    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5))
    styles = {"S&P 500 (SPY)": (spx, "tab:blue"), "Quintic model": (model, "tab:red")}
    a = ax[0, 0]
    for name, (d, c) in styles.items():
        a.plot(d["acf_lags"], d["acf"], ".", ms=3, color=c, label=name)
        a.plot(d["acf_lags"], d["pl_a"] * d["acf_lags"] ** (-d["pl_b"]), "-", color=c,
               label=f"fit $a\\tau^{{-b}}$, b={d['pl_b']:.2f}")
    a.set(title="Volatility clustering: ACF of $|r_t|$", xlabel="lag (days)")
    h = np.asarray(EXP7_HORIZONS, float)
    for a, key, title in ((ax[0, 1], "skew", "Skewness of $\\tau$-day returns"),
                          (ax[1, 0], "kurt", "Excess kurtosis of $\\tau$-day returns")):
        for shift, (name, (d, c)) in zip((-2.0, 2.0), styles.items()):
            m = d["mom"]
            val, lo, hi = getattr(m, key), getattr(m, key + "_lo"), getattr(m, key + "_hi")
            a.errorbar(h + shift, val, yerr=[val - lo, hi - val], fmt="o-", color=c, capsize=3,
                       label=f"{name} (95% block-bootstrap CI)")
        a.axhline(0, color="k", lw=0.5)
        a.set(title=title, xlabel="horizon $\\tau$ (days)")
    a = ax[1, 1]
    for name, (d, c) in styles.items():
        a.plot(d["lev_lags"], d["lev"], "o-", ms=2, color=c, label=name)
    a.axhline(0, color="k", lw=0.5)
    a.set(title="Leverage effect: corr$(r_t, r_{t+\\tau}^2)$", xlabel="lag $\\tau$ (days)")
    for a in ax.ravel():
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    out = Path(RESULTS_DIR)
    out.mkdir(exist_ok=True)

    t = time.time()
    r_spx, meta = daily_log_returns(EXP7_START, EXP7_END)
    t_load = time.time() - t

    t = time.time()
    n_days = SF_YEARS * SF_DAYS_PER_YEAR
    r_model, _ = simulate_long_path(n_days, SF_STEPS_PER_DAY, SF_DAYS_PER_YEAR, QuinticParams(**SF_PARAMS),
                                    SF_XI0, SEED)
    t_sim = time.time() - t

    t = time.time()
    spx = series_stats(r_spx.to_numpy(), SEED)
    model = series_stats(r_model, SEED + 1)
    t_stats = time.time() - t

    t = time.time()
    table = stats_table(spx, model).merge(seed_dispersion(n_days), on=["statistic", "lag"], how="left")
    t_seeds = time.time() - t
    table.to_csv(out / "exp7_stylized_facts.csv", index=False, float_format="%.6g")
    plot(spx, model, out / "exp7_stylized_facts.png")

    detail = meta["ticker_details"][0]
    info = {
        "experiment": "exp_7 stylized facts (Section 4, Figure 8)",
        "spx_proxy": SPX_PROXY,
        "substitution": "S&P 500 index I:SPX not authorized in the data source; SPY ETF used as proxy",
        "requested_window": [EXP7_START, EXP7_END],
        "realized_first_return_date": str(r_spx.index[0].date()),
        "realized_last_return_date": str(r_spx.index[-1].date()),
        "n_daily_returns_spx": int(r_spx.size),
        "data_source": detail.get("data_source"),
        "data_warnings": meta.get("warnings"),
        "adjusted_for_dividends": detail.get("adjusted_for_dividends"),
        "model": {"params": SF_PARAMS, "xi0": SF_XI0, "years": SF_YEARS, "days_per_year": SF_DAYS_PER_YEAR,
                  "steps_per_day": SF_STEPS_PER_DAY, "n_days": n_days, "seed": SEED,
                  "annualized_vol_of_daily_returns": float(r_model.std() * np.sqrt(SF_DAYS_PER_YEAR))},
        "spx_annualized_vol_of_daily_returns": float(r_spx.std() * np.sqrt(252)),
        "bootstrap": (f"moving-block bootstrap of daily returns, block length = max(tau, 1), "
                      f"{EXP7_N_BOOT} resamples, 95% percentile intervals (scheme not specified in the paper)"),
        "acf_definition": "sample autocorrelation of |r_t| with full-sample mean and variance",
        "power_law_fit": f"curve_fit of a*tau^(-b) on lags {EXP7_ACF_LAGS[0]}..{EXP7_ACF_LAGS[1]}",
        "seed_dispersion": (f"model_seeds_p05/median/p95: quantiles of point estimates over {EXP7_N_SEEDS} "
                            f"independent {SF_YEARS}-year paths (seeds {SEED + 1000}..{SEED + 999 + EXP7_N_SEEDS})"),
        "leverage_definition": "Pearson corr(r_t, r_{t+tau}^2) over overlapping pairs",
        "runtime_seconds": {"load": round(t_load, 2), "simulation": round(t_sim, 2),
                            "statistics": round(t_stats, 2), "seed_dispersion": round(t_seeds, 2),
                            "total": round(time.time() - t0, 2)},
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    (out / "exp7_meta.json").write_text(json.dumps(info, indent=2, default=str))
    with pd.option_context("display.width", 200, "display.max_rows", 100):
        print(table.round(4).to_string(index=False))
    print(json.dumps(info["runtime_seconds"]), "peak MB", info["peak_rss_mb"])


if __name__ == "__main__":
    main()
