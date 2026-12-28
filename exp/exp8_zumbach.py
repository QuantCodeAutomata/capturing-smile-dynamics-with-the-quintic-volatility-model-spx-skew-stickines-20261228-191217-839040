"""exp_8: Zumbach effect, S&P 500 2010-2017 vs the Quintic OU model (paper Section 4, Figure 9).

rho_tilde(+tau) correlates past squared daily returns with future realized variance,
rho_tilde(-tau) past realized variance with future squared returns, and
Z(tau) = sum_{i<=tau} (rho_tilde(i) - rho_tilde(-i)) (Chicheportiche & Bouchaud 2014, Eq. 25).

Run: python -m exp.exp8_zumbach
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

from data.data_loader import load_ohlcv  # noqa: E402
from src.config import (  # noqa: E402
    EXP8_END, EXP8_MAX_LAG, EXP8_START, RESULTS_DIR, SEED, SF_DAYS_PER_YEAR, SF_PARAMS, SF_STEPS_PER_DAY,
    SF_XI0, SF_YEARS,
)
from src.spx_mc import QuinticParams, simulate_long_path  # noqa: E402
from src.stylized_facts import (  # noqa: E402
    ZumbachCurves, realized_variance_from_intraday, session_bars, zumbach_curves,
)

SPX_PROXY = "SPY"  # S&P 500 ETF used in place of the index (index bars not available to us)
INTRADAY_LOAD_WINDOW = ("2004-01-01", "2017-12-31")  # one 5-minute load shared with exp_7, sliced to EXP8 dates
RV_ANNUALIZATION = 252  # sigma_tilde_t^2 = 252 sum_i r_{t,i}^2; paper Section 4
EXP8_NORMALIZATION = "product"  # Pearson normalization of rho_tilde; the paper prints a single bracket
EXP8_N_SEEDS = 50  # extra independent 20-year model paths (seed dispersion of Z); not specified in the paper
EXP8_PAPER_Z31 = {"spx": 0.31, "model": 0.35}  # Z(31); paper Section 4, Figure 9


def empirical_series(start: str, end: str) -> tuple[pd.DataFrame, dict]:
    """Aligned daily log returns (close-to-close) and annualized 5-minute realized variance."""
    t = time.time()
    daily, meta_d = load_ohlcv([SPX_PROXY], start, end, "1d")
    t_daily = time.time() - t
    t = time.time()
    intraday, meta_i = load_ohlcv([SPX_PROXY], *INTRADAY_LOAD_WINDOW, "5m")
    t_intraday = time.time() - t
    close = daily.set_index("date")["close"].astype(float).sort_index()
    r = np.log(close).diff().dropna()
    local_date = intraday["timestamp"].dt.tz_convert("America/New_York").dt.tz_localize(None).dt.normalize()
    intraday = intraday[(local_date >= pd.Timestamp(start)) & (local_date <= pd.Timestamp(end))]
    rv = realized_variance_from_intraday(intraday)
    bars_per_day = session_bars(intraday).groupby("session_date").size()
    df = pd.concat({"r": r, "rv": RV_ANNUALIZATION * rv}, axis=1, join="inner")
    info = {
        "daily_source": meta_d["ticker_details"][0].get("data_source"),
        "daily_warnings": meta_d.get("warnings"),
        "intraday_source": meta_i["ticker_details"][0].get("data_source"),
        "intraday_warnings": meta_i.get("warnings"),
        "n_daily_returns": int(r.size),
        "n_rv_days": int(rv.size),
        "n_aligned_days": int(len(df)),
        "session_bars_per_day": {"min": int(bars_per_day.min()), "median": float(bars_per_day.median()),
                                 "days_below_78": int((bars_per_day < 78).sum())},
        "load_seconds": {"daily": round(t_daily, 2), "intraday_5m": round(t_intraday, 2)},
    }
    return df, info


def seed_dispersion_z(n_days: int) -> np.ndarray:
    """5%, 50%, 95% quantiles of the model Z(tau) over EXP8_N_SEEDS independent paths, shape (3, max_lag)."""
    params = QuinticParams(**SF_PARAMS)
    zs = []
    for k in range(EXP8_N_SEEDS):
        r, rv = simulate_long_path(n_days, SF_STEPS_PER_DAY, SF_DAYS_PER_YEAR, params, SF_XI0, SEED + 1000 + k)
        zs.append(zumbach_curves(r, RV_ANNUALIZATION * rv, EXP8_MAX_LAG, EXP8_NORMALIZATION).z)
    return np.quantile(np.array(zs), [0.05, 0.5, 0.95], axis=0)


def z31_sensitivity(df: pd.DataFrame) -> dict:
    """Z(max_lag) of the empirical series after removing the largest-RV day or one calendar year
    (removed days are dropped from the sequence; not specified in the paper)."""
    def z_last(sub: pd.DataFrame) -> float:
        return float(zumbach_curves(sub["r"].to_numpy(), sub["rv"].to_numpy(), EXP8_MAX_LAG,
                                    EXP8_NORMALIZATION).z[-1])

    top = df["rv"].idxmax()
    return {
        "largest_rv_day": str(top.date()),
        "largest_rv_day_value": float(df["rv"].max()),
        "Z31_without_largest_rv_day": z_last(df.drop(top)),
        "Z31_without_year": {int(y): z_last(df[df.index.year != y]) for y in sorted(set(df.index.year))},
    }


def plot(spx: ZumbachCurves, model: ZumbachCurves, z_q: np.ndarray, path: Path) -> None:
    """Figure 9: rho_tilde(+-tau) and Z(tau) for the S&P 500 proxy and the model."""
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.8))
    for name, d, c in (("S&P 500 (SPY)", spx, "tab:blue"), ("Quintic model", model, "tab:red")):
        ax[0].plot(d.lags, d.rho_plus, "o-", ms=3, color=c, label=f"{name} $\\tilde\\rho(\\tau)$")
        ax[0].plot(d.lags, d.rho_minus, "s--", ms=3, color=c, label=f"{name} $\\tilde\\rho(-\\tau)$")
        ax[1].plot(d.lags, d.z, "o-", ms=3, color=c, label=f"{name}, Z(31)={d.z[-1]:.2f}")
    ax[1].fill_between(model.lags, z_q[0], z_q[2], color="tab:red", alpha=0.15,
                       label=f"model 5-95% over {EXP8_N_SEEDS} paths")
    ax[0].set(title="Zumbach correlations", xlabel="lag $\\tau$ (days)")
    ax[1].set(title="Zumbach effect $Z(\\tau)$", xlabel="lag $\\tau$ (days)")
    ax[1].axhline(0, color="k", lw=0.5)
    for a in ax:
        a.legend(fontsize=8)
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    t0 = time.time()
    out = Path(RESULTS_DIR)
    out.mkdir(exist_ok=True)
    df, data_info = empirical_series(EXP8_START, EXP8_END)

    t = time.time()
    n_days = SF_YEARS * SF_DAYS_PER_YEAR
    r_m, rv_m = simulate_long_path(n_days, SF_STEPS_PER_DAY, SF_DAYS_PER_YEAR, QuinticParams(**SF_PARAMS),
                                   SF_XI0, SEED)
    t_sim = time.time() - t

    curves = {}
    for norm in ("product", "single"):
        curves[("spx", norm)] = zumbach_curves(df["r"].to_numpy(), df["rv"].to_numpy(), EXP8_MAX_LAG, norm)
        curves[("model", norm)] = zumbach_curves(r_m, RV_ANNUALIZATION * rv_m, EXP8_MAX_LAG, norm)
    t = time.time()
    z_q = seed_dispersion_z(n_days)
    t_seeds = time.time() - t

    spx, model = curves[("spx", EXP8_NORMALIZATION)], curves[("model", EXP8_NORMALIZATION)]
    alt = "single" if EXP8_NORMALIZATION == "product" else "product"
    table = pd.DataFrame({
        "lag": spx.lags,
        "spx_rho_plus": spx.rho_plus, "spx_rho_minus": spx.rho_minus, "spx_Z": spx.z,
        "model_rho_plus": model.rho_plus, "model_rho_minus": model.rho_minus, "model_Z": model.z,
        "model_Z_seeds_p05": z_q[0], "model_Z_seeds_median": z_q[1], "model_Z_seeds_p95": z_q[2],
        f"spx_Z_{alt}_norm": curves[("spx", alt)].z, f"model_Z_{alt}_norm": curves[("model", alt)].z,
    })
    table.to_csv(out / "exp8_zumbach.csv", index=False, float_format="%.6g")
    plot(spx, model, z_q, out / "exp8_zumbach.png")

    info = {
        "experiment": "exp_8 Zumbach effect (Section 4, Figure 9)",
        "spx_proxy": SPX_PROXY,
        "substitution": "S&P 500 index I:SPX not authorized in the data source; SPY ETF used as proxy",
        "requested_window": [EXP8_START, EXP8_END],
        "realized_first_date": str(df.index[0].date()),
        "realized_last_date": str(df.index[-1].date()),
        **data_info,
        "realized_variance": (f"{RV_ANNUALIZATION} x sum of squared 5-minute log returns of regular-session "
                              "bars 09:30-16:00 New York time (overnight return excluded)"),
        "daily_return": "log(close_t / close_{t-1}) of dividend-adjusted daily closes",
        "normalization": EXP8_NORMALIZATION,
        "normalization_note": ("product = sqrt(<(s-<s>)^2> <(r^2-<r^2>)^2>) (Pearson); single = "
                               "sqrt(<(s_t-<s>)^2 (r_{t-+tau}^2-<r^2>)^2>) as printed in the paper; "
                               f"Z for the '{alt}' form reported in columns *_{alt}_norm"),
        "Z31": {"spx": float(spx.z[-1]), "model": float(model.z[-1]),
                "model_seeds_p05_median_p95": [float(v) for v in z_q[:, -1]], "paper": EXP8_PAPER_Z31},
        "spx_Z31_sensitivity": z31_sensitivity(df),
        "model": {"params": SF_PARAMS, "xi0": SF_XI0, "years": SF_YEARS, "days_per_year": SF_DAYS_PER_YEAR,
                  "steps_per_day": SF_STEPS_PER_DAY, "n_days": n_days, "seed": SEED,
                  "seed_dispersion_seeds": [SEED + 1000, SEED + 999 + EXP8_N_SEEDS]},
        "runtime_seconds": {"simulation": round(t_sim, 2), "seed_dispersion": round(t_seeds, 2),
                            "total": round(time.time() - t0, 2)},
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
    }
    (out / "exp8_meta.json").write_text(json.dumps(info, indent=2, default=str))
    with pd.option_context("display.width", 250):
        print(table.round(4).to_string(index=False))
    keys = ("Z31", "spx_Z31_sensitivity", "runtime_seconds", "peak_rss_mb", "n_aligned_days")
    print(json.dumps({k: info[k] for k in keys}))


if __name__ == "__main__":
    main()
