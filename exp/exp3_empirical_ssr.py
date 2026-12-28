"""exp_3: empirical SPX skew-stickiness ratio 2012-2022 (paper Section 3.2, Figure 5).

Daily constant-maturity (1m, 3m, 6m, 1y) ATM implied volatility and ATM skew are
built from daily close prices of monthly SPX options; the SSR is the trailing
120-day regression slope of ATM IV changes on log-returns divided by the ATM skew
slope, followed by a 2-standard-deviation outlier filter.

Outputs (aggregate only): results/exp3_ssr_summary.csv, results/exp3_ssr_yearly.csv,
results/exp3_ssr_timeseries.png, results/exp3_meta.json.
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from data.data_loader import DataloaderError, load_ohlcv, load_option_contracts  # noqa: E402
from src import config  # noqa: E402
from src.ssr_empirical import (constant_maturity, constant_maturity_changes,  # noqa: E402
                               expiry_day_smile, filter_outliers, fit_half_width, rolling_beta,
                               rolling_ssr, summarize, term_structure_screen)

# Parameters not specified in the paper (candidates for src/config.py).
EXP3_MONTHLY_REGEX = r"^O:SPX\d"  # monthly SPX root only (excludes weekly SPXW)
EXP3_MAX_MATURITY_DAYS = 430  # longest maturity used (calendar days, ~14 months), brackets the 1y tenor
EXP3_MIN_MATURITY_DAYS = 7  # shortest maturity used (calendar days)
EXP3_STRIKE_STEP = 50.0  # strike grid (index points) away from the money
EXP3_FINE_STRIKE_STEP = 25.0  # strike grid (index points) for |log(K/S)| <= EXP3_FINE_BAND
EXP3_FINE_BAND = 0.05  # log-moneyness half-width of the fine strike grid
EXP3_STRIKE_PAD = 0.02  # extra log-moneyness around the fit band (forward/spot carry, SPY proxy error)
EXP3_BLOCK_DAYS = 120  # calendar days per bar request block (short answers, bounded memory)
EXP3_PROBE_SIZE = 15  # near-the-money contracts probed before each block (skips blocks without bars)
EXP3_RETURN_MAX_T = 0.5  # expiries with T <= this (yr) give the median daily forward log-return
EXP3_MIN_OBS = 90  # valid daily pairs required in the 120-day regression window
EXP3_TS_ABS_TOL = 0.015  # term-structure screen: max |ATM IV - same-day reference| (vol units)
EXP3_TS_REL_TOL = 0.10  # term-structure screen: relative tolerance on the same-day reference
EXP3_RATE_LIMIT_RETRIES = 4  # block retries after an HTTP 429 answer
EXP3_RATE_LIMIT_WAIT = 90.0  # seconds to wait before a block retry
BATCH = 15  # tickers per Dataloader request (data_loader.BATCH_SIZE)


def contract_universe(start: str, end: str) -> pd.DataFrame:
    """Monthly SPX contracts on the strike grid with expiry in [start, end + max maturity]."""
    last = pd.Timestamp(end) + pd.Timedelta(days=EXP3_MAX_MATURITY_DAYS)
    frames = []
    for year in range(pd.Timestamp(start).year, last.year + 1):
        lo = max(pd.Timestamp(f"{year}-01-01"), pd.Timestamp(start))
        hi = min(pd.Timestamp(f"{year}-12-31"), last)
        c = load_option_contracts("SPX", lo.strftime("%Y-%m-%d"), hi.strftime("%Y-%m-%d"))
        c = c[c["ticker"].str.match(EXP3_MONTHLY_REGEX)]
        frames.append(c[np.isclose(c["strike_price"] % EXP3_FINE_STRIKE_STEP, 0)])
    return pd.concat(frames, ignore_index=True).drop_duplicates("ticker")


def blocks(start: pd.Timestamp, end: pd.Timestamp) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Consecutive calendar blocks of EXP3_BLOCK_DAYS covering [start, end]."""
    out, lo = [], start
    while lo <= end:
        hi = min(lo + pd.Timedelta(days=EXP3_BLOCK_DAYS - 1), end)
        out.append((lo, hi))
        lo = hi + pd.Timedelta(days=1)
    return out


def block_contracts(contracts: pd.DataFrame, spx: pd.Series, lo: pd.Timestamp,
                    hi: pd.Timestamp) -> pd.DataFrame:
    """Contracts needed in one block, ordered so that every request batch of
    BATCH tickers contains near-the-money contracts (a batch without any bar is
    slow to fail). Column ``score`` ranks the likelihood of trading (lower = more)."""
    level = spx.loc[lo:hi]
    if level.empty:
        return contracts.iloc[0:0].assign(score=[])
    exp_lo = lo + pd.Timedelta(days=EXP3_MIN_MATURITY_DAYS)
    exp_hi = hi + pd.Timedelta(days=EXP3_MAX_MATURITY_DAYS)
    c = contracts[contracts["expiration_date"].between(exp_lo, exp_hi)].copy()
    t_max = ((c["expiration_date"] - lo).dt.days.clip(upper=EXP3_MAX_MATURITY_DAYS) / 365.0).to_numpy()
    h = np.array([fit_half_width(t) for t in t_max]) + EXP3_STRIKE_PAD
    k = c["strike_price"].to_numpy(float)
    in_band = (k >= level.min() * np.exp(-h)) & (k <= level.max() * np.exp(h))
    k_mid = np.log(k / level.median())
    fine = np.abs(k_mid) <= EXP3_FINE_BAND
    on_grid = np.isclose(k % EXP3_STRIKE_STEP, 0) | fine
    c = c[in_band & on_grid].assign(score=np.abs(k_mid[in_band & on_grid]) / h[in_band & on_grid]
                                    + t_max[in_band & on_grid])
    c = c.sort_values("score", ignore_index=True)
    n_batches = max(1, int(np.ceil(len(c) / BATCH)))
    order = np.concatenate([np.arange(i, len(c), n_batches) for i in range(n_batches)])
    return c.iloc[order].reset_index(drop=True)


def load_block_bars(c: pd.DataFrame, lo: pd.Timestamp, hi: pd.Timestamp,
                    stats: dict) -> pd.DataFrame:
    """Close prices (volume > 0) of the block's contracts; a probe of the
    EXP3_PROBE_SIZE most likely traded contracts first skips blocks without bars."""
    dates = (lo.strftime("%Y-%m-%d"), hi.strftime("%Y-%m-%d"))
    probe = c.nsmallest(EXP3_PROBE_SIZE, "score")["ticker"].tolist()
    t0 = time.time()
    bars, meta = load_ohlcv(probe, *dates, allow_empty=True)
    stats["download_seconds"] += time.time() - t0
    stats["requested_contracts"] += len(probe)
    if bars.empty:
        stats["empty_blocks"].append(dates[0])
        return bars
    t0 = time.time()
    for attempt in range(EXP3_RATE_LIMIT_RETRIES + 1):
        try:
            bars, meta = load_ohlcv(c["ticker"].tolist(), *dates, allow_empty=True)
            break
        except DataloaderError as err:
            if "429" not in str(err) or attempt == EXP3_RATE_LIMIT_RETRIES:
                stats["failed_blocks"].append(f"{dates[0]}: {str(err)[:160]}")
                return bars.iloc[0:0]
            stats["rate_limit_waits"] += 1
            time.sleep(EXP3_RATE_LIMIT_WAIT)
    stats["download_seconds"] += time.time() - t0
    stats["requested_contracts"] += len(c)
    stats["failed_tickers"] += len(meta["failed"])
    stats["non_massive_source"].update(meta["non_massive_source"])
    bars = bars[(bars["volume"] > 0) & (bars["close"] > 0)]
    return bars[["date", "ticker", "close"]].drop_duplicates(["date", "ticker"])


def block_smiles(bars: pd.DataFrame, c: pd.DataFrame) -> pd.DataFrame:
    """Per (day, expiry): forward, discount factor, ATM IV and skew slope."""
    if bars.empty:
        return pd.DataFrame()
    bars = bars.merge(c[["ticker", "contract_type", "strike_price", "expiration_date"]], on="ticker")
    wide = bars.pivot_table(index=["date", "expiration_date", "strike_price"],
                            columns="contract_type", values="close", aggfunc="first")
    for col in ("call", "put"):
        if col not in wide:
            wide[col] = np.nan
    rows = []
    for (date, expiry), day in wide.groupby(level=["date", "expiration_date"]):
        maturity = (expiry - date).days / 365.0
        if maturity * 365 < EXP3_MIN_MATURITY_DAYS:
            continue
        strikes = day.index.get_level_values("strike_price").to_numpy(float)
        res = expiry_day_smile(strikes, day["call"].to_numpy(float), day["put"].to_numpy(float), maturity)
        rows.append({"date": date, "expiry": expiry, "maturity": maturity, **res})
    return pd.DataFrame(rows)


def daily_returns(smiles: pd.DataFrame, calendar: pd.DatetimeIndex) -> pd.Series:
    """Median over expiries (T <= EXP3_RETURN_MAX_T) of the daily log-change of
    the same expiry's parity forward between consecutive trading days."""
    pos = pd.Series(np.arange(len(calendar)), index=calendar)
    frames = []
    for _, g in smiles.dropna(subset=["forward"]).groupby("expiry"):
        g = g.sort_values("date")
        idx = pos.reindex(g["date"]).to_numpy()
        dlog = np.diff(np.log(g["forward"].to_numpy()))
        consecutive = np.diff(idx) == 1
        keep = consecutive & (g["maturity"].to_numpy()[1:] <= EXP3_RETURN_MAX_T)
        frames.append(pd.Series(dlog[keep], index=g["date"].to_numpy()[1:][keep]))
    allr = pd.concat(frames)
    return allr.groupby(level=0).median().reindex(calendar)


def constant_maturity_panel(smiles: pd.DataFrame, tenors: dict[str, float],
                            calendar: pd.DatetimeIndex) -> dict[str, pd.DataFrame]:
    """Per tenor: daily constant-maturity ATM IV and skew slope on the trading calendar."""
    out = {name: {} for name in tenors}
    for date, g in smiles.dropna(subset=["atm_iv", "skew_slope"]).groupby("date"):
        for name, tau in tenors.items():
            out[name][date] = constant_maturity(g["maturity"].to_numpy(), g["atm_iv"].to_numpy(),
                                                g["skew_slope"].to_numpy(), tau)
    return {name: pd.DataFrame.from_dict(d, orient="index", columns=["atm_iv", "skew_slope"])
            .reindex(calendar) for name, d in out.items()}


def screen_smiles(smiles: pd.DataFrame) -> pd.DataFrame:
    """Valid smiles that pass the same-day term-structure screen (not specified in the paper)."""
    valid = smiles.dropna(subset=["atm_iv", "skew_slope"])
    kept = [g[term_structure_screen(g["maturity"].to_numpy(), g["atm_iv"].to_numpy(),
                                    EXP3_TS_ABS_TOL, EXP3_TS_REL_TOL)]
            for _, g in valid.groupby("date")]
    return pd.concat(kept, ignore_index=True)


def ssr_by_tenor(panel: dict[str, pd.DataFrame], d_ivs: dict[str, pd.Series], d_logs: pd.Series,
                 window: int, n_sd: float) -> dict[str, dict[str, pd.Series]]:
    """Raw and outlier-filtered daily SSR per tenor (Section 3.2, Figure 5)."""
    out = {}
    for name, cm in panel.items():
        ssr = rolling_ssr(d_ivs[name], d_logs, cm["skew_slope"], window, EXP3_MIN_OBS).dropna()
        beta = rolling_beta(d_ivs[name], d_logs, window, EXP3_MIN_OBS)
        out[name] = {"raw": ssr, "filtered": filter_outliers(ssr, window, n_sd), "beta": beta}
    return out


def write_outputs(series: dict[str, dict[str, pd.Series]], panel: dict[str, pd.DataFrame],
                  meta: dict, results: Path) -> pd.DataFrame:
    """Aggregate tables, figure and metadata (no daily series on disk)."""
    rng = config.EXP3_SSR_RANGE
    rows, yearly = [], []
    for name, s in series.items():
        row = {"tenor": name, "tau_years": config.EXP3_TENORS[name],
               "first_day": str(s["raw"].index.min().date()) if len(s["raw"]) else "",
               "last_day": str(s["raw"].index.max().date()) if len(s["raw"]) else ""}
        row.update({f"filtered_{k}": v for k, v in summarize(s["filtered"], rng).items()})
        row.update({f"raw_{k}": v for k, v in summarize(s["raw"], rng).items()})
        row["mean_atm_iv"] = panel[name]["atm_iv"].mean()
        row["mean_atm_skew"] = -panel[name]["skew_slope"].mean()  # S = -dIV/dk
        row["mean_beta"] = s["beta"].mean()
        rows.append(row)
        for year in sorted(set(s["raw"].index.year)):
            f, r = s["filtered"], s["raw"]
            yearly.append({"tenor": name, "year": year,
                           "filtered_mean": f[f.index.year == year].mean(),
                           "filtered_n_days": int((f.index.year == year).sum()),
                           "raw_mean": r[r.index.year == year].mean(),
                           "raw_median": r[r.index.year == year].median(),
                           "raw_n_days": int((r.index.year == year).sum())})
    summary = pd.DataFrame(rows)
    results.mkdir(parents=True, exist_ok=True)
    summary.to_csv(results / "exp3_ssr_summary.csv", index=False, float_format="%.4f")
    pd.DataFrame(yearly).to_csv(results / "exp3_ssr_yearly.csv", index=False, float_format="%.4f")

    fig, ax = plt.subplots(figsize=(11, 5))
    for name, s in series.items():
        ax.plot(s["filtered"].index, s["filtered"].to_numpy(), lw=0.9, label=name)
    for level in rng:
        ax.axhline(level, color="k", ls="--", lw=0.7)
    ax.set_ylim(-0.5, 3.5)
    ax.set_xlabel("date")
    ax.set_ylabel("SSR")
    ax.set_title(f"Empirical SPX SSR ({config.EXP3_WINDOW}-day window, "
                 f"{config.EXP3_OUTLIER_SD:g}-SD filter) - cf. Figure 5")
    ax.legend()
    fig.tight_layout()
    fig.savefig(results / "exp3_ssr_timeseries.png", dpi=120)
    plt.close(fig)
    (results / "exp3_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return summary


def main() -> None:
    """Run exp_3: block downloads, per-expiry smiles, constant maturity, rolling SSR, outputs."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true", help="count contract requests only")
    parser.add_argument("--blocks", default="", help="smoke run on block indices 'i:j', no outputs")
    args = parser.parse_args()
    start, end = pd.Timestamp(config.EXP3_START), pd.Timestamp(config.EXP3_END)
    t_start = time.time()
    spy, spy_meta = load_ohlcv(["SPY"], config.EXP3_START,
                               (end + pd.Timedelta(days=31)).strftime("%Y-%m-%d"),
                               adjust_dividends=False)
    # SPY x 10 approximates the SPX level; used only to choose the strike band.
    spx = (spy.set_index("date")["close"] * 10.0).sort_index()
    calendar = pd.DatetimeIndex(spx.loc[start:end].index)
    contracts = contract_universe(config.EXP3_START, config.EXP3_END)
    all_blocks = blocks(start, end)
    if args.blocks:
        i, j = (int(x) for x in args.blocks.split(":"))
        all_blocks = all_blocks[i:j]
    if args.dry_run:
        counts = [len(block_contracts(contracts, spx, lo, hi)) for lo, hi in all_blocks]
        print(f"blocks={len(all_blocks)} contract requests={sum(counts)} per block={counts}")
        return
    stats = {"download_seconds": 0.0, "requested_contracts": 0, "failed_tickers": 0,
             "failed_blocks": [], "empty_blocks": [], "rate_limit_waits": 0,
             "non_massive_source": dict(spy_meta["non_massive_source"])}
    smiles = []
    for b, (lo, hi) in enumerate(all_blocks):
        c = block_contracts(contracts, spx, lo, hi)
        bars = load_block_bars(c, lo, hi, stats) if len(c) else pd.DataFrame()
        sm = block_smiles(bars, c)
        if not sm.empty:
            smiles.append(sm)
        print(f"[{b + 1}/{len(all_blocks)}] {lo.date()} contracts={len(c)} bars={len(bars)} "
              f"smiles={len(sm)} dl={stats['download_seconds']:.0f}s "
              f"elapsed={time.time() - t_start:.0f}s "
              f"rss={resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f}MiB", flush=True)
    smiles = pd.concat(smiles, ignore_index=True)
    if args.blocks:
        print(smiles.groupby(pd.cut(smiles["maturity"], [0, 0.1, 0.3, 0.6, 0.9, 1.3]), observed=True)
              [["atm_iv", "skew_slope", "discount", "n_points"]].describe().T.to_string())
        return
    d_logs = daily_returns(smiles, calendar)
    clean = screen_smiles(smiles)
    panel = constant_maturity_panel(clean, config.EXP3_TENORS, calendar)
    d_ivs = {name: constant_maturity_changes(clean, tau, calendar)
             for name, tau in config.EXP3_TENORS.items()}
    series = ssr_by_tenor(panel, d_ivs, d_logs, config.EXP3_WINDOW, config.EXP3_OUTLIER_SD)
    valid = smiles.dropna(subset=["atm_iv"])
    meta = {
        "sample_requested": [config.EXP3_START, config.EXP3_END],
        "realized_smile_dates": [str(valid["date"].min().date()), str(valid["date"].max().date())],
        "realized_return_dates": [str(d_logs.dropna().index.min().date()),
                                  str(d_logs.dropna().index.max().date())],
        "n_blocks": len(all_blocks),
        "empty_blocks_start": stats["empty_blocks"],
        "failed_blocks": stats["failed_blocks"],
        "rate_limit_waits": stats["rate_limit_waits"],
        "n_expiries_with_data": int(valid["expiry"].nunique()),
        "n_contracts_in_universe": int(len(contracts)),
        "n_contract_requests": stats["requested_contracts"],
        "n_failed_tickers": stats["failed_tickers"],
        "non_massive_source": stats["non_massive_source"],
        "download_seconds_this_run": round(stats["download_seconds"], 1),
        "download_cache": "bars cached under /tmp/quintic_cache; a cached re-run downloads nothing",
        "total_seconds": round(time.time() - t_start, 1),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "n_expiry_days_with_atm_iv": int(len(valid)),
        "n_expiry_days_after_term_structure_screen": int(len(clean)),
        "d_iv": ("daily change of the constant-maturity ATM IV computed on both days from the "
                 "expiries listed on both days (not specified in the paper)"),
        "outlier_filter": (f"applied to the daily SSR series: drop points outside mean +/- "
                           f"{config.EXP3_OUTLIER_SD} SD of the previous {config.EXP3_WINDOW} "
                           f"SSR values (not specified in the paper)"),
        "skew_convention": "R = beta / (dIV/dk) = -beta / S with S = -dIV/dk at k = log(K/F) = 0",
        "returns": "median over expiries (T <= 0.5y) of daily log-change of the parity forward",
        "prices": "daily close (last trade) with volume > 0; no bid/ask available",
        "parameters": {k: v for k, v in globals().items() if k.startswith("EXP3_")},
    }
    summary = write_outputs(series, panel, meta, Path(config.RESULTS_DIR))
    print(summary.to_string())
    print(json.dumps({k: meta[k] for k in ("realized_smile_dates", "download_seconds_this_run",
                                           "total_seconds", "peak_rss_mib")}))


if __name__ == "__main__":
    main()
