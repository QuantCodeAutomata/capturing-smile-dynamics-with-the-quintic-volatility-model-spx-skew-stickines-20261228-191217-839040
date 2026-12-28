"""Market data and numerical tables for the experiments.

* OHLCV bars (stocks, ETFs and option contracts) from the QuantX Dataloader REST API.
* Option contract reference data from the Massive REST API.
* 2D standard-Gaussian optimal quadratic quantization grids (Pages and Printems, 2003)
  from the Optimal Quantization Web Site.

Downloads are cached outside the repository (under /tmp).
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv

API_ROOT = "https://quantx-api.limex.pro/apis/dataloader"
MASSIVE_ROOT = "https://api.massive.com"
QUANTIZATION_URL = ("http://www.quantize.maths-fi.com/sites/default/files/"
                    "quantization_grids/mult_dimensional_grids.zip")
FIELDS = ("open", "high", "low", "close", "volume")
BATCH_SIZE = 15  # tickers per request; batches are split by ticker, never by date
MAX_PARALLEL = 4  # concurrent requests
RETRY_STATUSES = {429, 500, 502, 503, 504}
CACHE_DIR = Path(os.environ.get("QUINTIC_CACHE_DIR", "/tmp/quintic_cache"))


class DataloaderError(RuntimeError):
    """A failed Dataloader request or a load in which no ticker succeeded."""


def _headers() -> dict[str, str]:
    load_dotenv()
    dataloader_key = os.environ.get("DATALOADER_API_KEY")
    massive_key = os.environ.get("MASSIVE_API_KEY")
    if not dataloader_key or not massive_key:
        raise DataloaderError("DATALOADER_API_KEY and MASSIVE_API_KEY must be set")
    return {
        "Authorization": f"Bearer {dataloader_key}",
        "X-Massive-Api-Key": massive_key,
    }


def _request(method: str, route: str, body: dict | None = None) -> dict:
    headers = _headers()
    if route != "/fetch-ohlcvs":
        del headers["X-Massive-Api-Key"]  # the Massive key goes to fetch-ohlcvs only
    for attempt in range(4):
        # Market data: QuantX Dataloader — https://quantx.limex.pro/
        #
        # Price history in this project is loaded through the QuantX Dataloader, a
        # research-ready market-data service available through a REST API and as an
        # MCP server for AI agents. It is built on market data from Massive
        # (https://massive.com/) and prepares every stock history for backtesting:
        #   - prices adjusted for dividends, ready for total-return research;
        #   - one continuous history when a company changes its ticker;
        #   - clean separation when a ticker has belonged to different companies;
        #   - careful corporate-action handling and fine-grained data polishing.
        #
        # Get your DATALOADER_API_KEY at https://quantx.limex.pro/ and your
        # MASSIVE_API_KEY at https://massive.com/.
        response = requests.request(
            method, API_ROOT + route, json=body, headers=headers, timeout=900
        )
        if response.status_code not in RETRY_STATUSES or attempt == 3:
            break
        time.sleep(float(response.headers.get("Retry-After") or 5 * 2**attempt))
    if response.status_code != 200:
        try:
            error = response.json()
        except ValueError:
            error = {"error": response.text[:200]}
        raise DataloaderError(
            f"{route}: HTTP {response.status_code} {error.get('code', '')}: "
            f"{error.get('error', '')} {error.get('details', '')}"
        )
    return response.json()


def _bars_of(answer: dict, request: dict, batch: int) -> pd.DataFrame:
    """The wide table of one answer: inline rows, or one CSV export when stored."""
    result = answer["result"]
    if not result.get("data_stored"):
        return pd.DataFrame(result["ohlcv_df"]["rows"])
    export = _request("POST", "/save-dataframe", {
        "result_id": result["result_id"],
        "ticker": f"batch{batch}",  # a file label: the export holds every ticker
        "dataset_name": "ohlcv",
        "timeframe": request["timeframe"],
        "start_date": request["start_date"],
        "end_date": request["end_date"],
        "file_format": "csv",
        "data_kind": "ohlcv",
    })
    link = _request("GET", f"/artifacts/{export['result']['artifact_id']}/download")
    # A signed link: plain GET without credentials; never log or store it.
    csv = requests.get(link["result"]["url"], timeout=600)
    csv.raise_for_status()
    return pd.read_csv(io.BytesIO(csv.content))


def _tidy(wide: pd.DataFrame, details: list[dict]) -> pd.DataFrame:
    """Wide columns (one ticker: open..; several: AAPL_open..; stored CSV export:
    aapl_open.. by alias) to rows of timestamp, date, ticker, open..volume."""
    stamps = pd.to_datetime(wide["timestamp"], utc=True)
    frames = []
    for detail in details:
        if detail.get("error"):
            continue
        ticker, alias = detail["ticker"], detail.get("alias") or ""
        columns = {}
        for field in FIELDS:
            for name in (f"{ticker}_{field}", f"{alias}_{field}",
                         f"{alias.lower()}_{field}", field):
                if name in wide.columns:
                    columns[name] = field
                    break
            else:
                raise DataloaderError(f"{ticker}: no {field} column in the answer")
        bars = wide[list(columns)].rename(columns=columns)
        bars.insert(0, "ticker", ticker)
        bars.insert(0, "timestamp", stamps)
        frames.append(bars.dropna(subset=["close"]))  # an absent bar is not a zero bar
    bars = pd.concat(frames, ignore_index=True)
    # Daily bars are stamped at midnight New York time, stored in UTC.
    local = bars["timestamp"].dt.tz_convert("America/New_York")
    bars.insert(1, "date", local.dt.normalize().dt.tz_localize(None))
    return bars.sort_values(["ticker", "timestamp"], ignore_index=True)


def _load_batch(request: dict, batch: int) -> tuple[pd.DataFrame, list[dict], dict]:
    answer = _request("POST", "/fetch-ohlcvs", request)
    details = answer["result"].get("ticker_details") or []
    loaded = [d for d in details if not d.get("error")]
    wide = _bars_of(answer, request, batch) if loaded else pd.DataFrame()
    bars = _tidy(wide, details) if loaded else pd.DataFrame()
    notes = {
        "result_id": answer["result"].get("result_id") or answer.get("result_id"),
        "normalization_warnings": answer.get("normalization_warnings"),
    }
    return bars, details, notes


def load_ohlcv(
    tickers: list[str],
    start_date: str,
    end_date: str,
    timeframe: str = "1d",
    *,
    adjust_dividends: bool = True,
    identity_date: str | None = None,
    yahoo_backstop: bool = True,
    use_cache: bool = True,
    allow_empty: bool = False,
) -> tuple[pd.DataFrame, dict]:
    """Bars for ``tickers`` over the full inclusive window, and load metadata.

    Returns rows of timestamp (UTC), date, ticker, open, high, low, close,
    volume, sorted by ticker and time, plus metadata with every ticker's
    ``ticker_details`` entry, ``failed``, ``warnings`` and ``non_massive_source``.
    The load fails when no ticker loads unless ``allow_empty`` (used for option
    contracts that may not have traded in the window).
    """
    request = {
        "timeframe": timeframe,
        "start_date": start_date,
        "end_date": end_date,
        "source": "massive",
        "adjust_dividends": adjust_dividends,
        "yahoo_backstop": yahoo_backstop,
    }
    if identity_date:
        request["identity_date"] = identity_date
    tickers = list(dict.fromkeys(tickers))
    key = hashlib.sha256(
        json.dumps({**request, "tickers": sorted(tickers)}, sort_keys=True).encode()
    ).hexdigest()[:16]
    bars_path, meta_path = CACHE_DIR / f"{key}.csv.gz", CACHE_DIR / f"{key}.json"
    if use_cache and meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if bars_path.exists():
            bars = pd.read_csv(bars_path, parse_dates=["date"])
            bars["timestamp"] = pd.to_datetime(bars["timestamp"], utc=True)
        else:
            bars = pd.DataFrame(columns=["timestamp", "date", "ticker", *FIELDS])
        return bars, meta

    batches = [tickers[i:i + BATCH_SIZE] for i in range(0, len(tickers), BATCH_SIZE)]

    def run(item: tuple[int, list[str]]) -> tuple[pd.DataFrame, list[dict], dict]:
        try:
            return _load_batch({**request, "tickers": item[1]}, item[0])
        except DataloaderError as err:
            # A batch in which no ticker has bars is reported as an HTTP error.
            if allow_empty and ("502" in str(err) or "404" in str(err)):
                return pd.DataFrame(), [{"ticker": t, "error": {"message": str(err)}}
                                        for t in item[1]], {}
            raise

    with ThreadPoolExecutor(MAX_PARALLEL) as pool:
        results = list(pool.map(run, enumerate(batches)))
    frames = [bars for bars, _, _ in results if not bars.empty]
    details = [detail for _, batch_details, _ in results for detail in batch_details]
    failed = {d["ticker"]: (d["error"] or {}).get("message") for d in details if d.get("error")}
    if not frames and not allow_empty:
        raise DataloaderError(f"No ticker loaded: {failed}")
    bars = (pd.concat(frames, ignore_index=True) if frames
            else pd.DataFrame(columns=["timestamp", "date", "ticker", *FIELDS]))
    meta = {
        "request": request,
        "ticker_details": details,
        "failed": failed,
        "warnings": {d["ticker"]: d["warnings"] for d in details if d.get("warnings")},
        "non_massive_source": {
            d["ticker"]: d["data_source"]
            for d in details
            if d.get("data_source") not in (None, "massive")
        },
        "batches": [notes for _, _, notes in results],
    }
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    if frames:
        bars.to_csv(bars_path, index=False)
    meta_path.write_text(json.dumps(meta, indent=2, default=str))
    return bars, meta


def _massive_get_all(path: str, params: dict) -> list[dict]:
    """All pages of a Massive REST list endpoint (follows next_url)."""
    load_dotenv()
    key = os.environ.get("MASSIVE_API_KEY")
    if not key:
        raise DataloaderError("MASSIVE_API_KEY must be set")
    headers = {"Authorization": f"Bearer {key}"}
    url, query, seen, rows = MASSIVE_ROOT + path, dict(params), set(), []
    while url and url not in seen:
        seen.add(url)
        for attempt in range(4):
            resp = requests.get(url, params=query, headers=headers, timeout=120)
            if resp.status_code not in RETRY_STATUSES or attempt == 3:
                break
            time.sleep(float(resp.headers.get("Retry-After") or 2 * 2**attempt))
        if resp.status_code != 200:
            raise DataloaderError(f"{path}: HTTP {resp.status_code} {resp.text[:200]}")
        body = resp.json()
        rows.extend(body.get("results") or [])
        url, query = body.get("next_url"), None
    return rows


def load_option_contracts(underlying: str, expiration_gte: str, expiration_lte: str,
                          use_cache: bool = True) -> pd.DataFrame:
    """Option contracts (expired included) on ``underlying`` from Massive
    ``GET /v3/reference/options/contracts``.

    Returns columns ticker, contract_type, expiration_date, strike_price,
    exercise_style, underlying_ticker.
    """
    params = {"underlying_ticker": underlying, "expiration_date.gte": expiration_gte,
              "expiration_date.lte": expiration_lte, "expired": "true", "limit": 1000}
    key = hashlib.sha256(json.dumps(params, sort_keys=True).encode()).hexdigest()[:16]
    path = CACHE_DIR / f"contracts_{key}.csv"
    if use_cache and path.exists():
        return pd.read_csv(path, parse_dates=["expiration_date"])
    rows = _massive_get_all("/v3/reference/options/contracts", params)
    # Contracts still listed are returned by the same query with expired=false.
    rows += _massive_get_all("/v3/reference/options/contracts", {**params, "expired": "false"})
    cols = ["ticker", "contract_type", "expiration_date", "strike_price",
            "exercise_style", "underlying_ticker"]
    frame = pd.DataFrame(rows)
    if frame.empty:
        raise DataloaderError(f"no {underlying} option contracts in "
                              f"[{expiration_gte}, {expiration_lte}]")
    frame = frame[cols].drop_duplicates("ticker")
    frame["expiration_date"] = pd.to_datetime(frame["expiration_date"])
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False)
    return frame


def load_option_day(contracts: pd.DataFrame, date: str, window_start: str,
                    window_end: str) -> pd.DataFrame:
    """Daily bars of option contracts on ``date`` (Dataloader ``fetch-ohlcvs`` on
    ``O:`` symbols). The request spans [window_start, window_end] around ``date``
    and the bar of ``date`` is kept. Returns contract rows merged with their bar."""
    bars, _ = load_ohlcv(list(contracts["ticker"]), window_start, window_end, "1d",
                         allow_empty=True)
    if bars.empty:
        return contracts.iloc[0:0].assign(**{f: [] for f in FIELDS})
    day = bars[bars["date"] == pd.Timestamp(date)]
    return contracts.merge(day[["ticker", *FIELDS]], on="ticker", how="inner")


def load_quantization_grid(n_points: int) -> tuple[np.ndarray, np.ndarray]:
    """Optimal quadratic quantizer of N(0, I_2) with ``n_points`` points
    (Pages and Printems, 2003), from the Optimal Quantization Web Site.

    Returns (points of shape (N, 2), weights of shape (N,)). Each file row is
    ``weight x1 x2 ...``; the last row holds summary statistics and is dropped.
    """
    grid_dir = CACHE_DIR / "quantization"
    path = grid_dir / f"{n_points}_2_nopti"
    if not path.exists():
        resp = requests.get(QUANTIZATION_URL, timeout=600)
        resp.raise_for_status()
        grid_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(resp.content)) as archive:
            for name in archive.namelist():
                if name.endswith("_2_nopti"):
                    (grid_dir / Path(name).name).write_bytes(archive.read(name))
        if not path.exists():
            raise DataloaderError(f"no 2D quantization grid with {n_points} points")
    table = np.loadtxt(path)[:-1]
    if table.shape != (n_points, table.shape[1]) or table.shape[1] < 3:
        raise DataloaderError(f"unexpected grid shape {table.shape} for N={n_points}")
    weights, points = table[:, 0], table[:, 1:3]
    if abs(weights.sum() - 1.0) > 1e-6:
        raise DataloaderError(f"grid weights sum to {weights.sum()}")
    return points, weights


def load_option_snapshot(underlying: str, expiries: list[str], date: str, window_start: str,
                         window_end: str, strike_min: float, strike_max: float,
                         monthly_root: str | None = None) -> pd.DataFrame:
    """Daily bars on ``date`` of every listed option on ``underlying`` with the given
    expiries and strikes in [strike_min, strike_max].

    An expiry listed under both the AM-settled monthly root (``monthly_root``, e.g.
    ``SPX``) and the PM-settled weekly root keeps only the monthly contracts.
    Returns contract rows (with a ``root`` column) merged with their bar.
    """
    expiries_ts = pd.to_datetime(list(expiries))
    contracts = load_option_contracts(underlying, min(expiries), max(expiries))
    contracts = contracts[contracts["expiration_date"].isin(expiries_ts)
                          & contracts["strike_price"].between(strike_min, strike_max)].copy()
    contracts["root"] = contracts["ticker"].str.extract(r"^O:([A-Z]+)\d", expand=False)
    if monthly_root is not None:
        has_monthly = contracts.groupby("expiration_date")["root"].transform(
            lambda r: (r == monthly_root).any())
        contracts = contracts[~has_monthly | (contracts["root"] == monthly_root)]
    if contracts.empty:
        raise DataloaderError(f"no {underlying} contracts for {expiries}")
    frames = [load_option_day(group, date, window_start, window_end)
              for _, group in contracts.groupby("expiration_date")]
    snapshot = pd.concat(frames, ignore_index=True)
    if snapshot.empty:
        raise DataloaderError(f"no {underlying} option bars on {date}")
    return snapshot



def load_treasury_curve(date: str) -> tuple[np.ndarray, np.ndarray]:
    """US Treasury par yields on `date` from Massive ``/fed/v1/treasury-yields``.

    Returns (maturities in years, yields as decimals), sorted by maturity.
    """
    rows = _massive_get_all("/fed/v1/treasury-yields", {"date": date})
    if not rows:
        raise ValueError(f"no treasury yields on {date}")
    tenors = {"yield_1_month": 1 / 12, "yield_3_month": 0.25, "yield_6_month": 0.5,
              "yield_1_year": 1.0, "yield_2_year": 2.0, "yield_3_year": 3.0,
              "yield_5_year": 5.0}
    row = rows[0]
    pts = sorted((t, row[f] / 100.0) for f, t in tenors.items() if row.get(f) is not None)
    if len(pts) < 2:
        raise ValueError(f"treasury curve on {date} has fewer than two tenors: {row}")
    mats, ylds = (np.array(v, float) for v in zip(*pts))
    return mats, ylds
