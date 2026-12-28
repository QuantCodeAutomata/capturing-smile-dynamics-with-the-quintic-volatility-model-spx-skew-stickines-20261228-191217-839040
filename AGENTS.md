# AGENTS.md

Replication of Abi Jaber and Li (2025), "Capturing Smile Dynamics with the Quintic Volatility Model: SPX,
Skew-Stickiness Ratio and VIX" (arXiv:2503.14158): the two-factor Quintic OU volatility model, VIX pricing by
Gaussian quantization, SPX smiles and the model skew-stickiness ratio (SSR) by Monte Carlo, joint SPX/VIX/SSR
calibrations, and the empirical stylized facts of Section 4.

## Layout

- `src/` — flat library modules. `quintic.py` (model, g_0, VIX polynomial h_t, quantization pricing),
  `spx_mc.py` (exact OU simulation, Euler log-price, conditional Black-Scholes control variate, SSR bump),
  `black.py`, `bergomi.py`, `smile_data.py`, `term_structure_calibration.py`, `joint_calibration.py`,
  `joint_experiment.py`, `joint_report.py`, `ssr_empirical.py`, `stylized_facts.py`, and `config.py`.
- `data/data_loader.py` — the only place market data is loaded (QuantX Dataloader for OHLCV bars; Massive REST for
  option contracts, option bars and Treasury yields; quantization grids). Downloads are cached under
  `/tmp/quintic_cache`, outside the repository.
- `exp/` — one script per experiment (`exp1_quantization` ... `exp8_zumbach`), calling `src/` only.
- `tests/` — pytest suite; `tests/conftest.py` registers the `market_data` marker and the cached market slice.
- `results/` — aggregate tables (`.csv`, `.json`), static figures (`.png`) and `RESULTS.md`.

## Commands

    pip install -r requirements.txt
    cp .env.example .env                      # set DATALOADER_API_KEY and MASSIVE_API_KEY
    python -m pytest -m "not market_data"     # unit tests, no network
    python -m pytest                          # all tests, including market-data tests
    python -m exp.exp1_quantization           # likewise exp2_term_structure ... exp8_zumbach
    bash reproduce.sh                         # tests and every experiment

The paper does not specify the optimizer evaluation limits or Monte Carlo path counts of its calibrations; the values used
are in `src/config.py` and are the full configuration run by the commands above.

## Conventions

- All experiment parameters live in `src/config.py` as module-level constants with a source comment.
- Market data only through `data/data_loader.py`; never write a loader in `src/` or `exp/`.
- API keys only in an uncommitted `.env`; never in code, logs or results.
- Never commit raw or market-derived time series or `.html` files; `results/` holds aggregate metrics and
  `.png`/`.pdf` figures only.
- Unit tests use synthetic inputs; market-data tests are marked `market_data` and skip without the keys.
- Rerunning an experiment overwrites its files in `results/`; the numbers and verdicts in `results/RESULTS.md`
  are written by hand and must be checked against the new files and updated.
