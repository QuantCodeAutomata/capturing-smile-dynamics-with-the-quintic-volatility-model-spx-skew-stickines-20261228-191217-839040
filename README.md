# Capturing Smile Dynamics with the Quintic Volatility Model: SPX, Skew-Stickiness Ratio and VIX

Eduardo Abi Jaber (Ecole Polytechnique, CMAP) and Shaun (Xiaoyuan) Li (Morgan Stanley, Paris), 2025.
arXiv:2503.14158 — https://arxiv.org/abs/2503.14158
Authors' code: http://github.com/shaunlinz02/two_factor_quintic_ou

## What is implemented

The two-factor Quintic Ornstein-Uhlenbeck volatility model

    dS_t = S_t sigma_t (rho dW_t + sqrt(1-rho^2) dW_t^perp),  sigma_t = g_0(t) p(Z_t),
    p(z) = sum_{k=0}^5 alpha_k z^k,  Z_t = theta X_t + (1-theta) Y_t,
    X_t = int_0^t e^{-lambda_x (t-s)} dW_s,  Y_t = int_0^t e^{-lambda_y (t-s)} dW_s,

with g_0(t)^2 = xi_0(t) / E[p(Z_t)^2], the closed-form polynomial VIX_t^2 = h_t(X_t, Y_t) (Section 2.1),
VIX derivatives by 2D Gaussian optimal quantization (Section 2.2), SPX options by exact OU simulation with an
Euler log-price scheme and the conditional Black-Scholes (Romano-Touzi) control variate, and the model
skew-stickiness ratio by a bump of (X_0, Y_0) (Section 2.4, Eq. 2.12).

| experiment | paper | command |
|---|---|---|
| Numerical convergence of quantization cubature for VIX options | Section 2.2, Figure 1 | `python -m exp.exp1_quantization` |
| SPX ATM IV / skew / SSR term structure on 6 May 2024 vs two-factor Bergomi | Section 3.1, Figures 2–3 | `python -m exp.exp2_term_structure` |
| Empirical SPX SSR 2012–2022 | Section 3.2, Figure 5 | `python -m exp.exp3_empirical_ssr` |
| Joint SPX–VIX calibration, 23 Oct 2017, no SSR penalty | Section 3.2, Figures 4, 7 (left) | `python -m exp.exp4_joint_spx_vix` |
| Joint SPX–VIX–SSR calibration, 23 Oct 2017 | Section 3.3, Figures 6, 7 (right) | `python -m exp.exp5_joint_spx_vix_ssr` |
| Same smiles, different SSR term structures | Appendix A, Figures 10–11 | `python -m exp.exp6_same_smile_ssr` |
| Stylized facts 2000–2017 | Section 4, Figure 8 | `python -m exp.exp7_stylized_facts` |
| Zumbach effect 2010–2017 | Section 4, Figure 9 | `python -m exp.exp8_zumbach` |

Results, the paper comparison, deviations and non-reproduced items are in `results/RESULTS.md`.

## Layout

- `src/` — model (`quintic.py`), SPX Monte Carlo (`spx_mc.py`), Black/Black-Scholes (`black.py`), two-factor
  Bergomi (`bergomi.py`), market smiles and forward variance (`smile_data.py`), calibrations
  (`term_structure_calibration.py`, `joint_calibration.py`, `joint_experiment.py`, `joint_report.py`), empirical
  SSR (`ssr_empirical.py`), stylized facts and Zumbach statistics (`stylized_facts.py`), all parameters (`config.py`).
- `data/data_loader.py` — QuantX Dataloader (OHLCV bars), Massive REST (option contracts, option daily bars,
  Treasury yields) and the optimal quantization grids of Pagès and Printems (2003).
- `exp/` — one script per experiment; `tests/` — pytest suite; `results/` — aggregate tables and figures.

## Setup and usage

    pip install -r requirements.txt
    cp .env.example .env   # fill DATALOADER_API_KEY and MASSIVE_API_KEY
    python -m pytest -m "not market_data"   # unit tests
    python -m pytest                         # also the market-data tests (needs the keys)
    bash reproduce.sh                        # tests and all experiments

Experiments 3–8 load market data (SPX/VIX option daily bars from Massive, SPY daily and 5-minute bars from the
QuantX Dataloader); downloads are cached under `/tmp/quintic_cache`. Experiments 1 and 2 need only the
quantization grids and the paper's term-structure values. Approximate single-run times on 4 CPUs: exp1 1 min,
exp2 45 min, exp3 1 min cached (about 30 min first download), exp4 10–20 min, exp5 15–25 min, exp6 30–60 min,
exp7 and exp8 under 1 min.
