# Results — Capturing Smile Dynamics with the Quintic Volatility Model: SPX, Skew-Stickiness Ratio and VIX

Eduardo Abi Jaber and Shaun (Xiaoyuan) Li (2025), arXiv:2503.14158, https://arxiv.org/abs/2503.14158. Authors' code: http://github.com/shaunlinz02/two_factor_quintic_ou

Verdict rule: "reproduced" if the value lies inside the range or confidence interval the paper reports, or else
within 10% of the paper's value with the same sign and the paper's qualitative result holds; "not reproduced" if the
sign is opposite, the gap exceeds 50%, or the qualitative result fails; otherwise "partially reproduced".

## Numerical Convergence of Optimal Quantization Cubature for VIX Option Pricing (Section 2.2, Figure 1)

Files: `exp1_quantization_convergence.csv`, `exp1_mc_benchmark.csv`, `exp1_quantization_convergence.png`.
Flat xi_0 = 0.03, Section 2.2 parameters, 20,000,000 Monte Carlo paths, quantizers with N in {100, 250, 500, 700,
900, 1100, 1300, 1450} points.

| T | MC 95% CI (ours) | MC CI (paper) | quantization, N=500 | N=1450 | verdict |
|---|---|---|---|---|---|
| 1W | 1.3770–1.3803 | 1.376–1.380 | 1.3794 | 1.3782 | reproduced |
| 1M | 1.5491–1.5536 | 1.550–1.554 | 1.5522 | 1.5519 | reproduced |
| 3M | 1.3956–1.4000 | 1.396–1.400 | 1.3967 | 1.3978 | reproduced |
| 6M | 1.1698–1.1737 | 1.170–1.178 | 1.1706 | 1.1710 | reproduced |

Every quantization estimate with N >= 500 lies inside the Monte Carlo 95% interval at all four maturities; at N = 100
three of four maturities and at N = 250 two of four fall outside, the convergence pattern of Figure 1.

## Joint Calibration of SPX ATM Implied Volatility, Skew, and SSR Term Structures (6 May 2024) vs. Two-Factor Bergomi Benchmark (Section 3.1, Figures 2–3)

Files: `exp2_term_structure.csv`, `exp2_fit_summary.csv`, `exp2_parameters.csv`, `exp2_meta.json`, `exp2_term_structure.png`.
Targets: the ATM implied volatility, ATM skew and 60-day empirical SSR term structures of 6 May 2024 printed in the tables
of Figures 2–3 (T = 0.1–3.0). The Quintic OU model (9 parameters, α5 = 1) is calibrated to all three term structures;
the two-factor Bergomi model to ATM implied volatility and skew (Figure 3 shows its fit to those two and its resulting SSR).
Monte Carlo: 40,000 antithetic paths in calibration, 200,000 in the final evaluation, Romano–Touzi conditioning with
control variate, SSR from Eq. (2.12) with common random numbers.

| T | market SSR | Quintic SSR (ours) | Quintic SSR (paper) | verdict | Bergomi SSR (ours) | Bergomi SSR (paper) | verdict |
|---|---|---|---|---|---|---|---|
| 0.1 | 1.28 | 1.292 | 1.28 | reproduced | 2.115 | 1.78 | partially reproduced (+19%) |
| 0.2 | 1.10 | 1.081 | 1.06 | reproduced | 2.204 | 2.12 | reproduced |
| 0.5 | 0.98 | 0.909 | 0.99 | reproduced (−8%) | 2.333 | 2.33 | reproduced |
| 0.75 | 0.88 | 0.874 | 0.94 | reproduced (−7%) | 2.383 | 2.35 | reproduced |
| 1.0 | 0.85 | 0.844 | 0.91 | reproduced (−7%) | 2.398 | 2.31 | reproduced |
| 1.5 | 0.80 | 0.782 | 0.82 | reproduced (−5%) | 2.385 | 2.28 | reproduced |
| 2.0 | 0.76 | 0.740 | 0.76 | reproduced | 2.340 | 2.23 | reproduced |
| 2.5 | 0.76 | 0.709 | 0.72 | reproduced | 2.286 | 2.14 | reproduced (+7%) |
| 3.0 | 0.74 | 0.679 | 0.68 | reproduced | 2.217 | 2.10 | reproduced (+6%) |

- Quintic ATM implied volatility: relative RMSE 0.05% — reproduced.
- Quintic ATM skew: relative RMSE 2.2% across T = 0.1–3.0 (0.406 → 0.167 vs market 0.42 → 0.16) — reproduced.
- Quintic SSR vs market: relative RMSE 4.5% (1.29 → 0.68 vs 1.28 → 0.74) — reproduced.
- Bergomi ATM implied volatility (relative RMSE 0.01%) and skew (relative RMSE 3.6%) — reproduced.
- Bergomi SSR far above the market at every maturity (2.12–2.40 vs 0.74–1.28): the paper's qualitative result holds — reproduced.
- Calibrated Quintic parameters (λx, λy, θ, ρ) = (40.0, 1.63, 0.722, −0.695), (α0..α4) = (0.0028, 0.0070, −0.0560,
  0.0342, 0.3197) vs paper (33.754, 2.027, 0.678, −0.588), (0.0025, 0.009, −0.0594, −0.0328, 0.3239): same shape of the
  polynomial except the sign of α3. With the paper's printed parameters and our refitted ξ0 the SSR is 1.34 → 0.70
  (column `quintic_paperparams_ssr`), also within 10% of the paper's model SSR at every maturity.

## Empirical SPX Skew-Stickiness Ratio (SSR) Time Series Estimation (2012–2022) (Section 3.2, Figure 5)

Files: `exp3_ssr_summary.csv`, `exp3_ssr_yearly.csv`, `exp3_ssr_timeseries.png`.

| tenor | filtered mean | 10%–90% | share in [0.9, 2.0] | verdict |
|---|---|---|---|---|
| 1m | 1.459 | 1.106–1.878 | 0.92 | reproduced |
| 3m | 1.421 | 1.177–1.683 | 0.99 | reproduced |
| 6m | 1.275 | 1.075–1.452 | 0.99 | reproduced |
| 1y | 1.112 | 0.798–1.413 | 0.80 | partially reproduced |

The paper's claim that the SSR mostly fluctuates in [0.9, 2.0] holds for 1m–6m; the 1y SSR drops below 0.9 in 2018
(yearly mean 0.889), consistent with the paper's dip around 2018 for the long tenors, but this puts 20% of the 1y
observations below the band.

## Joint Calibration of SPX and VIX Smiles Without SSR Penalization (23 October 2017) and Resulting SSR Evaluation (Section 3.2, Figures 4 and 7 left)

Files: `exp4_params.csv`, `exp4_fit.csv`, `exp4_ssr.csv`, `exp4_spx_smiles.png`, `exp4_vix_smiles.png`, `exp4_ssr.png`.

Paper values are read from the table of Figure 7 (left) at the maturities of its grid.

| T | SSR (ours) | SSR (paper) | verdict |
|---|---|---|---|
| 0.10 | 0.969 | 0.80 | partially reproduced (+21%) |
| 0.20 | 0.685 | 0.68 | reproduced |
| 0.30 | 0.567 | 0.56 | reproduced |
| 0.40 | 0.485 | 0.50 | reproduced |
| 0.50 | 0.431 | 0.48 | partially reproduced (−10%) |
| 0.75 | 0.351 | 0.42 | partially reproduced (−17%) |
| 1.00 | 0.307 | 0.38 | partially reproduced (−19%) |
| 1.50 | 0.258 | 0.36 | partially reproduced (−28%) |
| 2.00 | 0.231 | 0.34 | partially reproduced (−32%) |
| T→0 | 2.000 | 2.00 | reproduced |

Qualitative result (model SSR falls below the empirical band 0.9 for T >= 0.2 without SSR penalization): holds —
reproduced. Calibrated (λx, λy, θ, ρ) = (39.8, 0.637, 0.892, −0.702) and (α0, α1, α3) = (0.0001, 0.0033, 0.100) vs
paper (31.8, 0.659, 0.964, −0.765) and (0.0004, 0.0046, 0.0096). Fit quality (`exp4_fit.csv`): SPX smile implied-vol
RMSE 0.003–0.013 per maturity (the paper's Figure 4 shows fits inside the bid-ask spreads: partially reproduced);
VIX futures within 0.6 VIX points of the market (largest gap 0.57 at 9 days); VIX smile implied-vol RMSE
0.018–0.099 per maturity (the paper reports an accurate VIX smile fit: not reproduced for the short VIX maturities).
With the paper's printed parameters and a refitted ξ0 the SSR is 2.46 / 1.41 / 0.67 / 0.58 at T = 0.05 / 0.2 / 1 / 2.

## Simultaneous Joint Calibration of SPX, VIX Smiles, and SSR Term Structure With [0.9, 2.0] SSR Penalization (23 October 2017) (Section 3.3, Figures 6 and 7 right)

Files: `exp5_params.csv`, `exp5_fit.csv`, `exp5_ssr.csv`, `exp5_meta.json`, `exp5_spx_smiles.png`, `exp5_vix_smiles.png`, `exp5_ssr.png`.
Same data and objective as the previous experiment, with α2 and α4 released and the band penalty
max(0.9 − R, 0)² + max(R − 2.0, 0)² added at T ∈ {0.05, 0.1, 0.25, 0.5, 1, 1.5, 2}. Paper values are read from the
table of Figure 7 (right).

| T | SSR (ours) | SSR (paper) | verdict |
|---|---|---|---|
| 0.10 | 1.207 | 1.35 | partially reproduced (−11%) |
| 0.20 | 0.986 | 1.20 | partially reproduced (−18%) |
| 0.30 | 0.917 | 1.05 | partially reproduced (−13%) |
| 0.40 | 0.875 | 1.00 | partially reproduced (−13%) |
| 0.50 | 0.854 | 0.95 | partially reproduced (−10%) |
| 0.75 | 0.849 | 0.90 | reproduced (−6%) |
| 1.00 | 0.868 | 0.88 | reproduced |
| 1.50 | 0.901 | 0.88 | reproduced |
| 2.00 | 0.909 | 0.88 | reproduced |
| T→0 | 2.000 | 2.00 | reproduced |

- Qualitative result (SSR inside or right at [0.9, 2.0] up to 2 years, flat ≈ 0.9 beyond one year): the SSR stays in
  [0.85, 2.0] and is ≈ 0.9 for T ≥ 1, but dips to 0.85–0.87 for T = 0.4–1.0 — partially reproduced. Releasing α2, α4
  with the penalty lifts the long-end SSR from 0.23–0.31 (previous experiment) to 0.87–0.91, the paper's main finding.
- Fit (`exp5_fit.csv`): SPX smile implied-vol RMSE 0.0040–0.0103 per maturity — partially reproduced (the paper's Figure 6
  fits lie inside bid-ask spreads, which the daily bars do not provide); VIX futures within 0.4 VIX points of the market
  (largest gap 0.39 at 30 days); VIX smile implied-vol RMSE 0.020–0.110 per maturity — partially reproduced at the two
  longest VIX maturities (0.063, 0.020), not reproduced at the four shortest (0.089–0.110).
- Calibrated (λx, λy, θ, ρ) = (47.8, 0.565, 0.903, −0.677), (α0..α4) = (0.0000, 0.0022, 0.0043, 0.0400, 0.0494) vs paper
  (35.2, 0.623, 0.94, −0.769), (0.0004, 0.0038, 0.0004, 0.0085, 0.0005). With the paper's printed parameters and our
  refitted ξ0 (column `paper_params_ssr`) the SSR falls from 1.29 at T=0.1 to 0.47 at T=2, below the band beyond
  T=0.25, and the VIX smile RMSE is 0.13–0.25 (`exp5_fit.csv`): the printed parameters do not reproduce Figure 7 (right)
  with our ξ0 and data; the cause was not identified (ξ0 and the market data of the paper are not published).

## Identifiability and Smile-Dynamics Decoupling: Same SPX Smiles with Distinct SSR Term Structures (Appendix A, Figures 10–11)

Files: `exp6_params.csv`, `exp6_fit.csv`, `exp6_ssr.csv`, `exp6_meta.json`, `exp6_spx_smiles.png`, `exp6_ssr.png`, `exp6_polynomials.png`.
Four parameter sets are calibrated to the same 23 October 2017 SPX smiles (30, 157, 235 and 333 days), each with an SSR
target term structure read from Figure 11 (left) entering the loss at T ∈ {0.1, 0.3, 0.5, 0.75, 1.0} (the paper does not
state how its four sets were obtained).

| set | SSR T=0.1 ours / paper | SSR T=1.0 ours / paper | max rel. SSR gap over T=0.1–1.0 | verdict | smile IV RMSE per maturity |
|---|---|---|---|---|---|
| set_1 | 1.079 / 1.10 | 0.557 / 0.60 | 7.2% | reproduced | 0.0029–0.0077 |
| set_2 | 1.316 / 1.35 | 0.874 / 0.90 | 7.9% | reproduced | 0.0030–0.0079 |
| set_3 (U-shape, min 0.948 at T=0.3 vs paper 0.95) | 1.127 / 1.15 | 1.114 / 1.15 | 6.8% | reproduced | 0.0025–0.0064 |
| set_4 | 2.287 / 2.05 | 1.365 / 1.45 | 13.3% | partially reproduced | 0.0046–0.0080 |

- Same smiles: the largest implied-vol spread between the four sets is 0.0088 / 0.0044 / 0.0037 at 157 / 235 / 333 days,
  inside the paper's ~0.00–0.01, but 0.037 at 30 days — partially reproduced.
- Distinct SSR term structures and distinct polynomials p(z) (`exp6_polynomials.png`) from statistically equivalent
  smiles: holds — reproduced.

## Historical Stylized Facts Validation: Volatility Clustering, Skewness, Kurtosis, and Leverage Effect (2000–2017) (Section 4, Figure 8)

Files: `exp7_stylized_facts.csv`, `exp7_stylized_facts.png`.

| statistic | SPX (ours) | SPX (paper) | verdict | model (ours) | model (paper) | verdict |
|---|---|---|---|---|---|---|
| ACF of abs. returns, τ=5 | 0.349 | 0.33 | reproduced | 0.257 | 0.30 | partially reproduced |
| ACF of abs. returns, τ=250 | 0.042 | 0.05 | partially reproduced | 0.005 | 0.14 | not reproduced |
| skewness, τ=100 | −1.49 | −1.55 | reproduced | −0.75 | −2.05 | not reproduced |
| excess kurtosis, τ=1 | 10.66 | 8.6 | partially reproduced | 7.37 | 11.0 | partially reproduced |
| excess kurtosis, τ=250 | 1.30 | 1.7 | partially reproduced | 0.75 | 1.7 | not reproduced |
| leverage, τ=+1 | −0.118 | negative | reproduced | −0.108 | negative | reproduced |

Over 50 independent 20-year model paths the 5%–95% ranges are 0.19–0.33 (ACF τ=5), −0.01–0.13 (ACF τ=250),
−1.81 to −0.06 (skewness τ=100) and 5.5–26.7 (kurtosis τ=1): a single 20-year path is very noisy for these statistics.

## Empirical and Simulated Validation of the Zumbach Effect (2010–2017) (Section 4, Figure 9)

Files: `exp8_zumbach.csv`, `exp8_zumbach.png`.

| quantity | SPX (ours) | SPX (paper) | verdict | model (ours) | model (paper) | verdict |
|---|---|---|---|---|---|---|
| ρ̃(1) / ρ̃(−1) | 0.496 / 0.441 | 0.44–0.51 | reproduced | 0.523 / 0.453 | 0.44–0.51 | partially reproduced |
| ρ̃(31) / ρ̃(−31) | 0.137 / 0.130 | 0.13–0.15 | reproduced | 0.153 / 0.147 | 0.13–0.15 | partially reproduced |
| Z(31), Pearson normalization | −0.138 | 0.31 | not reproduced | 0.300 | 0.35 | partially reproduced |
| Z(31), single-bracket normalization | 0.336 | 0.31 | reproduced | 0.051 | 0.35 | not reproduced |

## Deviations from the paper

Data sources. The paper does not name its data vendor. Option chains (SPX and VIX options, 23 October 2017; SPX
options 2012–2022) come from Massive REST (`O:SPX…`, `O:VIX…` contracts, daily close of the last trade, volume > 0);
the paper uses bid/ask quotes, which are not available here, so the smiles are fitted to close prices (Black-76
implied vols on put-call-parity forwards). The VIX futures price is taken as the put-call-parity forward of each VIX
option expiry. Index bars `I:SPX` are not authorized in the data source, so the S&P 500 series of Section 4 (Figures 8–9)
is the SPY ETF from the QuantX Dataloader (dividend-adjusted): daily SPY bars for 2000–2017 came from the Yahoo Finance
backstop of the Dataloader (Massive starts SPY on 2003-09-10), while the 2010–2017 daily and 5-minute SPY bars of the
Zumbach study came from Massive. The paper's realized volatility source is not stated; ours is 252 × the sum of squared
5-minute regular-session log returns (overnight return excluded).

- Quantization cubature (Section 2.2): the quantizers are the published optimal quadratic quantizers of N(0, I_2)
  (Pagès and Printems, 2003, Optimal Quantization Web Site) with N in {100, 250, 500, 700, 900, 1100, 1300, 1450};
  the paper's sizes 128–1536 are not among the published sizes, so the grid of N differs. The quantized factors are
  moment-matched on the fourth moment as in the authors' code. VIX horizon Δ = 30/360 as in the authors' code.
- 6 May 2024 term structures (Section 3.1): the market ATM IV, skew and 60-day SSR targets are read from the paper's
  Figures 2–3 (the paper takes them from Bourgey, Delemotte and De Marco, 2024), not re-estimated from raw quotes.
  The loss weights, Monte Carlo sizes (40,000 calibration / 200,000 evaluation paths), bump size and ξ0 parametrization
  are not specified in the paper. The two-factor Bergomi benchmark (Bergomi 2005 form, ω, θ, k1, k2, ρ12, ρ_S1, ρ_S2)
  is calibrated by us to ATM implied volatility and skew; the paper does not print its parameters.
- Empirical SSR (Section 3.2, Figure 5): the Massive SPX option history starts in June 2014, so the realized sample is
  2014-06-02 to 2022-12-30 instead of 2012–2022. Close prices replace mid quotes; the daily ATM IV change is computed
  from the expiries quoted on both days; the 2-SD filter is applied to the SSR series against the previous 120 values
  (the paper does not specify where it is applied).
- Joint SPX–VIX calibrations (Sections 3.2–3.3, Appendix A): the loss is the sum of squared relative implied-vol errors
  (each maturity weighted equally) plus the VIX futures relative error and, in Section 3.3, the distance of the SSR to
  [0.9, 2.0] at T in {0.05, 0.1, 0.25, 0.5, 1, 1.5, 2}; ξ0 is calibrated jointly as a piecewise-flat effective-vol curve
  plus σ0. None of these choices is specified in the paper. Calibrations use 20,000 Monte Carlo paths and at most
  10 (Sections 3.2–3.3) or 6 (Appendix A) objective evaluations per outer step, evaluation uses 100,000 paths; the
  paper does not specify them. Our calibrated parameters differ from the printed ones; with the printed parameters
  and our ξ0 the smiles are fitted much worse (smile cost 6.37 vs 0.045 in Section 3.2, 2.38 vs 0.041 in Section 3.3),
  so the printed parameters could not be used directly with our data.
- Appendix A: the paper does not print the four parameter sets or how they were obtained; we obtain them by adding a
  target SSR curve (read from Figure 11 at T in {0.1, 0.3, 0.5, 0.75, 1.0}) to the SPX smile loss. The 340-day
  maturity is replaced by the closest listed expiry (333 days).
- Stylized facts and Zumbach effect (Section 4): g0 is taken constant with ξ0 = 0.025 (the paper does not state ξ0
  for the simulation), 252 days × 78 five-minute steps per day, no overnight gap, drift −σ²/2. The bootstrap is a
  moving-block bootstrap with block length max(τ, 1) (the paper does not state the scheme). The Zumbach correlation is
  reported with the Pearson normalization and with the single-bracket form printed in the paper.

## Not reproduced

- Accurate VIX smile fits of Figures 4 and 6 at the short VIX maturities (9–58 days): our implied-vol RMSE is
  0.079–0.110 there (`exp4_fit.csv`, `exp5_fit.csv`); the paper fits inside bid-ask spreads, which close prices
  do not provide; the cause was not identified.
- Figure 8 model statistics at long horizons (ACF of absolute returns at τ = 250, skewness at τ = 100, kurtosis at
  τ = 250): the single simulated 20-year path gives values far from the paper's; across 50 independent paths the
  5%–95% ranges are wide, and the cause was not identified.
- Figure 9 SPX Z(31) under the Pearson normalization (−0.14 vs 0.31) and model Z(31) under the single-bracket
  normalization (0.05 vs 0.35): the cause was not identified.
- 2012 – May 2014 of the empirical SSR series (Figure 5): SPX option data are not available from the data source
  before June 2014.
