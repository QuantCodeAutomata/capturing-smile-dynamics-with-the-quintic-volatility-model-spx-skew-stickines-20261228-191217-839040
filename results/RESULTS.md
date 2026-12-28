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

Files: `exp2_term_structure.csv`, `exp2_fit_summary.csv`, `exp2_parameters.csv`, `exp2_term_structure.png`.

| T | market SSR | Quintic SSR (ours) | Quintic SSR (paper) | Bergomi SSR (ours) | Bergomi SSR (paper) |
|---|---|---|---|---|---|
| 0.1 | 1.28 | 1.292 | 1.28 | 1.741 | 1.78 |
| 0.2 | 1.10 | 1.081 | 1.06 | 1.513 | 2.12 |
| 0.5 | 0.98 | 0.909 | 0.99 | 1.223 | 2.33 |
| 1.0 | 0.85 | 0.844 | 0.91 | 1.009 | 2.31 |
| 2.0 | 0.76 | 0.740 | 0.76 | 0.856 | 2.23 |
| 3.0 | 0.74 | 0.679 | 0.68 | 0.786 | 2.10 |

- Quintic ATM IV: fitted exactly (relative RMSE 0.000) — reproduced.
- Quintic ATM skew: relative RMSE 2.2% across T = 0.1–3.0 — reproduced.
- Quintic SSR: every maturity within 10% of the paper's model SSR (largest gap −8% at T = 0.5) — reproduced.
- Bergomi SSR higher than market at every maturity: holds (1.74 → 0.79 vs market 1.28 → 0.74), but the level is
  far below the paper's 1.78–2.35 for T >= 0.2 (−29% at 0.2, −66% at 2.0) — not reproduced.
- Bergomi ATM skew: relative RMSE 52% in this fit, while the paper's Bergomi matches the skew — not reproduced.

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

Files: `exp5_params.csv`, `exp5_fit.csv`, `exp5_ssr.csv`, `exp5_spx_smiles.png`, `exp5_vix_smiles.png`, `exp5_ssr.png`.

| T | SSR (ours) | SSR (paper) | verdict |
|---|---|---|---|
| 0.05 | 1.063 | 1.98 | partially reproduced |
| 0.20 | 0.799 | 1.41 | partially reproduced |
| 0.50 | 0.682 | 0.98 | partially reproduced |
| 1.00 | 0.690 | 0.89 | partially reproduced |
| 2.00 | 0.708 | 0.89 | partially reproduced |

Qualitative result (SSR kept inside [0.9, 2.0] up to 2 years): does not hold — not reproduced.

## Identifiability and Smile-Dynamics Decoupling: Same SPX Smiles with Distinct SSR Term Structures (Appendix A, Figures 10–11)

Run pending.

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

- To be completed with the final runs.

## Not reproduced

- To be completed with the final runs.
