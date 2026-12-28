"""Experiment parameters (module-level constants), grouped by experiment.

Each constant states its meaning, unit and source.
"""

# ---------------------------------------------------------------------------
# Common
# ---------------------------------------------------------------------------
VIX_DELTA_DAYS = 30  # VIX horizon Delta in calendar days; paper Section 2.1
DAYS_PER_YEAR_VIX = 360.0  # day count of Delta = 30/360; paper Section 2.1 gives Delta = 30 days, the day count is the authors' code (`delt = 30/360`)
RESULTS_DIR = "results"  # output directory for aggregate tables and figures
SEED = 2024  # random seed of all Monte Carlo runs; not specified in the paper
SPX_STEPS_PER_YEAR = 252  # Euler steps per year in SPX Monte Carlo; authors' code (spx_pricing_mc callers)
SPX_MIN_STEPS = 100  # minimum Euler steps per maturity; authors' code (demo.ipynb)
SSR_EPS = 1e-4  # bump size epsilon of the SSR finite difference (Eq. 2.12); authors' code `spx_ssr_mc`
SKEW_H = 1e-4  # log-moneyness step of the ATM skew central difference; authors' code `spx_ssr_mc`

# ---------------------------------------------------------------------------
# exp_1: quantization cubature vs Monte Carlo for VIX ATM implied vol (Section 2.2, Figure 1)
# ---------------------------------------------------------------------------
EXP1_ALPHA = (0.0025, 0.009, -0.0594, -0.0328, 0.3239, 1.0)  # (alpha_0..alpha_5); Section 2.2
EXP1_LAMBDA_X = 33.754  # mean reversion of X (1/yr); Section 2.2
EXP1_LAMBDA_Y = 2.027  # mean reversion of Y (1/yr); Section 2.2
EXP1_THETA = 0.678  # weight of X in Z; Section 2.2
EXP1_RHO = -0.588  # spot-vol correlation; Section 2.2 (not used by VIX pricing)
EXP1_XI0 = 0.03  # flat forward variance xi_0(t) (annualized variance); Section 2.2
EXP1_MATURITIES = {"1W": 1 / 52, "1M": 1 / 12, "3M": 3 / 12, "6M": 6 / 12}  # VIX maturities (yr); Figure 1
EXP1_N_GRID = (100, 250, 500, 700, 900, 1100, 1300, 1450)  # quantizer sizes N; Figure 1 x-axis
EXP1_MC_PATHS = 20_000_000  # Monte Carlo sample size; Section 2.2
EXP1_MC_CHUNK = 2_000_000  # Monte Carlo samples per chunk (memory bound); not specified in the paper
EXP1_N_QUAD = 101  # Gauss-Legendre nodes for int_t^{t+Delta} ds; authors' code `compute_quadrature`

# ---------------------------------------------------------------------------
# exp_2: SPX ATM IV / skew / SSR term structure on 6 May 2024 (Section 3.1, Figures 2-3)
# ---------------------------------------------------------------------------
EXP2_T = (0.1, 0.2, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0)  # calibration maturities (yr); Figures 2-3 (T>0)
EXP2_ATM_IV = (0.118, 0.124, 0.133, 0.140, 0.146, 0.154, 0.160, 0.163, 0.168)  # market ATM IV; Figure 2
EXP2_ATM_IV_T0 = 0.098  # market ATM IV at T -> 0 (spot vol sigma_0); Figure 2
EXP2_SKEW = (0.42, 0.33, 0.29, 0.27, 0.26, 0.23, 0.20, 0.18, 0.16)  # market ATM skew -dIV/dk; Figure 2
EXP2_SSR = (1.28, 1.10, 0.98, 0.88, 0.85, 0.80, 0.76, 0.76, 0.74)  # market SSR (60-day window); Figure 3
EXP2_PAPER_MODEL_SSR = (1.28, 1.06, 0.99, 0.94, 0.91, 0.82, 0.76, 0.72, 0.68)  # paper's Quintic SSR; Figure 3
EXP2_PAPER_BERGOMI_SSR = (1.78, 2.12, 2.33, 2.35, 2.31, 2.28, 2.23, 2.14, 2.10)  # paper's Bergomi SSR; Figure 3
EXP2_PAPER_PARAMS = dict(lam_x=33.754, lam_y=2.027, theta=0.678, rho=-0.588,
                         alpha=(0.0025, 0.009, -0.0594, -0.0328, 0.3239, 1.0))  # Section 3.1
EXP2_N_PATHS = 40_000  # Monte Carlo paths per evaluation (antithetic); authors' code uses 2 x 20,000
EXP2_W_IV, EXP2_W_SKEW, EXP2_W_SSR = 1.0, 1.0, 1.0  # loss weights on relative errors; not specified in the paper
EXP2_BERGOMI_WEIGHTS = (1.0, 1.0, 0.0)  # Bergomi loss weights (ATM IV, skew, SSR): calibrated to ATM IV and skew only; Section 3.1, Figure 3
EXP2_MAX_NFEV = 8  # optimizer function-evaluation budget per start; not specified in the paper
EXP2_STEPS_PER_YEAR = 252  # Euler steps per year in the SPX simulation; not specified in the paper
EXP2_MIN_STEPS = 10  # minimum Euler steps per maturity segment; not specified in the paper
EXP2_LEVEL_ITER = 3  # fixed-point passes fitting xi_0 to the ATM IV term structure; not specified in the paper
EXP2_EVAL_N_PATHS = 200_000  # paths of the final evaluation at the calibrated parameters; not specified in the paper
EXP2_SEED = 2024  # random seed (common random numbers across evaluations); not specified in the paper
QUINTIC_BOUNDS = ((0.1, 0.01, 0.0, -0.99, -2.0, -2.0, -2.0, -2.0, -2.0),
                  (200.0, 50.0, 1.5, 0.0, 2.0, 2.0, 2.0, 2.0, 2.0))  # (lam_x, lam_y, theta, rho, alpha_0..4); Section 2 sign constraints, widths not specified
BERGOMI_BOUNDS = ((0.1, 0.0, 0.5, 0.01, -0.95, -0.99, -0.99),
                  (20.0, 1.0, 100.0, 20.0, 0.95, 0.99, 0.99))  # (omega, theta, k1, k2, rho12, rho_s1, rho_s2); not specified in the paper

# Two-factor Bergomi benchmark (Bergomi 2005/2016): xi_t(u) = xi_0(u) f(u,t),
# f = exp(omega [ (1-th) e^{-k1(u-t)} X1 + th e^{-k2(u-t)} X2 ] - drift)
BERGOMI_INIT = dict(omega=4.0, theta=0.25, k1=8.0, k2=0.35, rho12=0.0, rho_s1=-0.75, rho_s2=-0.5)  # starting point; not specified in the paper

# ---------------------------------------------------------------------------
# exp_3: empirical SPX SSR 2012-2022 (Section 3.2, Figure 5)
# ---------------------------------------------------------------------------
EXP3_START, EXP3_END = "2012-01-01", "2022-12-31"  # sample period; Section 3.2
EXP3_TENORS = {"1m": 1 / 12, "3m": 0.25, "6m": 0.5, "1y": 1.0}  # constant maturities; Figure 5
EXP3_WINDOW = 120  # rolling regression window (trading days); Section 3.2
EXP3_OUTLIER_SD = 2.0  # outlier filter in standard deviations; Section 3.2
EXP3_SSR_RANGE = (0.9, 2.0)  # empirical SSR range; Section 3.2

# ---------------------------------------------------------------------------
# exp_4 / exp_5 / exp_6: SPX and VIX smiles on 23 October 2017 (Sections 3.2-3.3, Appendix A)
# ---------------------------------------------------------------------------
SNAPSHOT_DATE = "2017-10-23"  # calibration date; Section 3.2
SNAPSHOT_WINDOW = ("2017-10-20", "2017-10-24")  # bar request window around the snapshot date
SPX_EXPIRIES = ("2017-11-03", "2017-11-22", "2017-12-29", "2018-01-19", "2018-03-29",
                "2018-06-15", "2019-06-21", "2019-12-20")  # SPX expiries of maturities 11d..788d; Figure 4
VIX_EXPIRIES = ("2017-11-01", "2017-11-15", "2017-11-22", "2017-12-20", "2018-02-14",
                "2018-04-18")  # VIX expiries of maturities 9d..177d; Figure 4
SPX_LOGK_RANGE = (-0.6, 0.06)  # retained SPX log-moneyness range; Figures 4 and 6
SPX_MAX_REL_SPREAD_PROXY = 0.0  # not used: only daily bars (no bid/ask) are available
VIX_STRIKE_RANGE = (10.0, 70.0)  # retained VIX strikes (VIX points); Figures 4 and 6
OTM_ONLY = True  # use out-of-the-money options only; not specified in the paper
EXP4_FIX_ZERO = (2, 4)  # alpha indices fixed to zero; Section 3.2
EXP4_PAPER_PARAMS = dict(lam_x=31.8, lam_y=0.659, theta=0.964, rho=-0.765,
                         alpha=(0.0004, 0.0046, 0.0, 0.0096, 0.0, 1.0))  # Section 3.2
EXP5_PAPER_PARAMS = dict(lam_x=35.2, lam_y=0.623, theta=0.94, rho=-0.769,
                         alpha=(0.0004, 0.0038, 0.0004, 0.0085, 0.0005, 1.0))  # Section 3.3
EXP45_SSR_T = (0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.75, 1.00, 1.50, 2.00)  # SSR maturities (yr); Figure 7
EXP4_PAPER_SSR = {0.10: 0.80, 0.20: 0.68, 0.30: 0.56, 0.40: 0.50, 0.50: 0.48, 0.75: 0.42,
                  1.00: 0.38, 1.50: 0.36, 2.00: 0.34}  # paper MC SSR read from Figure 7 left (T->0 limit 2.00)
EXP5_PAPER_SSR = {0.10: 1.35, 0.20: 1.20, 0.30: 1.05, 0.40: 1.00, 0.50: 0.95, 0.75: 0.90,
                  1.00: 0.88, 1.50: 0.88, 2.00: 0.88}  # paper MC SSR read from Figure 7 right (T->0 limit 2.00)
EXP5_SSR_PEN_T = (0.05, 0.1, 0.25, 0.5, 1.0, 1.5, 2.0)  # maturities penalized in the SSR term; not specified in the paper
EXP5_SSR_BAND = (0.9, 2.0)  # SSR penalty band; Section 3.3
EXP5_W_SSR = 1.0  # weight of the SSR band penalty; not specified in the paper
EXP4_FREE_ALPHA = (0, 1, 3)  # calibrated alpha indices (alpha_2 = alpha_4 = 0, alpha_5 = 1); Section 3.2
EXP5_FREE_ALPHA = (0, 1, 2, 3, 4)  # calibrated alpha indices (alpha_5 = 1); Section 3.3
CAL_BOUNDS_BASE = ((1.0, 0.05, 0.0, -0.99), (100.0, 20.0, 1.0, 0.0))  # bounds of (lam_x, lam_y, theta, rho); not specified in the paper
CAL_BOUNDS_ALPHA = (-0.5, 0.5)  # bounds of the free alpha_k (alpha_5 = 1); not specified in the paper
SSR_SHORT_LIMIT = 2.0  # T -> 0 limit of the SSR shown in Figure 7 (Section 3.3)
CAL_N_PATHS = 20_000  # Monte Carlo paths per SPX objective evaluation (antithetic); authors' code
CAL_W_VIX_FUT = 1.0  # weight of VIX futures relative errors; not specified in the paper
CAL_MAX_NFEV = 10  # least-squares iterations per outer step (each costs n_params+1 model evaluations); not specified in the paper
CAL_N_OUTER = 2  # alternations between the xi_0 level update and the parameter fit; not specified in the paper
CAL_LEVEL_ITER = 2  # fixed-point passes fitting xi_0 to the SPX ATM implied vols; not specified in the paper
SMILE_N_MAX = 15  # maximum quotes per smile kept in the objective (evenly spread in k); not specified in the paper
EVAL_N_PATHS = 100_000  # Monte Carlo paths for the final smile/SSR evaluation; not specified in the paper
QUANT_N = 1450  # quantizer size for VIX pricing in calibration; authors' code (gauss_2d_quantization_1450)

EXP6_T_DAYS = (30, 157, 235, 340)  # SPX maturities of Appendix A (days); Figure 10
EXP6_SSR_T = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)  # SSR maturities (yr); Figure 11
EXP6_SPX_EXPIRIES = ("2017-11-22", "2018-03-29", "2018-06-15", "2018-09-21")  # SPX expiries of maturities 30d, 157d, 235d and 333d (closest traded expiry to the 340d of Figure 10)
EXP6_SSR_PEN_T = (0.1, 0.3, 0.5, 0.75, 1.0)  # maturities (yr) at which the SSR target enters the loss; not specified in the paper
EXP6_W_SSR = 0.3  # weight of the SSR target residuals relative to the smile residuals; not specified in the paper
EXP6_MAX_NFEV = 6  # least-squares iterations per parameter set; not specified in the paper
EXP6_PAPER_SSR = {
    "set_1": (1.10, 0.90, 0.80, 0.75, 0.70, 0.65, 0.65, 0.60, 0.60, 0.60),
    "set_2": (1.35, 1.10, 1.00, 1.00, 0.95, 0.95, 0.95, 0.90, 0.90, 0.90),
    "set_3": (1.15, 1.00, 0.95, 0.95, 1.00, 1.05, 1.10, 1.10, 1.15, 1.15),
    "set_4": (2.05, 1.90, 1.75, 1.70, 1.60, 1.55, 1.55, 1.50, 1.45, 1.45),
}  # SSR term structures of set_1..set_4 read from Figure 11 (left); used as calibration targets (Appendix A does not state how the sets were obtained)

# ---------------------------------------------------------------------------
# exp_7 / exp_8: stylized facts (Section 4, Figures 8-9)
# ---------------------------------------------------------------------------
SF_PARAMS = dict(lam_x=35.2, lam_y=0.623, theta=0.86, rho=-0.7,
                 alpha=(0.0509, 0.4475, 0.0504, 0.9981, 0.059, 1.0))  # Section 4
SF_XI0 = 0.025  # flat forward variance of the long simulation; not specified in the paper
SF_YEARS = 20  # simulated horizon (years); Section 4
SF_DAYS_PER_YEAR = 252  # trading days per year; not specified in the paper
SF_STEPS_PER_DAY = 78  # 5-minute steps per 6.5-hour trading day; Section 4 (5-minute step)
EXP7_START, EXP7_END = "2000-01-01", "2017-12-31"  # empirical sample; Section 4
EXP8_START, EXP8_END = "2010-01-01", "2017-12-31"  # empirical sample; Section 4
EXP7_HORIZONS = (1, 50, 100, 150, 200, 250)  # aggregation horizons (days); Figure 8
EXP7_ACF_LAGS = (5, 250)  # lag range of volatility clustering (days); Figure 8
EXP7_LEV_LAGS = 60  # max |lag| of the leverage correlation (days); Figure 8
EXP7_N_BOOT = 1000  # bootstrap iterations for skew/kurtosis CIs; Section 4
EXP8_MAX_LAG = 31  # max lag of the Zumbach statistics (days); Figure 9
