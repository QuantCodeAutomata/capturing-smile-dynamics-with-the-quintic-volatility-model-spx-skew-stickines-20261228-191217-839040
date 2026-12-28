"""Experiment 1: convergence of optimal-quantization cubature for VIX ATM implied
volatility against a 20,000,000-sample Monte Carlo benchmark (paper Section 2.2,
Figure 1).

Run: python -m exp.exp1_quantization
"""

from __future__ import annotations

import json
import resource
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data.data_loader import load_quantization_grid
from src import config as C
from src.black import implied_vol
from src.quintic import (cubature_factors, factor_cholesky, flat_forward_variance, vix_beta,
                         vix_from_factors)

# Paper Figure 1: values to which the cubature converges (read from the figure).
PAPER_CONVERGED = {"1W": 1.3785, "1M": 1.552, "3M": 1.3975, "6M": 1.1713}
PAPER_MC_CI = {"1W": (1.376, 1.380), "1M": (1.550, 1.554), "3M": (1.396, 1.400), "6M": (1.170, 1.178)}


def mc_vix_atm_iv(T: float, beta: np.ndarray, delta: float, n_paths: int, chunk: int,
                  rng: np.random.Generator) -> dict:
    """Monte Carlo VIX future and ATM call with a 95% CI mapped to implied vol.

    The CI is the 1.96 standard-error band of the ATM call price at the MC
    futures level, inverted through Black-76 (as in the authors' `vix_pricing_mc`).
    """
    L = factor_cholesky(T, C.EXP1_LAMBDA_X, C.EXP1_LAMBDA_Y)
    vix_all = np.empty(n_paths)
    done = 0
    while done < n_paths:
        m = min(chunk, n_paths - done)
        q = rng.standard_normal((m, 2))
        xy = q @ L.T
        vix_all[done:done + m] = vix_from_factors(xy[:, 0], xy[:, 1], beta, delta)
        done += m
    fut = float(vix_all.mean())
    payoff = np.maximum(vix_all - fut, 0.0)
    price, se = float(payoff.mean()), float(payoff.std(ddof=1) / np.sqrt(n_paths))
    del vix_all, payoff
    ivs = [float(implied_vol(p, fut, fut, T)) for p in (price - 1.96 * se, price, price + 1.96 * se)]
    return {"future": fut, "call": price, "call_se": se, "iv_lo": ivs[0], "iv": ivs[1], "iv_hi": ivs[2]}


def quant_vix_atm_iv(T: float, beta: np.ndarray, delta: float, points: np.ndarray,
                     weights: np.ndarray) -> dict:
    """Single-sum cubature sum_r w_r f(L(T) q_r) for the VIX future and ATM call."""
    xy = cubature_factors(T, points, weights, C.EXP1_LAMBDA_X, C.EXP1_LAMBDA_Y)
    vix = vix_from_factors(xy[:, 0], xy[:, 1], beta, delta)
    fut = float(np.sum(weights * vix))
    call = float(np.sum(weights * np.maximum(vix - fut, 0.0)))
    return {"future": fut, "call": call, "iv": float(implied_vol(call, fut, fut, T))}


def main() -> None:
    """Run the cubature-vs-MC comparison and save the table and Figure 1 analogue."""
    t0 = time.time()
    out = Path(C.RESULTS_DIR)
    out.mkdir(exist_ok=True)
    delta = C.VIX_DELTA_DAYS / C.DAYS_PER_YEAR_VIX
    xi0 = flat_forward_variance(C.EXP1_XI0)
    alpha = np.array(C.EXP1_ALPHA)
    grids = {n: load_quantization_grid(n) for n in C.EXP1_N_GRID}
    rng = np.random.default_rng(C.SEED)
    rows, mc_rows = [], []
    for label, T in C.EXP1_MATURITIES.items():
        beta = vix_beta(T, xi0, C.EXP1_LAMBDA_X, C.EXP1_LAMBDA_Y, C.EXP1_THETA, alpha, delta, C.EXP1_N_QUAD)
        mc = mc_vix_atm_iv(T, beta, delta, C.EXP1_MC_PATHS, C.EXP1_MC_CHUNK, rng)
        mc_rows.append({"maturity": label, "T": T, **mc,
                        "paper_ci_lo": PAPER_MC_CI[label][0], "paper_ci_hi": PAPER_MC_CI[label][1]})
        print(f"{label}: MC iv={mc['iv']:.4f} CI=[{mc['iv_lo']:.4f},{mc['iv_hi']:.4f}] F={mc['future']:.3f}")
        for n, (pts, wts) in grids.items():
            q = quant_vix_atm_iv(T, beta, delta, pts, wts)
            inside = mc["iv_lo"] <= q["iv"] <= mc["iv_hi"]
            rows.append({"maturity": label, "T": T, "N": n, "quant_future": q["future"],
                         "quant_iv": q["iv"], "mc_iv_lo": mc["iv_lo"], "mc_iv_hi": mc["iv_hi"],
                         "inside_mc_ci": inside, "paper_converged_iv": PAPER_CONVERGED[label]})
            print(f"   N={n:5d} iv={q['iv']:.4f} inside={inside}")
    table = pd.DataFrame(rows)
    mc_table = pd.DataFrame(mc_rows)
    table.to_csv(out / "exp1_quantization_convergence.csv", index=False)
    mc_table.to_csv(out / "exp1_mc_benchmark.csv", index=False)

    fig, axes = plt.subplots(1, 4, figsize=(16, 3.8))
    for ax, (label, _) in zip(axes, C.EXP1_MATURITIES.items()):
        sub = table[table["maturity"] == label]
        mc = mc_table[mc_table["maturity"] == label].iloc[0]
        ax.plot(sub["N"], sub["quant_iv"], "o-", label="Quantization")
        ax.axhspan(mc["iv_lo"], mc["iv_hi"], color="grey", alpha=0.3, label="MC 95% CI")
        ax.axhline(mc["iv"], color="k", lw=0.8, label="MC estimate")
        ax.set_title(f"VIX ATM implied vol, T={label}")
        ax.set_xlabel("Number of quantization points N")
        ax.set_ylabel("Implied volatility")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "exp1_quantization_convergence.png", dpi=130)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    meta = {"mc_paths": C.EXP1_MC_PATHS, "n_grid": list(C.EXP1_N_GRID), "delta_years": delta,
            "seconds": round(time.time() - t0, 1), "peak_rss_kib": peak}
    (out / "exp1_meta.json").write_text(json.dumps(meta, indent=2))
    print(meta)


if __name__ == "__main__":
    main()
