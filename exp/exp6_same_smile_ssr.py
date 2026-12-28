"""Experiment 6: same SPX smiles, different SSR term structures (paper Appendix A,
Figures 10 and 11).

The two-factor Quintic OU model (alpha_0..alpha_4 free, alpha_5 = 1) is calibrated four
times to the SPX smiles of 23 October 2017 (maturities 1 month to 1 year), each time with
a different SSR term-structure target (set_1..set_4). The smiles, the SSR term structures
on T in {0.1, ..., 1.0} and the polynomials p(z) on z in [-0.4, 0.4] are compared.

Run: python -m exp.exp6_same_smile_ssr
"""

from __future__ import annotations

import argparse
import json
import resource
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import config as C
from src.joint_calibration import calibrate_joint, evaluate_model, vector_from_params
from src.joint_experiment import bounds_for, load_snapshot_market, params_row
from src.joint_report import plot_ssr, smile_fit_table
from src.smile_data import YEAR_DAYS
from src.spx_mc import QuinticParams

OUT = Path("results")


def poly(alpha: tuple[float, ...], z: np.ndarray) -> np.ndarray:
    """p(z) = sum_k alpha_k z^k (paper Eq. (1.1))."""
    return np.polynomial.polynomial.polyval(z, np.asarray(alpha, float))


def main() -> None:
    """Calibrate the four parameter sets and save tables and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-nfev", type=int, default=C.EXP6_MAX_NFEV)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    market, strip = load_snapshot_market(with_vix=False, spx_expiries=C.EXP6_SPX_EXPIRIES)
    print(f"SPX maturities (days) {np.round(np.array(market['spx_T']) * YEAR_DAYS, 1).tolist()}; "
          f"quotes {[len(k) for k in market['spx_k']]}")
    start = QuinticParams(**{k: v for k, v in C.EXP5_PAPER_PARAMS.items() if k != "alpha"},
                          alpha=tuple(C.EXP5_PAPER_PARAMS["alpha"]))
    free = C.EXP5_FREE_ALPHA
    pen_T = tuple(C.EXP6_SSR_PEN_T)
    rows, fits, ssr_cols, models, meta = [], [], {}, {}, {}
    for name, curve in C.EXP6_PAPER_SSR.items():
        target = np.interp(pen_T, C.EXP6_SSR_T, curve)
        cal = calibrate_joint(vector_from_params(start, free), bounds_for(free), free, tuple(start.alpha),
                              market, C.CAL_N_PATHS, C.SPX_STEPS_PER_YEAR, C.SPX_MIN_STEPS, C.SEED,
                              C.SSR_EPS, C.SKEW_H, 1, C.CAL_LEVEL_ITER, args.max_nfev, C.CAL_W_VIX_FUT,
                              pen_T, None, target, C.EXP6_W_SSR, strip["vs_vol"].values)
        p = cal["params"]
        print(name, p, "cost", round(cal["cost"], 5))
        m = evaluate_model(p, cal["xi0"], market, C.EVAL_N_PATHS, C.SPX_STEPS_PER_YEAR, C.SPX_MIN_STEPS,
                           C.SEED + 1, C.SSR_EPS, C.SKEW_H, tuple(C.EXP6_SSR_T))
        models[name] = (p, m)
        rows.append(params_row(name, p))
        f = smile_fit_table(m, market)
        f.insert(0, "set", name)
        fits.append(f)
        ssr_cols[f"{name}_model"] = m["ssr"]
        ssr_cols[f"{name}_paper"] = np.array(curve)
        meta[name] = {"cost": cal["cost"], "nfev": cal["nfev"], "ssr_target_T": list(pen_T),
                      "ssr_target": target.tolist()}

    pd.DataFrame(rows).to_csv(OUT / "exp6_params.csv", index=False)
    fit = pd.concat(fits, ignore_index=True)
    fit.to_csv(OUT / "exp6_fit.csv", index=False)
    ssr = pd.DataFrame({"T": C.EXP6_SSR_T, **ssr_cols})
    ssr.to_csv(OUT / "exp6_ssr.csv", index=False)
    # Largest pairwise difference between the four model smiles (Figure 10: "virtually identical").
    spread = [float(np.nanmax(np.ptp(np.vstack([models[n][1]["spx_iv"][i] for n in models]), axis=0)))
              for i in range(len(market["spx_T"]))]

    fig, axes = plt.subplots(1, len(market["spx_T"]), figsize=(4.5 * len(market["spx_T"]), 3.8))
    for i, ax in enumerate(np.atleast_1d(axes)):
        ax.plot(market["spx_k"][i], market["spx_iv"][i], "r.", label="market")
        for n, (_, m) in models.items():
            ax.plot(market["spx_k"][i], m["spx_iv"][i], lw=1, label=n)
        ax.set_title(f"T = {market['spx_T'][i] * YEAR_DAYS:.0f} days")
        ax.set_xlabel("log-moneyness k")
        ax.set_ylabel("implied volatility")
        ax.legend(fontsize=7)
    fig.suptitle("SPX smiles 23 Oct 2017, four Quintic OU parameter sets")
    fig.tight_layout()
    fig.savefig(OUT / "exp6_spx_smiles.png", dpi=120)
    plt.close(fig)

    curves = {f"{n} model": (np.array(C.EXP6_SSR_T), ssr[f"{n}_model"].values) for n in models}
    curves.update({f"{n} paper": (np.array(C.EXP6_SSR_T), ssr[f"{n}_paper"].values) for n in models})
    plot_ssr(curves, None, "Model SSR of the four parameter sets", OUT / "exp6_ssr.png")

    z = np.linspace(-0.4, 0.4, 201)
    fig, ax = plt.subplots(figsize=(6, 4))
    for n, (p, _) in models.items():
        ax.plot(z, poly(p.alpha, z), label=n)
    ax.set_xlabel("z")
    ax.set_ylabel("p(z)")
    ax.set_title("Polynomial p(z) of the four parameter sets")
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "exp6_polynomials.png", dpi=120)
    plt.close(fig)

    meta.update({"snapshot_date": C.SNAPSHOT_DATE, "spx_T": list(map(float, market["spx_T"])),
                 "max_smile_spread_between_sets": spread, "n_paths": C.CAL_N_PATHS,
                 "eval_n_paths": C.EVAL_N_PATHS, "max_nfev": args.max_nfev, "runtime_s": time.time() - t0})
    (OUT / "exp6_meta.json").write_text(json.dumps(meta, indent=2))
    print(ssr.round(3).to_string())
    print(fit.round(4).to_string())
    print("peak RSS MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


if __name__ == "__main__":
    main()
