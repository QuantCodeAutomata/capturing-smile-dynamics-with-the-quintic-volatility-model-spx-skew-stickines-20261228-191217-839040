"""Experiment 2: joint calibration of the SPX ATM implied volatility, ATM skew and
SSR term structures of 6 May 2024 with the two-factor Quintic OU model, against
the two-factor Bergomi model (paper Section 3.1, Figures 2-3).

Run: python -m exp.exp2_term_structure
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
from src.bergomi import BergomiParams, bergomi_term_structure
from src.spx_mc import QuinticParams, quintic_term_structure
from src.term_structure_calibration import calibrate_term_structure, fit_atm_level

OUT = Path("results")


def quintic_from_vector(x: np.ndarray) -> QuinticParams:
    """(lam_x, lam_y, theta, rho, alpha_0..alpha_4) with alpha_5 = 1 (Section 3.1)."""
    return QuinticParams(x[0], x[1], x[2], x[3], tuple(x[4:9]) + (1.0,))


def quintic_builder(n_paths: int):
    """Term-structure function factory of the Quintic model for the calibrator."""
    def build(x: np.ndarray):
        params = quintic_from_vector(x)
        return lambda T, xi0: quintic_term_structure(T, params, xi0, n_paths, C.EXP2_STEPS_PER_YEAR,
                                                     C.EXP2_MIN_STEPS, C.EXP2_SEED)
    return build


def bergomi_builder(n_paths: int):
    """Term-structure function factory of the two-factor Bergomi model."""
    def build(x: np.ndarray):
        params = BergomiParams(*x)
        return lambda T, xi0: bergomi_term_structure(T, params, xi0, n_paths, C.EXP2_STEPS_PER_YEAR,
                                                     C.EXP2_MIN_STEPS, C.EXP2_SEED)
    return build


def evaluate(build, x: np.ndarray, T: np.ndarray) -> tuple[dict, np.ndarray]:
    """Model ATM IV/skew/SSR at x with xi_0 re-fitted to the ATM level."""
    eff, out = fit_atm_level(build(x), T, np.array(C.EXP2_ATM_IV), C.EXP2_ATM_IV_T0, C.EXP2_LEVEL_ITER)
    return out, eff


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-nfev", type=int, default=C.EXP2_MAX_NFEV)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    T = np.array(C.EXP2_T)
    mkt = dict(iv=np.array(C.EXP2_ATM_IV), skew=np.array(C.EXP2_SKEW), ssr=np.array(C.EXP2_SSR))
    weights = (C.EXP2_W_IV, C.EXP2_W_SKEW, C.EXP2_W_SSR)
    timings, info = {}, {}

    # Paper's calibrated Quintic parameters (Section 3.1) evaluated on our xi_0.
    p = C.EXP2_PAPER_PARAMS
    x_paper = np.array([p["lam_x"], p["lam_y"], p["theta"], p["rho"], *p["alpha"][:5]])
    t0 = time.time()
    out_paper, _ = evaluate(quintic_builder(C.EXP2_EVAL_N_PATHS), x_paper, T)
    timings["paper_params_eval"] = time.time() - t0

    models = {
        "quintic": (quintic_builder, x_paper, C.QUINTIC_BOUNDS, weights),
        "bergomi": (bergomi_builder, np.array(list(C.BERGOMI_INIT.values())), C.BERGOMI_BOUNDS,
                    C.EXP2_BERGOMI_WEIGHTS),
    }
    fits = {}
    for name, (builder, x0, bounds, model_weights) in models.items():
        t0 = time.time()
        res = calibrate_term_structure(builder(C.EXP2_N_PATHS), x0, (np.array(bounds[0]), np.array(bounds[1])),
                                       T, mkt["iv"], C.EXP2_ATM_IV_T0, mkt["skew"], mkt["ssr"], model_weights,
                                       C.EXP2_LEVEL_ITER, args.max_nfev)
        out_eval, xi_eval = evaluate(builder(C.EXP2_EVAL_N_PATHS), res["x"], T)
        timings[name] = time.time() - t0
        fits[name] = {"x": res["x"].tolist(), "cost": res["cost"], "nfev": res["nfev"], "out": out_eval,
                      "eff_iv": xi_eval.tolist()}
        print(name, res["x"], res["cost"], flush=True)

    rows = []
    for i, t in enumerate(T):
        rows.append({
            "T": t, "market_atm_iv": mkt["iv"][i], "market_skew": mkt["skew"][i], "market_ssr": mkt["ssr"][i],
            "quintic_atm_iv": fits["quintic"]["out"]["atm_iv"][i], "quintic_skew": fits["quintic"]["out"]["skew"][i],
            "quintic_ssr": fits["quintic"]["out"]["ssr"][i],
            "bergomi_atm_iv": fits["bergomi"]["out"]["atm_iv"][i], "bergomi_skew": fits["bergomi"]["out"]["skew"][i],
            "bergomi_ssr": fits["bergomi"]["out"]["ssr"][i],
            "quintic_paperparams_skew": out_paper["skew"][i], "quintic_paperparams_ssr": out_paper["ssr"][i],
            "paper_quintic_ssr": C.EXP2_PAPER_MODEL_SSR[i], "paper_bergomi_ssr": C.EXP2_PAPER_BERGOMI_SSR[i],
        })
    table = pd.DataFrame(rows)
    table.round(4).to_csv(OUT / "exp2_term_structure.csv", index=False)

    summary = []
    for name in ("quintic", "bergomi"):
        o = fits[name]["out"]
        summary.append({
            "model": name,
            "rmse_rel_atm_iv": float(np.sqrt(np.nanmean(((o["atm_iv"] - mkt["iv"]) / mkt["iv"]) ** 2))),
            "rmse_rel_skew": float(np.sqrt(np.nanmean(((o["skew"] - mkt["skew"]) / mkt["skew"]) ** 2))),
            "rmse_rel_ssr": float(np.sqrt(np.nanmean(((o["ssr"] - mkt["ssr"]) / mkt["ssr"]) ** 2))),
            "mean_abs_ssr_err": float(np.nanmean(np.abs(o["ssr"] - mkt["ssr"]))),
            "max_ssr": float(np.nanmax(o["ssr"])), "min_ssr": float(np.nanmin(o["ssr"])),
            "cost": fits[name]["cost"], "nfev": fits[name]["nfev"],
        })
    pd.DataFrame(summary).round(4).to_csv(OUT / "exp2_fit_summary.csv", index=False)

    qx = fits["quintic"]["x"]
    params = pd.DataFrame([
        {"model": "quintic_calibrated", **dict(zip(["lam_x", "lam_y", "theta", "rho", "alpha_0", "alpha_1",
                                                     "alpha_2", "alpha_3", "alpha_4"], qx))},
        {"model": "quintic_paper", **dict(zip(["lam_x", "lam_y", "theta", "rho", "alpha_0", "alpha_1",
                                                "alpha_2", "alpha_3", "alpha_4"], x_paper))},
        {"model": "bergomi_calibrated", **dict(zip(BergomiParams._fields, fits["bergomi"]["x"]))},
    ])
    params.round(5).to_csv(OUT / "exp2_parameters.csv", index=False)

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, key, mk, title in zip(axes, ("atm_iv", "skew", "ssr"), ("iv", "skew", "ssr"),
                                  ("ATM implied volatility", "ATM skew  -d sigma/dk", "SSR")):
        ax.plot(T, mkt[mk], "ko", label="SPX 6 May 2024")
        ax.plot(T, fits["quintic"]["out"][key], "b-", label="Quintic OU (calibrated)")
        ax.plot(T, fits["bergomi"]["out"][key], "r--", label="two-factor Bergomi (calibrated)")
        if key == "ssr":
            ax.plot(T, C.EXP2_PAPER_MODEL_SSR, "b:", label="Quintic OU, paper Fig. 3")
            ax.plot(T, C.EXP2_PAPER_BERGOMI_SSR, "r:", label="Bergomi, paper Fig. 3")
        ax.set_title(title)
        ax.set_xlabel("maturity T (years)")
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(OUT / "exp2_term_structure.png", dpi=120)

    info.update({"maturities": T.tolist(), "n_paths_calibration": C.EXP2_N_PATHS,
                 "n_paths_evaluation": C.EXP2_EVAL_N_PATHS, "max_nfev": args.max_nfev,
                 "xi0_effective_vols": {m: fits[m]["eff_iv"] for m in fits}, "runtime_seconds": timings,
                 "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024})
    (OUT / "exp2_meta.json").write_text(json.dumps(info, indent=2, default=str))
    print(table.round(3).to_string())
    print(pd.DataFrame(summary).round(3).to_string())


if __name__ == "__main__":
    main()
