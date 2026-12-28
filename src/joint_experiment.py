"""Shared driver of the 23 October 2017 SPX/VIX joint calibrations (paper Sections 3.2-3.3)."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

import src.config as C
from src.joint_calibration import (calibrate_joint, evaluate_model, joint_residuals,
                                   params_from_vector, vector_from_params)
from src.joint_report import plot_smiles, plot_ssr, smile_fit_table
from src.smile_data import forward_variance_from_smiles, load_joint_market
from src.spx_mc import QuinticParams

PARAM_NAMES = ("lam_x", "lam_y", "theta", "rho", "alpha_0", "alpha_1", "alpha_2", "alpha_3", "alpha_4", "alpha_5")


def load_snapshot_market(with_vix: bool, spx_expiries: tuple[str, ...] = C.SPX_EXPIRIES) -> tuple[dict, pd.DataFrame]:
    """Calibration targets of 23 October 2017 plus the quantizer and the VIX horizon.

    Returns (market dict of `joint_market` with quant_points, quant_weights, delta;
    variance-swap strip table of `forward_variance_from_smiles`).
    """
    from data.data_loader import load_quantization_grid

    market, spx, _ = load_joint_market(spx_expiries, C.VIX_EXPIRIES if with_vix else None,
                                       C.SNAPSHOT_DATE, C.SNAPSHOT_WINDOW, C.SPX_LOGK_RANGE,
                                       C.VIX_STRIKE_RANGE, C.SMILE_N_MAX)
    if with_vix:
        pts, w = load_quantization_grid(C.QUANT_N)
        market.update(quant_points=pts, quant_weights=w, delta=C.VIX_DELTA_DAYS / C.DAYS_PER_YEAR_VIX)
    _, strip = forward_variance_from_smiles(spx)
    assert np.allclose(strip["T"].values, market["spx_T"]), "strip and smile maturities differ"
    return market, strip


def params_row(label: str, p: QuinticParams) -> dict:
    """Flat row of model parameters for the summary tables."""
    return {"set": label, **dict(zip(PARAM_NAMES, [p.lam_x, p.lam_y, p.theta, p.rho, *p.alpha]))}


def bounds_for(free_alpha: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Box constraints of (lam_x, lam_y, theta, rho, free alpha_k)."""
    lo = list(C.CAL_BOUNDS_BASE[0]) + [C.CAL_BOUNDS_ALPHA[0]] * len(free_alpha)
    hi = list(C.CAL_BOUNDS_BASE[1]) + [C.CAL_BOUNDS_ALPHA[1]] * len(free_alpha)
    return np.array(lo, float), np.array(hi, float)


def run_joint_experiment(tag: str, title: str, free_alpha: tuple[int, ...], paper_params: dict,
                         paper_ssr: dict[float, float], ssr_band: tuple[float, float] | None,
                         ssr_pen_T: tuple[float, ...], w_ssr: float, n_paths: int, eval_n_paths: int,
                         max_nfev: int, n_outer: int, out_dir: Path, log=print) -> dict:
    """Calibrate the Quintic OU model jointly to SPX smiles, VIX smiles and VIX futures
    (with the optional SSR band penalty of Section 3.3), then evaluate smiles and the SSR
    term structure on `C.EXP45_SSR_T` with `eval_n_paths` paths.

    The optimizer starts from the paper's calibrated parameters; xi_0 starts from the
    variance-swap strip and is refitted to the SPX ATM implied vols at each outer step.
    Writes {tag}_params.csv, {tag}_fit.csv, {tag}_ssr.csv, {tag}_spx_smiles.png,
    {tag}_vix_smiles.png, {tag}_ssr.png and {tag}_meta.json into `out_dir`.
    Returns dict with params, model (final evaluation), fit (table), ssr (table).
    """
    t_start = time.time()
    market, strip = load_snapshot_market(with_vix=True)
    log(f"SPX maturities (yr) {np.round(market['spx_T'], 4).tolist()}; quotes {[len(k) for k in market['spx_k']]}")
    log(f"VIX maturities (yr) {np.round(market['vix_T'], 4).tolist()}; futures {np.round(market['vix_fut'], 2).tolist()}")
    paper = QuinticParams(paper_params["lam_x"], paper_params["lam_y"], paper_params["theta"],
                          paper_params["rho"], tuple(paper_params["alpha"]))
    x0 = vector_from_params(paper, free_alpha)
    cal = calibrate_joint(x0, bounds_for(free_alpha), free_alpha, tuple(paper.alpha), market, n_paths,
                          C.SPX_STEPS_PER_YEAR, C.SPX_MIN_STEPS, C.SEED, C.SSR_EPS, C.SKEW_H, C.CAL_N_OUTER
                          if n_outer is None else n_outer, C.CAL_LEVEL_ITER, max_nfev, C.CAL_W_VIX_FUT,
                          ssr_pen_T, ssr_band, None, w_ssr, strip["vs_vol"].values, log)
    params = cal["params"]
    assert params == params_from_vector(cal["x"], free_alpha, tuple(paper.alpha))
    log(f"calibrated {params}")
    t_cal = time.time() - t_start

    ssr_T = tuple(C.EXP45_SSR_T)
    model = evaluate_model(params, cal["xi0"], market, eval_n_paths, C.SPX_STEPS_PER_YEAR, C.SPX_MIN_STEPS,
                           C.SEED + 1, C.SSR_EPS, C.SKEW_H, ssr_T)
    paper_model = evaluate_model(paper, cal["xi0"], market, eval_n_paths, C.SPX_STEPS_PER_YEAR,
                                 C.SPX_MIN_STEPS, C.SEED + 1, C.SSR_EPS, C.SKEW_H, ssr_T)
    fit = smile_fit_table(model, market)
    fit_paper = smile_fit_table(paper_model, market)
    fit.insert(0, "set", "calibrated")
    fit_paper.insert(0, "set", "paper parameters, refitted xi_0")
    fit_all = pd.concat([fit, fit_paper], ignore_index=True)
    ssr_tab = pd.DataFrame({"T": ssr_T, "model_ssr": model["ssr"], "paper_params_ssr": paper_model["ssr"],
                            "paper_reported_ssr": [paper_ssr.get(round(t, 2), np.nan) for t in ssr_T]})
    ssr_tab.loc[len(ssr_tab)] = [0.0, C.SSR_SHORT_LIMIT, C.SSR_SHORT_LIMIT, C.SSR_SHORT_LIMIT]
    if ssr_band is not None:
        ssr_tab["inside_band"] = ssr_tab["model_ssr"].between(ssr_band[0] - 0.02, ssr_band[1] + 0.02)
    pars = pd.DataFrame([params_row("calibrated", params), params_row("paper", paper)])

    pars.to_csv(out_dir / f"{tag}_params.csv", index=False)
    fit_all.to_csv(out_dir / f"{tag}_fit.csv", index=False)
    ssr_tab.to_csv(out_dir / f"{tag}_ssr.csv", index=False)
    plot_smiles(model, market, f"{title}: SPX smiles", out_dir / f"{tag}_spx_smiles.png", spx=True)
    plot_smiles(model, market, f"{title}: VIX smiles", out_dir / f"{tag}_vix_smiles.png", spx=False)
    valid = ssr_tab["T"] > 0
    pT = [t for t in ssr_T if round(t, 2) in paper_ssr]
    plot_ssr({"model (calibrated)": (ssr_tab["T"][valid].values, ssr_tab["model_ssr"][valid].values),
              "paper parameters": (ssr_tab["T"][valid].values, ssr_tab["paper_params_ssr"][valid].values),
              "paper reported": (np.array(pT), np.array([paper_ssr[round(t, 2)] for t in pT]))},
             C.EXP5_SSR_BAND, f"{title}: model SSR", out_dir / f"{tag}_ssr.png")
    res_cal = joint_residuals(model, market, C.CAL_W_VIX_FUT, None, None, 1.0)
    res_pap = joint_residuals(paper_model, market, C.CAL_W_VIX_FUT, None, None, 1.0)
    meta = {"snapshot_date": C.SNAPSHOT_DATE, "spx_T": list(map(float, market["spx_T"])),
            "vix_T": list(map(float, market["vix_T"])), "n_spx_quotes": int(sum(len(k) for k in market["spx_k"])),
            "n_vix_quotes": int(sum(len(k) for k in market["vix_K"])), "free_alpha": list(free_alpha),
            "ssr_band": ssr_band, "ssr_penalty_T": list(ssr_pen_T), "w_ssr": w_ssr, "n_paths": n_paths,
            "eval_n_paths": eval_n_paths, "max_nfev": max_nfev, "n_outer": n_outer, "nfev": cal["nfev"],
            "cost_history": cal["history"], "smile_cost_calibrated": float((res_cal ** 2).sum()),
            "smile_cost_paper_params": float((res_pap ** 2).sum()),
            "xi0_effective_vols": list(map(float, cal["eff_iv"])), "sigma_0": cal["sigma_0"],
            "variance_swap_vols": list(map(float, strip["vs_vol"].values)),
            "runtime_calibration_s": t_cal, "runtime_total_s": time.time() - t_start}
    (out_dir / f"{tag}_meta.json").write_text(json.dumps(meta, indent=2))
    log(ssr_tab.round(3).to_string())
    log(fit_all.round(4).to_string())
    return {"params": params, "model": model, "fit": fit_all, "ssr": ssr_tab}
