"""Experiment 4: joint calibration of SPX smiles, VIX smiles and VIX futures on
23 October 2017 with the parsimonious Quintic OU model (alpha_2 = alpha_4 = 0,
alpha_5 = 1) without SSR penalization, and the resulting SSR term structure
(paper Section 3.2, Figures 4-5 and Figure 7 left).

Run: python -m exp.exp4_joint_spx_vix
"""

from __future__ import annotations

import argparse
import resource
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

from src import config as C
from src.joint_experiment import run_joint_experiment

OUT = Path("results")


def main() -> None:
    """Calibrate (7 parameters + xi_0) and save fit, parameter and SSR tables and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-nfev", type=int, default=C.CAL_MAX_NFEV)
    parser.add_argument("--n-outer", type=int, default=C.CAL_N_OUTER)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    run_joint_experiment("exp4", "SPX-VIX without SSR penalty (23 Oct 2017)", C.EXP4_FREE_ALPHA,
                         C.EXP4_PAPER_PARAMS, C.EXP4_PAPER_SSR, None, (), 0.0, C.CAL_N_PATHS,
                         C.EVAL_N_PATHS, args.max_nfev, args.n_outer, OUT)
    print("peak RSS MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


if __name__ == "__main__":
    main()
