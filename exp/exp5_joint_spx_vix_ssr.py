"""Experiment 5: simultaneous calibration of SPX smiles, VIX smiles and VIX futures on
23 October 2017 together with a penalty keeping the model SSR inside [0.9, 2.0],
with the full Quintic OU model (alpha_0..alpha_4 free, alpha_5 = 1)
(paper Section 3.3, Figure 6 and Figure 7 right).

Run: python -m exp.exp5_joint_spx_vix_ssr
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
    """Calibrate (9 parameters + xi_0) with the SSR band penalty and save tables and figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--max-nfev", type=int, default=C.CAL_MAX_NFEV)
    parser.add_argument("--n-outer", type=int, default=C.CAL_N_OUTER)
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    run_joint_experiment("exp5", "SPX-VIX-SSR joint calibration (23 Oct 2017)", C.EXP5_FREE_ALPHA,
                         C.EXP5_PAPER_PARAMS, C.EXP5_PAPER_SSR, C.EXP5_SSR_BAND, C.EXP5_SSR_PEN_T,
                         C.EXP5_W_SSR, C.CAL_N_PATHS, C.EVAL_N_PATHS, args.max_nfev, args.n_outer, OUT)
    print("peak RSS MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


if __name__ == "__main__":
    main()
