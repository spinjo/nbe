"""The npz of vanilla_leptogenesis.py. CPU, ~1 min.

<run>.npz: N_B-L(z) of the unconditional runs, with f_N1 at the readout momenta for those of the
spectra pages. cond_<run>.npz: N_B-L of the conditional runs at their last commit, read from the
saved state on M x as many K rows (every M-th on one of the run's own rows, reproduced to 1e-10).
"""

import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from experiments.vanilla_leptogenesis.experiment import VanillaLeptogenesisExperiment  # noqa: E402

RUNS = "runs/reproduce1/vanilla_"
OUT = "paper/vanilla_leptogenesis"
KINDS = [f"{method}_{start}" for method in ("f", "mu") for start in ("zero", "thermal")]
SPECTRA = ("f_zero_k0.1", "mu_zero_k0.1")
M = 10  # 0.01 decade on the runs' 0.1-decade rows


def unconditional(run):
    d = np.load(f"{RUNS}{run}/curves.npz")
    keys = ("z", "N_BL", "f_N") if run in SPECTRA else ("z", "N_BL")
    np.savez_compressed(f"{OUT}/{run}.npz", **{k: d[k] for k in keys})


def conditional(kind):
    run_dir = f"{RUNS}cond_{kind}"
    with np.load(f"{run_dir}/curves.npz") as d:
        z, k_run, bl_run = d["z"], d["K_rows"], d["N_BL_rows"][-1]
    exp = VanillaLeptogenesisExperiment.from_run(
        run_dir, {"evaluation.num_K": M * (len(k_run) + 1) - 1}
    )
    logx = exp.trajectory.logxs[-1]
    exp._record_curves(logx)
    k, bl = exp._k_rows(exp.eval_conditions).cpu().numpy(), np.asarray(exp.curves["N_BL_rows"][-1])
    own = slice(M - 1, None, M)
    ok = math.isclose(math.exp(logx), z[-1], rel_tol=1e-12) and np.allclose(
        k[own], k_run, rtol=1e-12
    )
    if not ok or np.abs(bl[own] / bl_run - 1).max() > 1e-10:
        raise SystemExit(f"{run_dir}: the readout does not reproduce the run's rows")
    np.savez_compressed(f"{OUT}/cond_{kind}.npz", K=k, N_BL=bl)


if __name__ == "__main__":
    for kind in KINDS:
        for K in ("0.1", "10"):
            unconditional(f"{kind}_k{K}")
        conditional(kind)
