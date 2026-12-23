"""<curve>.npz for neff_alp.py: Delta N_eff of each conditional run at its last commit, read from
its saved state on a grid STEP decades fine between its first and last evaluation row (the run's own
rows on it, reproduced to 1e-9). CPU, ~20 s per run. Usage: eval.py [curve ...] (default: all).
"""

import math
import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from experiments.neff_alp.experiment import NeffAlpExperiment  # noqa: E402

RUNS = "runs/reproduce1"
OUT = "paper/neff_alp"
CURVES = ("e", "mu", "tau", *(f"photon_t{t}" for t in ("0.1", "1", "10", "100", "1000")))
STEP = 0.025  # decades


def main(curve):
    run_dir = f"{RUNS}/alp_{curve}"
    d = np.load(os.path.join(run_dir, "alp.npz"))
    rows, dn_rows = d["coupling"], d["dneff"][-1]
    exp = NeffAlpExperiment.from_run(run_dir)
    logx = math.log(float(d["x_clock"][-1]))
    exp.trajectory.restore_nearest(logx)
    a = exp.cfg.model.alp_coupling
    centre = float(a.g_gev if exp.channel == "primakoff" else a.fa_gev)
    lc = np.log10(rows)
    sub = round((lc[-1] - lc[0]) / (len(rows) - 1) / STEP)
    fine = np.concatenate(
        [np.linspace(lo, hi, sub, endpoint=False) for lo, hi in zip(lc[:-1], lc[1:], strict=True)]
    )
    c = (np.append(fine, lc[-1]) - math.log10(centre)) / float(a.log_width)
    c = torch.tensor(c, device=exp.device, dtype=exp.dtype).reshape(-1, 1)
    coupling, dn = np.asarray(exp._eval_couplings(c)), exp.dneff_rows(logx, c)
    own = slice(0, None, sub)
    if np.abs(dn[own] / dn_rows - 1).max() > 1e-9 or not np.allclose(
        coupling[own], rows, rtol=1e-9
    ):
        raise SystemExit(f"{run_dir}: the readout does not reproduce the run's rows")
    np.savez_compressed(f"{OUT}/{curve}.npz", coupling=coupling, dneff=dn)


if __name__ == "__main__":
    for curve in sys.argv[1:] or CURVES:
        main(curve)
