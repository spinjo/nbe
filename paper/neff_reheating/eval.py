"""<run>.npz for neff_reheating.py: N_eff of each conditional run at its last commit, read from its
saved state on a grid STEP decades fine over the whole T_RH axis plus the run's own rows (reproduced
to 1e-9). CPU, ~1 min per run. Usage: eval.py [run ...] (default: all).
"""

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from experiments.neff.experiment_reheating import (  # noqa: E402
    NeffReheatingATAOExperiment,
    NeffReheatingExperiment,
)

RUNS = "runs/reproduce1"
OUT = "paper/neff_reheating"
EXPERIMENTS = {
    "cond": NeffReheatingExperiment,
    "cond_electron": NeffReheatingExperiment,
    "atao_cond": NeffReheatingATAOExperiment,
}
STEP = 0.01  # decades


def main(run):
    run_dir = f"{RUNS}/neff_reheating_{run}"
    d = np.load(f"{RUNS}/npz/neff_reheating_{run}.npz")
    exp = EXPERIMENTS[run].from_run(run_dir)
    cfg = exp.cfg
    logx = float(exp.trajectory.logxs[-1])
    exp.trajectory.restore_nearest(logx)

    r = cfg.model.reheating
    w, tc = float(r.log_t_rh_width), float(r.t_rh_mev)
    rows = d["t_rh_mev"]
    # the condition prior's whole axis, c = -1 .. +1
    grid = tc * 10 ** np.linspace(-w, w, round(2 * w / STEP) + 1)
    t = np.union1d(grid[np.abs(grid[:, None] / rows[None, :] - 1).min(1) > 1e-6], rows)
    on_rows = np.array([int(np.argmin(np.abs(t / v - 1))) for v in rows])
    c = torch.tensor(np.log10(t / tc) / w, device=exp.device, dtype=exp.dtype).reshape(-1, 1)
    exp.eval_conditions = c
    out = exp._endpoints()
    neff, t_back = np.array(out["neff"]), exp.t_rh(c).cpu().numpy()
    if np.abs(neff[on_rows] - d["neff_by_t_rh"]).max() > 1e-9 or not np.allclose(
        t_back[on_rows], rows, rtol=1e-9
    ):
        raise SystemExit(f"{run_dir}: the readout does not reproduce the run's rows")
    np.savez_compressed(f"{OUT}/{run}.npz", t_rh_mev=t_back, neff=neff)


if __name__ == "__main__":
    for run in sys.argv[1:] or EXPERIMENTS:
        main(run)
