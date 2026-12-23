"""The npz of subthreshold.py. CPU, seconds.

cond.npz: Y of the conditional NBE_f run at its last commit, read from its saved state on NUM_R rows
over r_bounds (the run's own rows on it, reproduced to 1e-10).
direct.npz: Y at the last commit of the unconditional NBE_f runs, one per marker r.
"""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from experiments.subthreshold.experiment import SubthresholdExperiment  # noqa: E402

RUN = "runs/reproduce1/subthreshold_cond"
OUT = "paper/subthreshold"
NUM_R = 361  # 0.001 on r 0.87-1.23
DOT_RUN = "runs/reproduce1/subthreshold_r{:.2f}"
DOT_R = np.round(np.arange(0.90, 1.2005, 0.01), 3)  # DRAKE's Fig. 7 markers


def dense_line():
    exp = SubthresholdExperiment.from_run(RUN, {"evaluation.num_r": NUM_R})
    logx = exp.trajectory.logxs[-1]
    exp.trajectory.restore_nearest(logx)
    exp._append_readout(logx)
    r, Y = np.asarray(exp.r), np.asarray(exp.curves["Y"][-1])
    with np.load(os.path.join(RUN, "yields.npz")) as d:
        r_run, Y_run = d["r"], d["Y"][-1]
    idx = [int(np.argmin(np.abs(r - v))) for v in r_run]
    if (
        not np.allclose(r[idx], r_run, rtol=0, atol=1e-12)
        or np.abs(Y[idx] / Y_run - 1).max() > 1e-10
    ):
        raise SystemExit(f"{RUN}: the readout does not reproduce the run's rows")
    np.savez_compressed(f"{OUT}/cond.npz", r=r, Y=Y)


def direct_dots():
    Y = []
    for r in DOT_R:
        with np.load(os.path.join(DOT_RUN.format(r), "yields.npz")) as d:
            Y.append(float(d["Y"][-1, 0]))
    np.savez_compressed(f"{OUT}/direct.npz", r=DOT_R, Y=np.array(Y))


if __name__ == "__main__":
    dense_line()
    direct_dots()
