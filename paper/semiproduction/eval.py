"""The npz of semiproduction.py. CPU, ~1 min.

<run>.npz: Y(x) and T(x) of phi1 in the unconditional runs. spectra.npz: phi1's f of the NBE_f run
at X_PHI2 on q = p/T and the comoving y. cond.npz: Y of the conditional (lm, u) run at its last
commit, read from the saved state on a mesh FACTOR x denser per axis than the run's eval mesh (its
nodes on it, reproduced to 1e-10).
"""

import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from experiments.semiproduction.experiment import SemiproductionExperiment  # noqa: E402
from experiments.semiproduction.export_spectra import main as export_spectra  # noqa: E402

RUNS = "runs/reproduce1/semiproduction_"
OUT = "paper/semiproduction"
YIELDS = ("f", "muT", "mu", "mu_boltzmann")
X_PHI2 = (0.01, 0.1, 1.0, 10.0)
FACTOR = 5  # 111 x 81: lm 0.021, u 0.020 dex


def yields(run):
    d = np.load(f"{RUNS}{run}/yields.npz")
    np.savez_compressed(f"{OUT}/{run}.npz", x=d["x_phys"], Y=d["Y_dm"], T=d["T_dm"])


def spectra():
    path = f"{RUNS}spectra.npz"
    export_spectra(f"{RUNS}f", path)
    d = np.load(path)
    rows = [int(np.argmin(np.abs(d["x_phi2"] / x - 1))) for x in X_PHI2]
    s, q = d["s_over_t3"], d["y"]
    y = np.outer(np.cbrt(s[0] / s[rows]), q)  # s a^3 = const, a T = 1 at the first row
    np.savez_compressed(
        f"{OUT}/spectra.npz",
        x_phi2=d["x_phi2"][rows],
        x=d["x_phys"][rows],
        s_over_t3=s[rows],
        q=q,
        y=y,
        f=d["f_learned"][rows],
    )


def conditional():
    run_dir = f"{RUNS}cond"
    d = np.load(f"{run_dir}/yields.npz")
    meta = json.loads(str(d["meta"]))
    nl, nu = (FACTOR * (meta[k] - 1) + 1 for k in ("num_lm", "num_u"))
    exp = SemiproductionExperiment.from_run(
        run_dir, {"evaluation.num_lm": nl, "evaluation.num_u": nu}
    )
    logx = math.log(float(d["x_clock"][-1]))
    exp.trajectory.restore_nearest(logx)
    exp._append_march_curves(logx, None, None)
    Y = np.asarray(exp.curves["Y_dm"][-1]).reshape(nl, nu)
    if np.abs(Y[::FACTOR, ::FACTOR].reshape(-1) / d["Y_dm"][-1] - 1).max() > 1e-10:
        raise SystemExit(f"{run_dir}: the readout does not reproduce the run's rows")
    rows = {k: v.cpu().numpy().reshape(nl, nu) for k, v in exp.rows.items()}
    np.savez_compressed(
        f"{OUT}/cond.npz",
        lm=rows["lm"][:, 0],
        u=rows["u"][0],
        lambda_fi=rows["lambda_fi"],
        Y=Y,
    )


if __name__ == "__main__":
    for run in YIELDS:
        yields(run)
    spectra()
    conditional()
