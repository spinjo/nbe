"""The npz of coscattering.py except <run>_collision.npz (eval_gpu.py). CPU, minutes.

<run>.npz: Y_psi1(x) of the unconditional runs. spectra.npz: f_psi1(y) of the full runs, y the
comoving momentum. cond_<run>.npz: Y_psi1 + Y_psi2 of the conditional runs at their last commit,
read from the saved state on a grid FACTOR x denser per axis than the run's eval grid (its nodes on
it, reproduced to 1e-9).
"""

import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from experiments.coscattering.experiment import CoscatteringExperiment  # noqa: E402
from experiments.coscattering.export_spectra import main as export_spectra  # noqa: E402
from experiments.march_experiment import condition_grid  # noqa: E402

RUNS = "runs/reproduce1/coscattering_"
OUT = "paper/coscattering"
YIELDS = ("simplified_f", "simplified_f_boltzmann", "simplified_mu", "f", "mu", "mu_boltzmann")
CONDITIONAL = ("f", "mu_boltzmann")
FACTOR = 4
CHUNK = 4096  # rows per batch; bounds the peak memory


def yields(run):
    d = np.load(f"{RUNS}{run}/yields.npz")
    np.savez_compressed(f"{OUT}/{run}.npz", x=d["x_phys"], Y=d["Y_psi1"])


def spectra():
    path = f"{RUNS}spectra.npz"
    export_spectra(f"{RUNS}f", f"{RUNS}mu_boltzmann/yields.npz", path)
    d, run = np.load(path), np.load(f"{RUNS}f/yields.npz")
    ln_tau = np.log(run["x_clock"] / run["x_phys"])
    tau = np.exp(np.interp(np.log(d["x"]), np.log(run["x_phys"]), ln_tau))
    y = np.outer(tau, d["q"])  # q = p/T
    np.savez_compressed(
        f"{OUT}/spectra.npz", x=d["x"], y=y, f=d["f_learned"], mu_boltzmann=d["f_eq_mu"]
    )


def conditional(run):
    run_dir = f"{RUNS}cond_{run}"
    d = np.load(f"{run_dir}/yields.npz")
    exp = CoscatteringExperiment.from_run(run_dir)
    logx = math.log(float(d["x_clock"][-1]))
    exp.trajectory.restore_nearest(logx)
    counts, _ = exp._condition_counts()
    dense = {a: FACTOR * (counts[a] - 1) + 1 for a in exp.condition_prior.axes}
    e = condition_grid(exp.condition_prior, dense, device=exp.device, dtype=exp.dtype)

    def grid(v):  # (m, Delta m, u)
        return v.cpu().numpy().reshape(*dense.values())

    Y = grid(exp._yields_at(logx, e, exp._entropy(e), chunk=CHUNK).sum(0))
    own = Y[::FACTOR, ::FACTOR, ::FACTOR].reshape(-1)
    if np.abs(own / (d["Y_psi1_rows"][-1] + d["Y_psi2_rows"][-1]) - 1).max() > 1e-9:
        raise SystemExit(f"{run_dir}: the readout does not reproduce the run's rows")
    np.savez_compressed(
        f"{OUT}/cond_{run}.npz",
        m=grid(exp.m_of(e))[:, 0, 0],
        dm=grid(exp.dm_of(e))[:, :, 0],
        u=grid(exp._axis("u", e))[0, 0],
        theta=grid(exp.theta_of(e)),
        Y=Y,
    )


if __name__ == "__main__":
    for run in YIELDS:
        yields(run)
    spectra()
    for run in CONDITIONAL:
        conditional(run)
