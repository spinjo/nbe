"""neff_thermalscalar.npz for neff_thermalscalar.py: N_eff of the conditional run at its last
commit, read from its saved state on a NUM_MASSES x NUM_R grid over the figure's box. The readout on
the run's own evaluation grid reproduces the run's rows to 1e-9. CPU, ~1 min.
"""

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from experiments.neff.experiment_thermalscalar import NeffThermalScalarExperiment  # noqa: E402

RUNS = "runs/reproduce1"
RUN = "neff_thermalscalar_cond"
OUT = "paper/neff_thermalscalar"
NUM_MASSES, NUM_R = 201, 101
BOX_M, BOX_R = (1.0, 20.0), (2.01, 2.7)  # m_phi on log cell centres as the run's eval grid
CHUNK = 2000  # points per batch; bounds the peak memory


def grid_conditions(exp):
    """(m_phi, r, latent conditions) of the figure grid, mass slowest."""
    ts, axes = exp.cfg.model.thermalscalar, exp.condition_prior.axes
    lo, hi = np.log10(BOX_M)
    edge = (hi - lo) / (NUM_MASSES + 1)
    m = 10.0 ** np.linspace(lo + edge, hi - edge, NUM_MASSES)
    r = np.linspace(*BOX_R, NUM_R)
    mm, rr = (a.reshape(-1) for a in np.meshgrid(m, r, indexing="ij"))
    c_mass = np.log10(mm / float(ts.m_phi)) / axes["mass"].width
    c_r = (rr - axes["r"].mid) / axes["r"].half
    return m, r, torch.tensor(np.stack([c_mass, c_r], -1), device=exp.device, dtype=exp.dtype)


@torch.no_grad()
def read_out(exp, conditions):
    neff = []
    for i in range(0, len(conditions), CHUNK):
        exp.eval_conditions = conditions[i : i + CHUNK]
        neff += exp._endpoint_neff()
    return np.array(neff)


def main():
    exp = NeffThermalScalarExperiment.from_run(f"{RUNS}/{RUN}")
    for p in (exp.electron, exp.photon, *exp.particles):
        p.set_logx(max(exp.trajectory.logxs))
    march = np.load(f"{RUNS}/npz/{RUN}.npz")
    if np.abs(read_out(exp, exp.eval_conditions) - march["neff_by_mass"]).max() > 1e-9:
        raise SystemExit(f"{RUN}: the readout does not reproduce the run's rows")
    m, r, conditions = grid_conditions(exp)
    neff = read_out(exp, conditions).reshape(NUM_MASSES, NUM_R)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f"{OUT}/neff_thermalscalar.npz", m_phi=m, r=r, neff=neff)


if __name__ == "__main__":
    main()
