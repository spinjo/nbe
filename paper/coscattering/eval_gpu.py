"""<run>_collision.npz for coscattering.py (p4): the collision operator C[f](y) / H of psi1 in the
full runs, on the f their own march had, y the comoving momentum. At each x it is evaluated at the
two committed steps around x with the march's flows and taken linear in ln a. Needs a GPU.
Usage: eval_gpu.py [run ...] (default: all).
"""

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from experiments.coscattering.experiment import CoscatteringExperiment  # noqa: E402

RUNS = "runs/reproduce1/coscattering_"
OUT = "paper/coscattering"
NAMES = ("f", "mu_boltzmann")
X = (10.0, 30.0, 100.0, 300.0)
Y = np.geomspace(0.5, 120.0, 140)
NSAMPLES, ACCUMULATE = 10000, 20  # draws per y, split evenly over the processes, and repeats


@torch.no_grad()
def at_step(exp, logx):
    """(C/H, f) at Y at the committed step logx."""
    exp.trajectory.restore_nearest(logx)
    cond = exp.condition0.expand(len(Y), -1)
    for p in exp.bath.particles:
        p.set_logx(logx)
        p.prepare(cond)
    flows = exp.trajectory.flows.snaps
    exp.bath.madnis.build(exp.device)
    exp.bath.madnis.load_state_dict(flows[min(flows, key=lambda q: abs(q - logx))])
    y = torch.as_tensor(Y, device=exp.device, dtype=exp.dtype)
    torch.manual_seed(0)
    total, _ = exp.bath.get_collision_breakdown(y, NSAMPLES, ip=0, accumulate=ACCUMULATE)
    f = exp.bath.particles[0].get_f(y.reshape(-1, 1))
    return np.stack([v.reshape(-1).cpu().numpy() for v in (total.net, f)])


def main(run):
    exp = CoscatteringExperiment.from_run(f"{RUNS}{run}", {"gpus": -1})
    logxs, out = np.array(exp.trajectory.logxs), []
    for x in X:
        logx = exp.clock.logx_of(x)
        k = int(np.searchsorted(logxs, logx))
        lo, hi = logxs[k - 1 : k + 1]
        w = (logx - lo) / (hi - lo)
        out.append((1 - w) * at_step(exp, lo) + w * at_step(exp, hi))
    c, f = np.stack(out, axis=1)
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(f"{OUT}/{run}_collision.npz", x=np.array(X), y=Y, c_over_h=c, f=f)


if __name__ == "__main__":
    torch.set_default_dtype(torch.float64)
    for run in sys.argv[1:] or NAMES:
        main(run)
