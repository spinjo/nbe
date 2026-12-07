"""Fig. 13 readout (impl/bimodal-decay-rho-2to3.md S8) from the committed states of finished bimodal marches, no
march: the per-particle rates of 2611 Sec. 4.3, Gamma_2->3 = 2 (2->3 collisions)/(N dt) and Gamma_3->2 =
3 (3->2 collisions)/(N dt), are each 2 <-> 3 term's loss of rho over rho's number:
Gamma/H = int y^3 loss dln y / int y^3 f dln y (Bath.get_collision_breakdown is df/dln x = C/H). The term observed on
its two-particle side loses rho to 2 -> 3, the one observed on its three-particle side to 3 -> 2. Runs given in order
(run 1 or its resume copy, then run 2) are joined on x, each committed clock once.

  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 venv/bin/python -m experiments.bimodal.rates <out.npz> <run_dir> [<run_dir> ...]
"""

import json
import math
import os
import sys

import numpy as np
import torch

from experiments.provenance import git_sha, source_hash

from .bath import RHO
from .diagnostics import load

Y_GRID = (-2.5, 3.5)  # log10 y (Ns points): the low peak to past the decay front y ~ x/2 at x 480


def side(key):
    """'2->3' or '3->2': the process whose loss of rho a 2 <-> 3 term carries (its observed side's leg count); None
    for the other terms (the decay)."""
    lhs, rhs = key.rsplit(":", 1)[1].split("<->")
    return {(2, 3): "2->3", (3, 2): "3->2"}.get((len(lhs), len(rhs)))


@torch.no_grad()
def rates(exp, after):
    bath, rho = exp.bath, exp.particles[RHO]
    ns, nsamples = int(exp.cfg.training.batchsize), int(exp.cfg.evaluation.nsamples)
    y = torch.logspace(*Y_GRID, ns, dtype=exp.dtype)
    w = (y**3).numpy()
    lny = torch.log(y).numpy()
    out = {k: [] for k in ("x", "g23", "g32", "g23_sd", "g32_sd")}
    for lx in [lx for lx in exp.trajectory.logxs if lx > after + 1e-9]:
        exp.trajectory.restore_nearest(lx)
        for p in bath.particles:
            p.set_logx(lx)
            p.prepare(exp.condition0.expand(ns, -1))
        _, per = bath.get_collision_breakdown(y, nsamples, ip=RHO)
        n = np.trapezoid(w * rho.get_f(y.unsqueeze(-1)).reshape(-1).numpy(), lny)
        got = {}
        for k, v in per.items():
            if side(k) is None:
                continue
            got[side(k)] = (np.trapezoid(w * v.loss.reshape(-1).numpy(), lny) / n,  # and an sd bound (rows correlated)
                            np.trapezoid(w * v.loss_std.reshape(-1).numpy(), lny) / n)
        out["x"].append(math.exp(lx))
        for s, tag in (("2->3", "23"), ("3->2", "32")):
            out[f"g{tag}"].append(got[s][0])
            out[f"g{tag}_sd"].append(got[s][1])
    return {k: np.asarray(v) for k, v in out.items()}


def main(out_path, *run_dirs):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    parts, runs, after = [], [], -math.inf
    for run_dir in run_dirs:
        part = rates(load(run_dir), after)
        parts.append(part)
        runs.append(os.path.basename(os.path.normpath(run_dir)))
        after = math.log(part["x"][-1])
        print(f"{runs[-1]}: {part['x'].size} states, x {part['x'][0]:.4g}..{part['x'][-1]:.4g}; "
              f"max Gamma_23/H {part['g23'].max():.3g}, Gamma_32/H {part['g32'].max():.3g}")
    arrays = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    arrays["meta"] = json.dumps(dict(runs=runs, y_grid=Y_GRID, beans_git_sha=git_sha(), beans_source_hash=source_hash()))
    np.savez(out_path, **arrays)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
