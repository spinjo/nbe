"""phi1's sampling diagnostics at committed steps of finished bimodal marches, from the saved
trajectory: on a log y grid of B rows, f and each process's gain and loss over H; the test momenta
by origin (p, a backward channel, empty) from DRAWS draws of Bath.draw_test_momenta; and the Kish
efficiency (sum |s w|)^2 / (N sum (s w)^2) of the step-term row sum, s the step term at the rows
and w their 1/density, for rows from p alone and for the march's rows.

  venv/bin/python -m experiments.bimodal.diagnostics <out.npz> <run_dir>:<x>,<x>... ...
"""

import json
import math
import os
import sys

import numpy as np
import torch

from experiments.provenance import git_sha, source_hash

from .bath import PHI1
from .experiment import BimodalExperiment

Y_GRID = (-3.0, 3.5)  # log10 y of the breakdown grid (B points), below Fig. 12's lowest bin
LNY_EDGES = np.linspace(math.log(1e-3), math.log(1e4), 141)  # row histograms per unit ln y
DRAWS = 20  # draw_test_momenta calls per snapshot


def kish(s, w):
    """Kish efficiency over the finite rows."""
    v = (s * w).abs()
    v = v[torch.isfinite(v)]
    return float(v.sum() ** 2 / (v.numel() * v.square().sum()))


@torch.no_grad()
def snapshot(exp, x):
    bath, phi1 = exp.bath, exp.particles[PHI1]
    logx = exp.trajectory.params.restore_nearest(math.log(x))
    batchsize, nsamples = int(exp.cfg.training.batchsize), int(exp.cfg.collision.nsamples)
    for p in bath.particles:
        p.set_logx(logx)
        p.prepare(exp.condition0.expand(batchsize, -1))
    y = torch.logspace(*Y_GRID, batchsize, dtype=exp.dtype, device=exp.device)
    total, per = bath.get_collision_breakdown(y, nsamples, ip=PHI1)
    keys = list(per)
    out = dict(
        x=math.exp(logx),
        y=y.cpu().numpy(),
        f=phi1.get_f(y.unsqueeze(-1)).reshape(-1).cpu().numpy(),
        net=total.net.reshape(-1).cpu().numpy(),
        gain=np.stack([per[k].gain.reshape(-1).cpu().numpy() for k in keys]),
        loss=np.stack([per[k].loss.reshape(-1).cpu().numpy() for k in keys]),
        gain_std=np.stack([per[k].gain_std.reshape(-1).cpu().numpy() for k in keys]),
        loss_std=np.stack([per[k].loss_std.reshape(-1).cpu().numpy() for k in keys]),
    )
    channels = [repr(p) for p in bath._backward_channels(PHI1)]
    counts = np.zeros((len(channels) + 2, len(LNY_EDGES) - 1))  # p, channels..., empty
    eff_p, eff_rows = [], []
    # a rebuilt run has no committed channel shares: one draw sets them to the march's Gamma_k
    y_r, rows = bath.draw_test_momenta(PHI1)
    bath.get_collision_step_term(y_r.reshape(-1), nsamples, ip=PHI1, rows=rows)
    bath.commit_allocation()
    for _ in range(DRAWS):
        y_p = phi1.sample_skewed(1)[0].reshape(-1)
        s_p = bath.get_collision_step_term(y_p, nsamples, ip=PHI1).step_term
        eff_p.append(kish(s_p, 1.0 / phi1.skewed_log_prob(y_p).reshape(-1).exp()))
        y_r, rows = bath.draw_test_momenta(PHI1)
        y_r = y_r.reshape(-1)
        term = bath.get_collision_step_term(y_r, nsamples, ip=PHI1, rows=rows)
        w_r = term.row_weight  # None: the rows are p's own (backward_test_momenta false)
        if w_r is None:
            w_r = 1.0 / phi1.skewed_log_prob(y_r).reshape(-1).exp()
        eff_rows.append(kish(term.step_term, w_r))
        lny = torch.log(y_r).cpu().numpy()
        if rows is None:  # every row from p
            origin = np.zeros(lny.shape, dtype=int)
        else:
            empty, proc = rows.empty.cpu().numpy(), rows.proc.cpu().numpy()
            origin = np.where(empty, len(channels) + 1, proc + 1)
        for k in range(len(channels) + 2):
            counts[k] += np.histogram(lny[origin == k], LNY_EDGES)[0]
    out |= dict(
        rows=counts / (DRAWS * batchsize * np.diff(LNY_EDGES)),
        eff_p=np.asarray(eff_p),
        eff_rows=np.asarray(eff_rows),
    )
    return out, keys, channels


def main(out_path, *specs):
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)
    arrays, meta = {"lny_edges": LNY_EDGES}, {"snapshots": []}
    for spec in specs:
        run_dir, xs = spec.rsplit(":", 1)
        exp = BimodalExperiment.from_run(run_dir, {"gpus": int(torch.cuda.is_available())})
        for x in map(float, xs.split(",")):
            snap, keys, channels = snapshot(exp, x)
            tag = f"s{len(meta['snapshots'])}"
            arrays |= {f"{tag}_{k}": v for k, v in snap.items()}
            meta["snapshots"].append(
                dict(
                    tag=tag,
                    run=os.path.basename(os.path.normpath(run_dir)),
                    x=snap["x"],
                    processes=keys,
                    channels=channels,
                )
            )
            print(
                f"{tag} {meta['snapshots'][-1]['run']} x {snap['x']:.4g}: "
                f"eff p {snap['eff_p'].mean():.3f}, rows {snap['eff_rows'].mean():.3f}; "
                f"processes {keys}; channels {channels}"
            )
    provenance = dict(nbe_git_sha=git_sha(), nbe_source_hash=source_hash())
    arrays["meta"] = json.dumps(meta | dict(draws=DRAWS, y_grid=Y_GRID) | provenance)
    np.savez(out_path, **arrays)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
