"""rho's sampling diagnostics at committed steps of finished bimodal marches (impl/bimodal-decay-rho-2to3.md S5),
from the saved trajectory, no march: on a log y grid of Ns rows, f and each process's gain and loss over H
(Bath.get_collision_breakdown); the outer rows by origin (p, a reverse channel, empty) from DRAWS draws of
Bath.draw_outer; and the Kish efficiency of the step-term row sum, (sum |s w|)^2 / (N sum (s w)^2), s the step term
at the rows, w their 1/density, for rows from p alone and for the half-reverse rows the march uses.

  CUDA_VISIBLE_DEVICES= venv/bin/python -m experiments.bimodal.diagnostics <out.npz> <run_dir>:<x>,<x>... ...
"""

import json
import math
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from experiments.provenance import git_sha, source_hash

from .bath import RHO
from .experiment import BimodalExperiment

Y_GRID = (-2.0, 3.5)  # log10 y of the breakdown grid (Ns points)
LNY_EDGES = np.linspace(math.log(1e-3), math.log(1e4), 141)  # row histograms per unit ln y
DRAWS = 20  # draw_outer calls per snapshot


def load(run_dir):
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    with open_dict(cfg):
        cfg.gpus = 0
        cfg.save = False
    exp = BimodalExperiment(cfg)
    exp._init_backend()
    exp.init_physics_pre()
    exp.init_particles()
    exp.condition0 = exp.condition_prior.zeros(device=exp.device, dtype=exp.dtype)
    exp.init_physics_post()
    state = torch.load(
        os.path.join(run_dir, "states", "state_run0.pt"), map_location="cpu", weights_only=False
    )
    bad = exp.trajectory.module.load_state_dict(state["particles"], strict=False)
    assert not bad.missing_keys and not bad.unexpected_keys, bad
    exp.trajectory.load_state_dict(state["trajectory"])
    return exp


def kish(s, w):
    v = (s * w).abs()
    return float(v.sum() ** 2 / (v.numel() * v.square().sum()))


@torch.no_grad()
def snapshot(exp, x):
    bath, rho = exp.bath, exp.particles[RHO]
    logx = exp.trajectory.params.restore_nearest(math.log(x))
    ns, nsamples = int(exp.cfg.training.batchsize), int(exp.cfg.evaluation.nsamples)
    for p in bath.particles:
        p.set_logx(logx)
        p.prepare(exp.condition0.expand(ns, -1))
    y = torch.logspace(*Y_GRID, ns, dtype=exp.dtype, device=exp.device)
    total, per = bath.get_collision_breakdown(y, nsamples, ip=RHO)
    keys = list(per)
    out = dict(
        x=math.exp(logx),
        y=y.numpy(),
        f=rho.get_f(y.unsqueeze(-1)).reshape(-1).numpy(),
        net=total.net.reshape(-1).numpy(),
        net_std=total.net_std.reshape(-1).numpy(),
        gain=np.stack([per[k].gain.reshape(-1).numpy() for k in keys]),
        loss=np.stack([per[k].loss.reshape(-1).numpy() for k in keys]),
        gain_std=np.stack([per[k].gain_std.reshape(-1).numpy() for k in keys]),
        loss_std=np.stack([per[k].loss_std.reshape(-1).numpy() for k in keys]),
    )
    channels = [repr(p) for p in bath._reverse_channels(RHO)]
    counts = np.zeros((len(channels) + 2, len(LNY_EDGES) - 1))  # p, channels..., empty
    eff_p, eff_rows = [], []
    for _ in range(DRAWS):
        y_p = rho.sample_outer(1)[0].reshape(-1)
        s_p = bath.get_collision_step_term(y_p, nsamples, ip=RHO).step_term
        eff_p.append(kish(s_p, 1.0 / rho.outer_log_prob(y_p).reshape(-1).exp()))
        y_r, rows = bath.draw_outer(RHO)
        y_r = y_r.reshape(-1)
        term = bath.get_collision_step_term(y_r, nsamples, ip=RHO, rows=rows)
        eff_rows.append(kish(term.step_term, term.row_weight))
        lny = torch.log(y_r).numpy()
        origin = np.where(rows.empty.numpy(), len(channels) + 1, rows.proc.numpy() + 1)
        for k in range(len(channels) + 2):
            counts[k] += np.histogram(lny[origin == k], LNY_EDGES)[0]
    out |= dict(
        rows=counts / (DRAWS * ns * np.diff(LNY_EDGES)),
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
        exp = load(run_dir)
        for x in map(float, xs.split(",")):
            snap, keys, channels = snapshot(exp, x)
            tag = f"s{len(meta['snapshots'])}"
            arrays |= {f"{tag}_{k}": v for k, v in snap.items()}
            meta["snapshots"].append(
                dict(
                    tag=tag,
                    run=os.path.basename(os.path.normpath(run_dir)),
                    x_target=x,
                    x=snap["x"],
                    processes=keys,
                    channels=channels,
                )
            )
            print(
                f"{tag} {meta['snapshots'][-1]['run']} x {snap['x']:.4g}: eff p {snap['eff_p'].mean():.3f}, "
                f"rows {snap['eff_rows'].mean():.3f}; processes {keys}; channels {channels}"
            )
    arrays["meta"] = json.dumps(
        meta
        | dict(draws=DRAWS, y_grid=Y_GRID, beans_git_sha=git_sha(), beans_source_hash=source_hash())
    )
    np.savez(out_path, **arrays)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(*sys.argv[1:])
