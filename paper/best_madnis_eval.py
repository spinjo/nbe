"""Per-sample moments of the phi phi <-> phi phi phi collision integrand at every committed step of a
best_madnis_run.py march, plain vs the flow the march had at t, for best_madnis.py. Needs a GPU.

Per (t, arm, process, chunk, p) the npz holds the sums of w, |w| and w^2 over one chunk of draws, w
the integrand of C[f](p) per sample; peak is the largest single w^2 per (t, arm, process, p).
"""

import argparse
import json
import os

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from experiments.best.experiment import BestThermalizationExperiment
from experiments.best.export import COLLISION_N_GRID, COLLISION_P_MAX, COLLISION_P_MIN

ARMS = ("plain", "tracking")
NSAMPLES = 2000  # per grid point and process
CHUNK = 200  # draws per call
SEED = 0
OUT = "paper/best_madnis/best_madnis.npz"


def load_experiment(run, config):
    """The run's experiment at its recorded trajectory; nothing is written."""
    cfg = OmegaConf.create(config)
    with open_dict(cfg):
        cfg.run_dir = run
        cfg.warm_start_idx = 0
        cfg.train = cfg.save = cfg.evaluate = cfg.plot = False
    exp = BestThermalizationExperiment(cfg)
    exp._init()
    exp.init_physics_pre()
    exp.init_particles()
    exp.condition0 = exp.condition_prior.zeros(device=exp.device, dtype=exp.dtype)
    exp.init_physics_post()
    exp._load_warm_state()
    return exp


@torch.no_grad()
def moments(proc, y1, E1, n_chunks, chunk):
    """((chunk, {sum w, sum |w|, sum w^2}, p), (p,) largest single w^2); non-finite w count as 0."""
    sums = []
    peak = torch.zeros_like(E1).squeeze(-1)
    for _ in range(n_chunks):
        w = proc.collision_contribution(chunk, y1=y1)["net"] / (2 * E1)
        w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
        sums.append(torch.stack([w.sum(-1), w.abs().sum(-1), w.square().sum(-1)]))
        peak = torch.maximum(peak, w.square().amax(-1))
    return torch.stack(sums).cpu().numpy(), peak.cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="e.g. runs/best_madnis/march")
    run = ap.parse_args().run
    n_chunks = NSAMPLES // CHUNK

    record = torch.load(os.path.join(run, "states", "flows.pt"), weights_only=False)
    exp = load_experiment(run, record["config"])
    flows, particle, bath = record["flows"], exp.particles[0], exp.bath
    times = exp.trajectory.logxs

    y = exp._log_grid(COLLISION_P_MIN, COLLISION_P_MAX, COLLISION_N_GRID)
    y1 = y.reshape(-1, 1)
    exp.trajectory.restore_nearest(0.0)
    bath.madnis.build(exp.device)
    procs, keys = bath.process_list, bath.process_keys()
    samplers = [proc.madnis for proc in procs]
    torch.manual_seed(SEED)

    sums = np.zeros((len(times), len(ARMS), len(procs), n_chunks, 3, len(y)))
    peak = np.zeros((len(times), len(ARMS), len(procs), len(y)))
    n_over_n0, e_over_e0 = [], []
    for i, t in enumerate(times):
        exp.trajectory.restore_nearest(t)
        particle.prepare(exp.condition0)
        n, e = particle.get_number_density().item(), particle.get_energy_density().item()
        n_over_n0.append(n), e_over_e0.append(e)
        particle.prepare(exp.condition0.expand(len(y), -1))
        E1 = particle.get_energy(y1)
        for a, arm in enumerate(ARMS):
            for k, (proc, key, sampler) in enumerate(zip(procs, keys, samplers, strict=True)):
                if arm == "plain":
                    proc.madnis = None
                else:
                    sampler._load(flows[t][key])
                    proc.madnis = sampler
                sums[i, a, k], peak[i, a, k] = moments(proc, y1, E1, n_chunks, CHUNK)

    meta = dict(
        run=os.path.relpath(run),
        nsamples={arm: NSAMPLES for arm in ARMS},
        arms=ARMS,
        process_keys=keys,
        timing=record["timing"],
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(
        OUT,
        t=np.asarray(times),
        p=y.cpu().numpy(),
        sums=sums,
        peak=peak,
        n_over_n0=np.asarray(n_over_n0) / n_over_n0[0],
        e_over_e0=np.asarray(e_over_e0) / e_over_e0[0],
        meta=json.dumps(meta),
    )


if __name__ == "__main__":
    main()
