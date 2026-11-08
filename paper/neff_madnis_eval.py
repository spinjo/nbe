"""Relative Monte Carlo error of each neutrino's collision step term along a neff_precision march
with save_madnis_trajectory=true, plain vs the flows the march had at x, for neff_madnis.py.

At N_STEPS steps uniform in log x, the run's f and flows are restored and both arms draw on the same
outer momenta y with weight w = tilt/q. sigma is sum_y std w over sum_y |step term| w, the in-march
meter, with each arm's inner budget split over the processes as the march's allocator converges to,
N_p ~ sigma_p. eff is <|W|>/max|W| of the step term as one MC at N_EFF draws split equally over the
processes, W = K w_k, averaged over y with weight <|W|> w, on the same draws as sigma. The run is
python run.py -cn neff_precision seed=0 exp_name=neff_madnis run_name=march \
    save_madnis_trajectory=true
"""

import argparse
import json
import os

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from beans.particle import tilt_weight
from experiments.neff.experiment import NeffATAOExperiment

ARMS = ("plain", "flow")
PLAIN_NSAMPLES = 4000  # neff_precision without MadNIS
N_EFF = 400  # both arms, the flow arm's budget
BATCH = 200  # outer momenta per draw
REPEATS = 2
N_STEPS = 64
SEED = 0
SPECIES = ("nu_1", "nu_2", "nu_3")
OUT = "paper/neff_madnis/neff_madnis.npz"


def load_experiment(run):
    """The run's experiment with its recorded f and flow trajectories; nothing is written."""
    cfg = OmegaConf.load(os.path.join(run, "config.yaml"))
    with open_dict(cfg):
        cfg.run_dir = run
        cfg.warm_start_idx = 0
        cfg.train = cfg.save = cfg.evaluate = cfg.plot = False
    exp = NeffATAOExperiment(cfg)
    exp._init()
    exp.init_physics_pre()
    exp.init_particles()
    exp.condition0 = exp.condition_prior.zeros(device=exp.device, dtype=exp.dtype)
    exp.init_physics_post()
    exp._load_warm_state()
    return exp


@torch.no_grad()
def draw(bath, ip, y1, nsamples):
    """(K, B, nsamples // K) samples of the step term per process, and the outer weight w (B,)."""
    particle, procs = bath.particles[ip], bath.process_list_by_particle[ip]
    y = y1.reshape(-1)
    E1 = particle.get_energy(y1)
    H = bath.get_hubble().reshape(-1, 1)
    n_p = nsamples // len(procs)
    raws = torch.stack(
        [proc.collision_contribution(n_p, y1=y1)["net"] / (2 * E1) / H for proc in procs]
    )
    w = tilt_weight(y**2, E1.reshape(-1), particle.g_power) / particle.outer_log_prob(y).exp()
    return raws, w


def sigma_rel(raws, w, nsamples):
    """sigma of the step term at the per-process split N_p ~ sigma_p."""
    mean, sd = raws.mean(-1), raws.std(-1)  # sd per sample
    share = (w * sd).square().sum(-1).sqrt()
    live = share > 0  # a process that vanishes here, e.g. annihilation below threshold
    var = (sd[live].square() / (share[live, None] / share.sum() * nsamples)).sum(0)
    return float((w * var.sqrt()).sum() / (w * mean.sum(0)).abs().sum())


def unweighting(raws, w, nsamples):
    """<|W|>/max|W| over the first nsamples // K draws of each live process."""
    a = raws.abs()
    a = a[a.flatten(1).amax(-1) > 0, :, : nsamples // len(raws)]
    mean, peak = a.mean(-1).sum(0), len(a) * a.amax(-1).amax(0)  # <|W|>, max|W| per y
    return float(
        (w * mean.square() / peak.clamp(min=torch.finfo(peak.dtype).tiny)).sum() / (w * mean).sum()
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run", help="e.g. runs/neff_madnis/march")
    run = ap.parse_args().run

    exp = load_experiment(run)
    bath, trajectory = exp.bath, exp.trajectory
    logxs = trajectory.flows.logxs
    grid = np.linspace(logxs[0], logxs[-1], N_STEPS)
    steps = sorted({min(logxs, key=lambda lx: abs(lx - g)) for g in grid})
    nsamples = {"plain": PLAIN_NSAMPLES, "flow": int(exp.cfg.collision.nsamples)}
    cond = exp.condition0.expand(BATCH, -1)

    def restore(logx):
        trajectory.restore_nearest(logx)
        for particle in bath.particles:
            particle.set_logx(logx)
            particle.prepare(cond)

    restore(steps[0])
    bath.madnis.build(exp.device)
    flows = [proc.madnis for proc in bath.process_list]
    torch.manual_seed(SEED)

    sigma = np.zeros((len(steps), len(ARMS), REPEATS, len(SPECIES)))
    eff = np.zeros_like(sigma)
    for i, logx in enumerate(steps):
        restore(logx)
        trajectory.flows.restore_nearest(logx)
        for j, ip in enumerate(bath.nu_ips):
            particle = bath.particles[ip]
            for r in range(REPEATS):
                y1 = particle.sample_outer(1)[0].reshape(-1, 1)
                for a, arm in enumerate(ARMS):
                    for proc, flow in zip(bath.process_list, flows, strict=True):
                        proc.madnis = flow if arm == "flow" else None
                    raws, w = draw(bath, ip, y1, nsamples[arm])
                    sigma[i, a, r, j] = sigma_rel(raws, w, nsamples[arm])
                    eff[i, a, r, j] = unweighting(raws, w, N_EFF)

    meta = dict(
        run=os.path.relpath(run), arms=ARMS, nsamples=nsamples, n_eff=N_EFF, species=SPECIES
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, x=np.exp(steps), sigma=sigma, eff=eff, meta=json.dumps(meta))


if __name__ == "__main__":
    main()
