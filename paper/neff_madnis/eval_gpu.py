"""neff_madnis.npz and timing.npz for neff_madnis.py. Relative Monte Carlo error of each neutrino's
collision step term along the neff_precision march, plain vs the flows the march had at x.

At N_STEPS steps uniform in log x, the run's f and flows are restored and both arms draw the march's
N samples on the same test momenta y with weight w = y^2/q, plain without the flows. sigma is sum_y
std w over sum_y |step term| w, the in-march meter, with N split over the processes as the march's
allocator converges to, N_p ~ sigma_p. eff is <|W|>/max|W| of the step term as one MC at N split
equally over the processes, W = K w_k, averaged over y with weight <|W|> w, on the same draws as
sigma. wall holds the march's wall (s) of the whole step, of the collision term and of the flow
training between neighbouring evaluated steps, from the run's telemetry, its start-up step left out.
With --timing (GPU), timing.npz instead holds the wall (s) of one draw of every neutrino's step term
per arm at the march's batch, at TIMING_STEPS of the steps; the paper's is from an A30.
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from experiments.neff.experiment import NeffATAOExperiment  # noqa: E402

RUN = "runs/reproduce1/neff_precision"
OUT = "paper/neff_madnis"

ARMS = ("plain", "flow")
BATCH = 200  # test momenta per draw
TIMING_STEPS = 8
TIMING_REPEATS = 3
REPEATS = 2
N_STEPS = 64
SEED = 0


def march_wall(run, edges):
    """(edge, {step, collision, training}) wall of the run's march between consecutive edges in
    log x, step 0 left out."""
    tel = np.load(os.path.join(run, "plots_0", "telemetry.npz"))
    logx = np.log(tel["clock"])  # each step's end
    cols = [tel[f"step/{k}"] for k in ("wall_dt", "wall_coll", "wall_train")]
    return np.stack([np.diff(np.interp(edges, logx, np.cumsum(c) - c[0])) for c in cols], -1)


@torch.no_grad()
def draw(bath, ip, y1, nsamples):
    """(K, B, nsamples // K) samples of the step term per process, the test-momentum weight (B,)."""
    particle, procs = bath.particles[ip], bath.process_list_by_particle[ip]
    y = y1.reshape(-1)
    E1 = particle.get_energy(y1)
    H = bath.get_hubble().reshape(-1, 1)
    n_p = nsamples // len(procs)
    raws = torch.stack(
        [proc.collision_contribution(n_p, y1=y1)["net"] / (2 * E1) / H for proc in procs]
    )
    w = y**2 / particle.skewed_log_prob(y).exp()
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


@torch.no_grad()
def sampling_wall(bath, nsamples):
    """Wall (s) of one draw of every neutrino's step term at the prepared batch."""
    ys = [bath.particles[ip].sample_skewed(1)[0].reshape(-1, 1) for ip in bath.nu_ips]
    for ip, y1 in zip(bath.nu_ips, ys, strict=True):  # warm-up
        draw(bath, ip, y1, nsamples)
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(TIMING_REPEATS):
        for ip, y1 in zip(bath.nu_ips, ys, strict=True):
            draw(bath, ip, y1, nsamples)
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / TIMING_REPEATS


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--timing", action="store_true", help="the sampling wall only, on the GPU")
    args = ap.parse_args()

    exp = NeffATAOExperiment.from_run(RUN, {"gpus": -1})
    bath, trajectory = exp.bath, exp.trajectory
    logxs = trajectory.flows.logxs
    grid = np.linspace(logxs[0], logxs[-1], N_STEPS)
    steps = sorted({min(logxs, key=lambda lx: abs(lx - g)) for g in grid})
    nsamples = int(exp.cfg.collision.nsamples)

    def restore(logx, batch):
        trajectory.restore_nearest(logx)
        trajectory.flows.restore_nearest(logx)
        cond = exp.condition0.expand(batch, -1)
        for particle in bath.particles:
            particle.set_logx(logx)
            particle.prepare(cond)

    restore(steps[0], BATCH)
    bath.madnis.build(exp.device)
    flows = [proc.madnis for proc in bath.process_list]

    def use(arm):
        for proc, flow in zip(bath.process_list, flows, strict=True):
            proc.madnis = flow if arm == "flow" else None

    torch.manual_seed(SEED)
    os.makedirs(OUT, exist_ok=True)
    if args.timing:
        batch = int(exp.cfg.training.batchsize)  # the march's batch
        timed = steps[:: len(steps) // TIMING_STEPS]
        sampling = np.zeros((len(timed), len(ARMS)))
        for i, logx in enumerate(timed):
            restore(logx, batch)
            for a, arm in enumerate(ARMS):
                use(arm)
                sampling[i, a] = sampling_wall(bath, nsamples)
        np.savez_compressed(f"{OUT}/timing.npz", sampling=sampling)
        return

    sigma = np.zeros((len(steps), len(ARMS), REPEATS, len(bath.nu_ips)))
    eff = np.zeros_like(sigma)
    for i, logx in enumerate(steps):
        restore(logx, BATCH)
        for j, ip in enumerate(bath.nu_ips):
            particle = bath.particles[ip]
            for r in range(REPEATS):
                y1 = particle.sample_skewed(1)[0].reshape(-1, 1)
                for a, arm in enumerate(ARMS):
                    use(arm)
                    raws, w = draw(bath, ip, y1, nsamples)
                    sigma[i, a, r, j] = sigma_rel(raws, w, nsamples)
                    eff[i, a, r, j] = unweighting(raws, w, nsamples)

    lx = np.asarray(steps)
    wall = march_wall(RUN, np.concatenate([[-np.inf], (lx[1:] + lx[:-1]) / 2, [np.inf]]))
    np.savez_compressed(f"{OUT}/neff_madnis.npz", x=np.exp(steps), sigma=sigma, eff=eff, wall=wall)


if __name__ == "__main__":
    main()
