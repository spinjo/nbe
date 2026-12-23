"""thermalisation_madnis.npz for thermalisation_madnis.py: the MC error and unweighting efficiency
of the phi phi <-> phi phi phi collision integral at every committed step of a march.py run, plain
vs the flow the march had at t. Needs a GPU.

With w the integrand of C[f](p) per sample and N draws per process and arm: sigma = int p^2
sqrt(sum_k Var(w_k)) dp over the processes k, and eff = <w>/w_max of the processes as one MC at the
equal split, w_max the largest draw per p, averaged over p with the weight p^2 sum_k E|w_k|.
sampling holds the sampling wall (s) per (process, arm). wall holds the march's wall (s) of the
whole step, of the collision term and of the flow training between neighbouring evaluated steps,
from the run's telemetry, its start-up step left out.
"""

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from experiments.thermalisation.experiment import ThermalisationExperiment  # noqa: E402
from experiments.thermalisation.export import COLLISION_N_GRID, COLLISION_P_MIN  # noqa: E402

RUN = "runs/reproduce1/thermalisation_2to3_pin_NE"

ARMS = ("plain", "tracking")
NSAMPLES = 2000  # per grid point and process
CHUNK = 200  # draws per call
SEED = 0
OUT = "paper/thermalisation_madnis"


def march_wall(run, edges):
    """(edge, {step, collision, training}) wall of the run's march between consecutive edges in t,
    step 0 left out."""
    tel = np.load(os.path.join(run, "plots_0", "telemetry.npz"))
    cols = [tel[f"step/{k}"] for k in ("wall_dt", "wall_coll", "wall_train")]
    return np.stack(
        [np.diff(np.interp(edges, tel["clock"], np.cumsum(c) - c[0])) for c in cols], -1
    )


@torch.no_grad()
def moments(proc, y1, E1, n_chunks, chunk):
    """(({sum w, sum |w|, sum w^2}, p), (p,) largest single w^2); non-finite w count as 0."""
    sums = 0.0
    peak = torch.zeros_like(E1).squeeze(-1)
    for _ in range(n_chunks):
        w = proc.collision_contribution(chunk, y1=y1)["net"] / (2 * E1)
        w = torch.where(torch.isfinite(w), w, torch.zeros_like(w))
        sums = sums + torch.stack([w.sum(-1), w.abs().sum(-1), w.square().sum(-1)])
        peak = torch.maximum(peak, w.square().amax(-1))
    return sums.cpu().numpy(), peak.cpu().numpy()


def reduce(p, sums, peak):
    """(sigma, eff) per (T, arm) from sums (T, arm, process, 3, p), peak (T, arm, process, p)."""

    def moment(f):
        return np.trapezoid(p**2 * f, p, axis=-1)

    mean, mean_abs, mean_sq = np.moveaxis(sums / NSAMPLES, 3, 0)
    sigma = moment(np.sqrt((mean_sq - mean**2).sum(axis=2)))
    total = mean_abs.sum(axis=2)
    eff = total / (sums.shape[2] * np.sqrt(peak).max(axis=2))
    weight = p**2 * total
    return sigma, (weight * eff).sum(-1) / weight.sum(-1)


def main():
    n_chunks = NSAMPLES // CHUNK

    record = torch.load(os.path.join(RUN, "states", "flows.pt"), weights_only=False)
    exp = ThermalisationExperiment.from_run(RUN, {"gpus": -1})
    flows, particle, bath = record["flows"], exp.particles[0], exp.bath
    times = exp.trajectory.logxs

    y = exp._log_grid(COLLISION_P_MIN, exp.cfg.evaluation.collision_p_max, COLLISION_N_GRID)
    y1 = y.reshape(-1, 1)
    exp.trajectory.restore_nearest(0.0)
    bath.madnis.build(exp.device)
    procs, keys = bath.process_list, bath.process_keys()
    samplers = [proc.madnis for proc in procs]
    torch.manual_seed(SEED)

    sums = np.zeros((len(times), len(ARMS), len(procs), 3, len(y)))
    peak = np.zeros((len(times), len(ARMS), len(procs), len(y)))
    for i, t in enumerate(times):
        exp.trajectory.restore_nearest(t)
        particle.prepare(exp.condition0.expand(len(y), -1))
        E1 = particle.get_energy(y1)
        for a, arm in enumerate(ARMS):
            for k, (proc, key, sampler) in enumerate(zip(procs, keys, samplers, strict=True)):
                if arm == "plain":
                    proc.madnis = None
                else:  # each channel's flow from its key (MadnisFlows.state_dict)
                    for c, flow in enumerate(sampler.flows):
                        if flow is not None:
                            flow.load_state_dict(flows[t][bath.madnis._channel_key(key, c)])
                    proc.madnis = sampler
                sums[i, a, k], peak[i, a, k] = moments(proc, y1, E1, n_chunks, CHUNK)

    t = np.asarray(times)
    wall = march_wall(RUN, np.concatenate([[-np.inf], (t[1:] + t[:-1]) / 2, [np.inf]]))
    sigma, eff = reduce(y.cpu().numpy(), sums, peak)
    timing = record["timing"]
    os.makedirs(OUT, exist_ok=True)
    np.savez_compressed(
        f"{OUT}/thermalisation_madnis.npz",
        t=t,
        sigma=sigma,
        eff=eff,
        wall=wall,
        sampling=np.array([[timing[k]["plain_s"], timing[k]["flow_s"]] for k in keys]),
    )


if __name__ == "__main__":
    main()
