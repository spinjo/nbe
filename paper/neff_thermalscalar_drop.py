"""neff_thermalscalar/neff_thermalscalar.npz for neff_thermalscalar.py, from one finished
neff_thermalscalar_cond run.

The march reports N_eff on the coarse evaluation grid (evaluation.num_masses x num_r). The figure
draws one cell per point, so this re-reads the saved end-of-march state (states/state_run0.pt) on a
finer grid, with the run's own config.yaml. --verify re-reads on the run's own grid instead and
compares with the npz the run wrote.
"""

import argparse
import json
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from run import EXPERIMENTS  # noqa: E402

OUT = "paper/neff_thermalscalar/neff_thermalscalar.npz"
NUM_MASSES, NUM_R = 201, 101
CHUNK = 2000  # points per batch; bounds the peak memory


def load_experiment(run_dir, num_masses, num_r):
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    with open_dict(cfg):
        cfg.evaluation.num_masses = num_masses
        cfg.evaluation.num_r = num_r
        cfg.evaluation.march_npz_dir = None
        cfg.run_dir = run_dir
        cfg.warm_start_idx = 0
        cfg.run_idx = 0
        cfg.save = cfg.train = cfg.evaluate = cfg.plot = False
    exp = EXPERIMENTS[cfg.exp_type](cfg)
    exp._init()
    exp.init_physics_pre()
    exp.init_particles()
    exp.condition0 = exp.condition_prior.zeros(device=exp.device, dtype=exp.dtype)
    exp.init_physics_post()
    exp._load_warm_state()
    for p in (exp.electron, exp.photon, *exp.particles):
        p.set_logx(max(exp.trajectory.logxs))
    return exp


def read_out(exp):
    conditions, neff = exp.eval_conditions, []
    with torch.no_grad():
        for i in range(0, len(conditions), CHUNK):
            exp.eval_conditions = conditions[i : i + CHUNK]
            neff += exp._endpoint_neff()
    exp.eval_conditions = conditions
    return dict(m_phi=np.array(exp.eval_masses), r=np.array(exp.eval_r), neff=np.array(neff))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir", help="e.g. runs/neff_thermalscalar")
    ap.add_argument("run", help="run_name inside exp_dir")
    ap.add_argument("--verify", action="store_true")
    args = ap.parse_args()

    run_dir = os.path.join(args.exp_dir, args.run)
    if args.verify:
        march = np.load(os.path.join(args.exp_dir, "npz", f"{args.run}.npz"))
        num_r = len(np.unique(march["r_by_point"].round(9)))
        d = read_out(load_experiment(run_dir, len(march["m_phi"]) // num_r, num_r))
        diff = np.abs(d["neff"] - march["neff_by_mass"]).max()
        print(f"max |N_eff - march npz| = {diff:.1e}")
        return

    d = read_out(load_experiment(run_dir, NUM_MASSES, NUM_R))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(OUT, **d, meta=json.dumps(dict(run=run_dir, num_masses=NUM_MASSES, num_r=NUM_R)))


if __name__ == "__main__":
    main()
