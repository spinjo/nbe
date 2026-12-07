"""N_B-L(z_end) of a finished conditional march over K on a dense K grid, read from its saved
final weights by the experiment's own readout. dense = m (num_K + 1) - 1 puts every m-th dense row
on one of the run's eval rows, which must reproduce its curves.npz.

  CUDA_VISIBLE_DEVICES= venv/bin/python -m experiments.vanilla_leptogenesis.cond_readout \
      <run_dir> <out.npz> [m]
"""

import hashlib
import json
import math
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from experiments.provenance import save_npz
from experiments.vanilla_leptogenesis import amplitudes as amp
from experiments.vanilla_leptogenesis.experiment import LeptoExperiment

REPRO_TOL = 1e-10  # relative, the run's own rows against its curves.npz
# keys fixed in code on 11-29 (bath.bl_factor: a class constant); runs saved before carry them
FIXED = {"bath.scatterings": True, "bath.bl_factor": 2.0, "model.m_gev": amp.M1_GEV}


@torch.no_grad()
def readout(run_dir, dense):
    """(K, N_B-L) on the dense eval rows at the march's last commit z_end, z_end, state md5."""
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    with open_dict(cfg):
        cfg.run_dir, cfg.gpus, cfg.evaluation.num_K = run_dir, 0, int(dense)
        cfg.save = cfg.plot = cfg.train = cfg.evaluate = False
        for key, value in FIXED.items():
            group, name = key.split(".")
            if name in cfg[group]:
                if cfg[group][name] != value:
                    raise SystemExit(f"{run_dir}: {key} = {cfg[group][name]}, the code fixes {value}")
                del cfg[group][name]
    exp = LeptoExperiment(cfg)
    exp._init_experiment()
    exp._init_backend()
    exp.init_physics_pre()
    exp.init_particles()
    exp.condition0 = exp.condition_prior.zeros(device=exp.device, dtype=exp.dtype)
    exp.init_physics_post()
    exp._load_warm_state()
    logx = exp.trajectory.logxs[-1]
    exp._record_curves(logx)
    k = exp._row_couplings()["K"](exp.eval_conditions).reshape(-1).cpu().numpy()
    with open(os.path.join(run_dir, "states", "state_run0.pt"), "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    return k, np.asarray(exp.curves["N_BL_rows"][-1]), math.exp(logx), md5


def main(run_dir, out, m=10):
    torch.set_default_dtype(torch.float64)
    with np.load(os.path.join(run_dir, "curves.npz")) as d:
        z, k_run, bl_run = d["z"], d["K_rows"], d["N_BL_rows"][-1]
        meta_run = json.loads(str(d["meta"]))
    k, bl, z_end, md5 = readout(run_dir, m * (len(k_run) + 1) - 1)
    own = slice(m - 1, None, m)
    if not (math.isclose(z_end, z[-1], rel_tol=1e-12) and np.allclose(k[own], k_run, rtol=1e-12)):
        raise SystemExit(f"{run_dir}: z_end {z_end} vs {z[-1]}, or its rows are off the dense grid")
    gap = float(np.abs(bl[own] / bl_run - 1).max())
    print(f"{run_dir}: {len(k)} rows at z_end {z_end:.4f}; the run's rows vs curves.npz {gap:.1e}")
    if not gap < REPRO_TOL:
        raise SystemExit("the readout does not reproduce the run's own rows")
    meta = dict(meta_run, readout="experiments/vanilla_leptogenesis/cond_readout.py", state_md5=md5)
    data = dict(K_dense=k, N_BL_dense=bl, z_end=z_end, meta=json.dumps(meta))
    out_dir, name = os.path.split(out)
    print("wrote", save_npz(out_dir, name.removesuffix(".npz"), data))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(v) for v in sys.argv[3:]))
