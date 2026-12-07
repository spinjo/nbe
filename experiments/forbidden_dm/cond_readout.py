"""Y at the end (x_phys 5000) of a finished conditional march on a dense r grid, read from its saved state (paper/forbidden_dm.pdf:
the conditional line is the model itself, so it is read at as many r as the figure needs, not only at the run's
evaluation.num_r rows).

Rebuilds the run's experiment from its config.yaml on the CPU (no training, no bath sampling: MadNIS off, as the
readout needs no collision), loads states/state_run0.pt (particles + trajectory + march refs), restores the last
snapshot and calls the experiment's own readout (_append_readout) on num_r rows over r_bounds. The run's own rows
are a subset when (num_r - 1) is a multiple of (the run's num_r - 1); they must reproduce its yields.npz to 1e-10.

CUDA_VISIBLE_DEVICES= venv/bin/python -m experiments.forbidden_dm.cond_readout <run_dir> <out.npz> [num_r]
"""

import hashlib
import json
import math
import os
import sys

import numpy as np
import torch
from omegaconf import OmegaConf, open_dict

from experiments.forbidden_dm.experiment import ForbiddenDMExperiment

REPRO_TOL = 1e-10  # relative, the run's own rows against its yields.npz


def readout(run_dir, num_r):
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    with open_dict(cfg):
        cfg.gpus = 0
        cfg.save = False
        cfg.evaluation.num_r = int(num_r)
        cfg.collision.madnis.enabled = False
        cfg.collision.madnis.pretrain.enabled = False
    exp = ForbiddenDMExperiment(cfg)
    exp._init_backend()
    exp.init_physics_pre()
    exp.init_particles()
    exp.condition0 = exp.condition_prior.zeros(device=exp.device, dtype=exp.dtype)
    exp.init_physics_post()
    path = os.path.join(run_dir, "states", "state_run0.pt")
    state = torch.load(path, map_location="cpu", weights_only=False)
    bad = exp.trajectory.module.load_state_dict(state["particles"], strict=False)
    assert not bad.missing_keys and not bad.unexpected_keys, f"state/module mismatch: {bad}"
    exp.trajectory.load_state_dict(state["trajectory"])
    for key, value in (state.get("march_refs") or {}).items():
        setattr(exp, key, value)
    logx = exp.trajectory.logxs[-1]
    exp.trajectory.restore_nearest(logx)
    exp._append_readout(logx)
    with open(path, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    return (
        np.asarray(exp.r),
        np.asarray(exp.curves["Y"][-1]),
        float(exp.curves["x_phys"][-1]),
        md5,
        exp.cfg,
    )


def main(run_dir, out, num_r=501):
    from experiments.provenance import save_npz

    torch.set_default_dtype(torch.float64)
    r, Y, x_end, md5, cfg = readout(run_dir, num_r)
    with np.load(os.path.join(run_dir, "yields.npz"), allow_pickle=True) as d:
        r_run, Y_run, meta_run = d["r"], d["Y"][-1], json.loads(str(d["meta"]))
    idx = [int(np.argmin(np.abs(r - v))) for v in r_run]
    assert np.allclose(r[idx], r_run, rtol=0, atol=1e-12), (
        "the run's rows are not on the dense grid"
    )
    gap = float(np.abs(Y[idx] / Y_run - 1).max())
    print(
        f"{run_dir}: {len(r)} rows, x_phys {x_end:.6g}; the run's {len(r_run)} rows vs yields.npz max {gap:.2e}"
    )
    assert gap < REPRO_TOL, "the readout does not reproduce the run's own rows"
    meta = dict(
        meta_run,
        readout="experiments/forbidden_dm/cond_readout.py",
        readout_rows=len(r),
        state_md5=md5,
        repro_max=gap,
    )
    out_dir, name = out.rsplit("/", 1)
    data = dict(r=r, Y=Y[None, :], x_phys=np.array([x_end]), meta=json.dumps(meta))
    print("wrote", save_npz(out_dir, name.removesuffix(".npz"), data))
    assert math.isclose(x_end, float(np.load(os.path.join(run_dir, "yields.npz"))["x_phys"][-1]))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], *(int(v) for v in sys.argv[3:]))
