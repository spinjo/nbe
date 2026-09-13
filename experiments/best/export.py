"""Paper npz records: BEST Fig-2 collision curves and coupling.pdf's march curves."""

import json
import os

import numpy as np

from experiments.logger import LOGGER
from experiments.provenance import run_meta, save_npz

# must match paper/best_baseline.py's grid element-wise, so the paper figure never interpolates
COLLISION_P_MIN = 0.1
COLLISION_P_MAX = 20.0
COLLISION_N_GRID = 100


def is_analytic(key):
    """Analytic curves are keyed by name, MC curves by the sample count they were drawn at."""
    return isinstance(key, str)


def save_collision_npz(experiment, drawn_nsamples, wall_s):
    """One npz per collision curve into base_dir/evaluation.collision_npz_dir, if that is set."""
    cfg = experiment.cfg
    npz_dir = cfg.evaluation.collision_npz_dir
    if not cfg.save or not npz_dir:
        return
    meta_common = dict(
        run_meta(
            cfg,
            f"beans experiments/best, config {cfg.exp_name}",
            device=experiment.device,
            wall_s=wall_s,
        ),
        p_min=COLLISION_P_MIN,
        p_max=COLLISION_P_MAX,
        mass=float(experiment.particles[0].get_mass().mean()),
        coupling=float(cfg.model.coupling),
        f0="1/(1+exp((p-3)/2))",
        M_squared="coupling**2",
        pretrain_rel_l2=experiment.pretrain_rel_l2,  # the size of beans' IC mismatch
    )
    out_dir = os.path.join(cfg.base_dir, npz_dir)
    prefix = cfg.evaluation.collision_npz_prefix
    for key, curve in experiment.collision_data.items():
        arrays = {
            name: np.asarray(curve[src], dtype=float)
            for name, src in (("p", "y"), ("C", "net"), ("C_std", "net_std"))
            if src in curve
        }
        meta = dict(meta_common, n_grid=len(arrays["p"]))
        if is_analytic(key):
            name = f"{prefix}_{key}"
        else:
            name = f"{prefix}_n{int(key)}"
            meta.update(nsamples=int(key), nsamples_drawn=drawn_nsamples[key])
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(f"Wrote collision npz {save_npz(out_dir, name, arrays)}")


def save_coupling_npz(cfg, plot_path, **arrays):
    """plot_path/coupling.npz: coupling.pdf's curves plus the meta paper/best_evolution.py reads."""
    meta = dict(
        exp_type=cfg.exp_type,
        exp_name=cfg.exp_name,
        seed=cfg.seed,
        mass=cfg.model.mass,
        log_coupling_width=cfg.model.log_coupling_width,
        t_max=cfg.evolution.t_max,
        batchsize=cfg.training.batchsize,
        nsamples=cfg.collision.nsamples,
        accumulate_nsamples=cfg.collision.accumulate_nsamples,
    )
    save_npz(plot_path, "coupling", dict(arrays, meta=json.dumps(meta)))
