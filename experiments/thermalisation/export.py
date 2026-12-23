"""Paper npz records: BEST Fig-2 collision curves and coupling.pdf's march curves."""

import json
import os

import numpy as np

from experiments.logger import LOGGER
from experiments.provenance import run_meta, save_npz

# with evaluation.collision_p_max 20, the grid of the BEST reference curves element-wise
COLLISION_P_MIN = 0.1
COLLISION_N_GRID = 100


def save_collision_npz(experiment, curves, drawn_nsamples, wall_s):
    """One npz per curve into base_dir/evaluation.collision_npz_dir, if that is set; curves are
    keyed by name (analytic) or MC budget."""
    cfg = experiment.cfg
    npz_dir = cfg.evaluation.collision_npz_dir
    if not cfg.save or not npz_dir:
        return
    meta_common = dict(
        run_meta(cfg, device=experiment.device, wall_s=wall_s),
        p_min=COLLISION_P_MIN,
        p_max=float(cfg.evaluation.collision_p_max),
        mass=float(experiment.particles[0].get_mass().mean()),
        coupling=float(cfg.model.coupling),
        f0="1/(1+exp((p-3)/2))",
        M_squared="coupling**2",
    )
    out_dir = os.path.join(cfg.base_dir, npz_dir)
    prefix = cfg.evaluation.collision_npz_prefix
    for key, curve in curves.items():
        arrays = {
            "p": np.asarray(curve["y"], dtype=float),
            "C": np.asarray(curve["net"], dtype=float),
        }
        if "net_std" in curve:
            arrays["C_std"] = np.asarray(curve["net_std"], dtype=float)
        meta = dict(meta_common, n_grid=len(arrays["p"]))
        if isinstance(key, str):
            name = f"{prefix}_{key}"
        else:
            name = f"{prefix}_n{int(key)}"
            meta.update(nsamples=int(key), nsamples_drawn=drawn_nsamples[key])
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(f"Wrote collision npz {save_npz(out_dir, name, arrays)}")


def save_coupling_npz(cfg, plot_path, **arrays):
    """plot_path/coupling.npz: coupling.pdf's curves."""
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
