"""Paper artefacts: the BEST Fig-2 collision curves (one npz per curve, read by
paper/best_collision.py) and coupling.pdf's march curves (coupling.npz, read by
paper/best_evolution.py).

The collision format is paper/best_baseline.py's -- the official BEST solver's own output, the
source of truth here: float64 arrays p, C, C_std and a JSON string meta. The semi-analytical
curves omit C_std; their error is deterministic quadrature truncation, not a 1-sigma MC error.
"""

import json
import os
from pathlib import Path

import numpy as np

from beans.logger import LOGGER
from experiments.npz import save_npz
from experiments.provenance import git_sha, run_meta

# BEST Fig 2 (right/massive panel), on a subrange of the paper's q in [0.1, 50] (arXiv: 2603.28848
# Sec. V.A) -- beyond y ~ 20 the rate is ~1e-11 of its peak. Must match Q_MIN/P_MAX/N_GRID in
# paper/best_baseline.py element-wise, so the paper figure never interpolates.
COLLISION_P_MIN = 0.1
COLLISION_P_MAX = 20.0
COLLISION_N_GRID = 100


def is_analytic(key):
    """Analytic curves are keyed by name, MC curves by the sample count they were drawn at."""
    return isinstance(key, str)


def _f64(x):
    return np.asarray(x.detach().cpu().numpy(), dtype=float)  # the format contract is float64


def save_collision_npz(experiment, drawn_nsamples, wall_s):
    """Write one npz per _eval_collision curve into evaluation.collision_npz_dir, relative to
    base_dir; no-op when the key is null. drawn_nsamples is what each MC budget actually drew."""
    cfg = experiment.cfg
    npz_dir = cfg.evaluation.collision_npz_dir
    if not cfg.save or not experiment.is_master or not npz_dir or not experiment.collision_data:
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
        n_grid=COLLISION_N_GRID,
        mass=float(experiment.particles[0].get_mass().mean()),
        coupling=float(cfg.model.coupling),
        f0="1/(1+exp((p-3)/2))",
        M_squared="coupling**2",
        # the relative L2 of beans' learned fit to f0, i.e. the size of its IC mismatch
        pretrain_rel_l2=experiment.pretrain_rel_l2,
    )
    out_dir = os.path.join(cfg.base_dir, npz_dir)
    # the prefix keeps one process' file set apart from another's in the shared output directory
    prefix = cfg.evaluation.collision_npz_prefix
    for key, curve in experiment.collision_data.items():
        arrays = {"p": _f64(curve["y"]), "C": _f64(curve["net"])}
        if is_analytic(key):
            # n_grid off the array: analytic_dense lives on its own denser grid
            name, meta = f"{prefix}_{key}", dict(meta_common, n_grid=len(arrays["p"]))
        else:
            name = f"{prefix}_n{int(key)}"
            arrays["C_std"] = _f64(curve["net_std"])
            meta = dict(meta_common, nsamples=int(key), nsamples_drawn=drawn_nsamples[key])
        arrays["meta"] = json.dumps(meta)
        LOGGER.info(f"Wrote collision npz {save_npz(out_dir, name, arrays)}")


def save_coupling_npz(cfg, plot_path, **arrays):
    """Write plot_path/coupling.npz: coupling.pdf's curves plus the meta paper/best_evolution.py
    reads, so the figure can be rebuilt without re-running a march that is costly to remake."""
    meta = dict(
        beans_git_sha=git_sha(),
        exp_type=str(cfg.exp_type),
        exp_name=str(cfg.exp_name),
        run_name=Path(cfg.run_dir).name,
        seed=int(cfg.seed),
        mass=float(cfg.model.mass),
        log_coupling_width=float(cfg.model.log_coupling_width),
        t_max=float(cfg.evolution.t_max),
        batchsize=int(cfg.training.batchsize),
        nsamples=int(cfg.collision.nsamples),
        accumulate_nsamples=int(cfg.collision.accumulate_nsamples),
    )
    save_npz(plot_path, "coupling", dict(arrays, meta=json.dumps(meta)))
