"""Paper artefacts: the BEST Fig-2 collision curves as npz, one file per curve, consumed by
paper/best_collision.py.

Format is paper/best_baseline.py's -- the official BEST solver's own output, the source of truth
here: float64 arrays p, C, C_std and a JSON string meta. The semi-analytical curves omit C_std;
their error is deterministic quadrature truncation, not a 1-sigma MC error.
"""

import json
import os

import numpy as np

from beans.logger import LOGGER
from experiments.npz import save_npz
from experiments.provenance import run_meta

# BEST Fig 2 (right/massive panel), on a subrange of the paper's q in [0.1, 50] (arXiv: 2603.28848
# Sec. V.A) -- beyond y ~ 20 the rate is ~1e-11 of its peak. Must match P_MAX/N_GRID in
# paper/best_baseline.py element-wise, so the paper figure never interpolates.
COLLISION_P_MIN = 0.1
COLLISION_P_MAX = 20.0
COLLISION_N_GRID = 100
# the quadrature's own (p2, p3, p4) domain: partners of a reported p1 run past both ends of
# COLLISION_P_*, but no wider than needed -- at fixed n a wider domain is a coarser grid
ANALYTIC_P_MIN = 1e-6
ANALYTIC_P_MAX = 50.0
# the only two discretized axes (the angular integral is closed-form): n_F the partner axis, n_sub
# the t-substitution axis that resolves the p3=p1 kink -- see best/analytic.py
ANALYTIC_N_F = 800
ANALYTIC_N_SUB = 800


def is_analytic(key):
    """Analytic curves are keyed by name, MC curves by the sample count they were drawn at."""
    return isinstance(key, str)


def _f64(x):
    return np.asarray(x.detach().cpu().numpy(), dtype=float)  # the format contract is float64


def write_collision_npz(out_dir, collision_data, meta_common, chunking, *, prefix):
    """np.savez one record per _eval_collision curve into out_dir; returns the written paths.
    meta_common is the run-level provenance every record carries, chunking each MC budget's
    {nsamples_drawn, ...}. prefix keeps one process' file set apart from another's in the shared
    output directory."""
    paths = []
    for key, curve in collision_data.items():
        arrays = {"p": _f64(curve["y"]), "C": _f64(curve["net"])}
        if is_analytic(key):
            name = f"{prefix}_{key}"
            meta = dict(
                meta_common,
                kind="beans_analytic",
                # n_grid off the array: analytic_dense lives on its own denser grid
                n_grid=len(arrays["p"]),
                analytic_p_min=ANALYTIC_P_MIN,
                analytic_p_max=ANALYTIC_P_MAX,
                n_F=ANALYTIC_N_F,
                n_sub=ANALYTIC_N_SUB,
            )
        else:
            name = f"{prefix}_n{int(key)}"
            arrays["C_std"] = _f64(curve["net_std"])
            meta = dict(meta_common, **chunking.get(key, {}), kind="beans_mc", nsamples=int(key))
        arrays["meta"] = json.dumps(meta)
        paths.append(save_npz(out_dir, name, arrays))
    return paths


def save_collision_npz(experiment, chunking, wall_s):
    """Write the run's collision curves into evaluation.collision_npz_dir, relative to base_dir.
    No-op when the key is null."""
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
        log_coupling_width=float(cfg.model.log_coupling_width),
        # every curve here is at condition=0 alone; the run's other points are provenance only
        run_eval_couplings=list(experiment.eval_couplings),
        # one entry per process on the observed particle: [2] for 2->2, [2, 3] for the cannibal
        multiplicities=[p.multiplicity for p in experiment.bath.process_list_by_particle[0]],
        f0="1/(1+exp((p-3)/2))",
        M_squared="coupling**2",
        # the relative L2 of beans' learned fit to f0, i.e. the size of its IC mismatch
        pretrain_rel_l2=experiment.pretrain_rel_l2,
        pretrain_val_failed=bool(experiment.pretrain_val_failed),
    )
    paths = write_collision_npz(
        os.path.join(cfg.base_dir, npz_dir),
        experiment.collision_data,
        meta_common,
        chunking,
        prefix=cfg.evaluation.collision_npz_prefix,
    )
    for path in paths:
        LOGGER.info(f"Wrote collision npz {path}")
