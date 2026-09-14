"""The neff march curves as one npz per run, for paper/neff_evolution.py and paper/neff_bsm.py."""

import json
import math
import os

import numpy as np

from experiments.logger import LOGGER
from experiments.provenance import run_meta, save_npz


def march_npz_arrays(x, T_EM_over_T0, meta, *, neff=None, rho_nu=None, rho_nu0=None, dofs=None):
    """{name: array} over the committed steps (x0 first) plus meta as JSON; rho_nu0 is rho_nu's x0
    anchor. An absent curve is omitted, so a consumer gets a KeyError rather than a flat line."""
    per_step = {"x": x, "T_EM_over_T0": T_EM_over_T0, "neff": neff, "rho_nu": rho_nu}
    arrays = {n: np.asarray(c, dtype=float) for n, c in per_step.items() if c is not None}
    n_steps = len(arrays["x"])
    for name, curve in arrays.items():
        if len(curve) != n_steps:
            raise ValueError(f"{name}: {len(curve)} entries, expected {n_steps} committed steps")
    if rho_nu is not None:
        if rho_nu0 is None or dofs is None:
            raise ValueError("rho_nu needs rho_nu0 and dofs (one entry per species)")
        arrays["rho_nu0"] = np.asarray(rho_nu0, dtype=float)
        arrays["dofs"] = np.asarray(dofs, dtype=float)
    arrays["meta"] = json.dumps(meta)
    return arrays


def save_march_npz(experiment):
    """Write the march curves into evaluation.march_npz_dir under base_dir; null skips."""
    cfg = experiment.cfg
    npz_dir = cfg.evaluation.march_npz_dir
    if not cfg.save or not npz_dir:
        return
    m, ev = cfg.model, cfg.evolution
    meta = dict(
        run_meta(
            cfg,
            f"beans experiments/neff, config {cfg.exp_name}",
            device=experiment.device,
            wall_s=experiment.march_wall_s,
        ),
        exp_type=cfg.exp_type,
        species=list(experiment.SPECIES_LABELS[: len(experiment.particles)]),
        coupling=experiment.bath.em_coupling,
        em_only=experiment.em_only,
        qed_order=m.background.qed_order,
        qed_damp_constants=m.background.qed_damp_constants,
        thermal_mass=m.background.thermal_mass,
        processes=m.processes,
        gV=m.gV,
        gA=m.gA,
        me=m.me,
        mass0=m.electron.mass0,
        dofs_e=m.electron.dofs,
        logx_min=ev.logx_min,
        logx_max=ev.logx_max,
        rtol=ev.error_norm.rtol,
        nsamples=cfg.collision.nsamples,
        batchsize=cfg.training.batchsize,
        neff_final=experiment.march_neff[-1] if experiment.march_neff else None,
        T_EM_ratio_final=experiment.march_T_EM_ratio[-1],
        # a stuck march still writes what it committed
        march_incomplete=bool(experiment.march_logx[-1] < ev.logx_max - 1e-9),
        **experiment.npz_meta_extra(),
    )
    arrays = march_npz_arrays(
        [math.exp(lx) for lx in experiment.march_logx],
        experiment.march_T_EM_ratio,
        meta,
        neff=experiment.march_neff or None,
        rho_nu=experiment.march_e_species or None,
        rho_nu0=experiment.e_start_species,
        dofs=[float(nu.dofs) for nu in experiment.particles],
    )
    # extra curves live on the control-point axis, not the committed-step one
    arrays.update({n: np.asarray(c, dtype=float) for n, c in experiment.npz_arrays_extra().items()})
    path = save_npz(os.path.join(cfg.base_dir, npz_dir), cfg.evaluation.march_npz_name, arrays)
    LOGGER.info(f"Wrote march npz {path}")
