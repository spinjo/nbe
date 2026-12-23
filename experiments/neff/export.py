"""The neff march curves as one npz per run."""

import json
import math
import os

import numpy as np

from experiments.logger import LOGGER
from experiments.provenance import run_meta, save_npz


def save_march_npz(experiment):
    """Write the march curves into evaluation.march_npz_dir under base_dir; null skips."""
    cfg = experiment.cfg
    npz_dir = cfg.evaluation.march_npz_dir
    if not cfg.save or not npz_dir:
        return
    m, ev = cfg.model, cfg.evolution
    meta = dict(
        run_meta(cfg, device=experiment.device, wall_s=experiment.march_wall_s),
        exp_type=cfg.exp_type,
        species=list(experiment.SPECIES_LABELS[: len(experiment.particles)]),
        em_only=experiment.em_only,
        qed_order=m.background.qed_order,
        # the run's discrete EM EoS, for a replay on it
        qed_num_quad_2d=m.background.qed_num_quad_2d,
        electron_num_quad=experiment.electron.num_quad,
        electron_quadrature=experiment.electron.quadrature,  # resolved at x = 1
        photon_dofs=m.photon.dofs,
        thermal_mass=m.background.thermal_mass,
        processes=m.processes,
        me=m.me,
        mass0=m.electron.mass0,
        dofs_e=experiment.electron.dofs,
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
    # per committed step, x0 first; an absent curve is omitted so a consumer gets a KeyError
    per_step = {
        "x": [math.exp(lx) for lx in experiment.march_logx],
        "T_EM_over_T0": experiment.march_T_EM_ratio,
        "neff": experiment.march_neff,
        "rho_nu": experiment.march_e_species,
    }
    arrays = {n: np.asarray(c, dtype=float) for n, c in per_step.items() if c}
    assert len({len(c) for c in arrays.values()}) == 1, "march curves of unequal length"
    if "rho_nu" in arrays:
        arrays["rho_nu0"] = np.asarray(experiment.e_start_species, dtype=float)
        arrays["dofs"] = np.asarray([nu.dofs for nu in experiment.particles], dtype=float)
    arrays["meta"] = json.dumps(meta)
    # extra curves live on the control-point axis, not the committed-step one
    arrays.update({n: np.asarray(c, dtype=float) for n, c in experiment.npz_arrays_extra().items()})
    path = save_npz(os.path.join(cfg.base_dir, npz_dir), cfg.evaluation.march_npz_name, arrays)
    LOGGER.info(f"Wrote march npz {path}")
