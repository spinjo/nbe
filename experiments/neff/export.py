"""Paper artefact: the neff march curves as one npz per run -- float64 arrays plus a JSON meta
string -- consumed by paper/neff_evolution.py and paper/neff_bsm.py.

Which arrays are present follows the run: an em_only march has no neutrino, so no neff/rho_nu.
"""

import json
import math
import os

import numpy as np

from beans.logger import LOGGER
from experiments.npz import save_npz
from experiments.provenance import run_meta


def march_npz_arrays(
    x, T_EM_over_T0, meta, *, neff=None, rho_nu=None, rho_nu0=None, dofs=None, extra=None
):
    """{name: array} for one march: x = exp(logx) at the committed steps (x0 first), the per-step
    curves, and meta as a JSON string. rho_nu is (n_steps, n_species) and rho_nu0 its x0 anchor, so
    a per-species ratio needs no dofs bookkeeping. Absent curves are omitted rather than NaN-padded,
    so a consumer gets a KeyError instead of a silently flat line."""
    per_step = {"x": x, "T_EM_over_T0": T_EM_over_T0, "neff": neff, "rho_nu": rho_nu}
    arrays = {n: np.asarray(c, dtype=float) for n, c in per_step.items() if c is not None}
    n_steps = len(arrays["x"])
    for name, curve in arrays.items():
        # a curve out of step with x would be drawn against the wrong abscissa; fail at write time
        if len(curve) != n_steps:
            raise ValueError(f"{name}: {len(curve)} entries, expected {n_steps} committed steps")
    if rho_nu is not None:
        if rho_nu0 is None or dofs is None:
            raise ValueError("rho_nu needs rho_nu0 and dofs (one entry per species)")
        arrays["rho_nu0"] = np.asarray(rho_nu0, dtype=float)
        arrays["dofs"] = np.asarray(dofs, dtype=float)
    # extra lives on a different axis than the committed steps (a conditional march's endpoint
    # curves over the m_phi control points), so it bypasses the length check
    for name, curve in (extra or {}).items():
        arrays[name] = np.asarray(curve, dtype=float)
    arrays["meta"] = json.dumps(meta)
    return arrays


def save_march_npz(experiment, wall_s):
    """Write the march curves into evaluation.march_npz_dir, relative to base_dir. No-op when the
    key is null."""
    cfg = experiment.cfg
    npz_dir = cfg.evaluation.march_npz_dir
    if not cfg.save or not experiment.is_master or not npz_dir or not experiment.march_logx:
        return
    m, ev = cfg.model, cfg.evolution
    e_species = experiment.march_e_species
    meta = dict(
        run_meta(
            cfg,
            f"beans experiments/neff, config {cfg.exp_name}",
            device=experiment.device,
            wall_s=wall_s,
        ),
        exp_type=str(cfg.exp_type),
        species=list(experiment.SPECIES_LABELS[: len(e_species[0])]) if e_species else [],
        coupling=bool(experiment.bath.em_coupling),
        em_only=bool(experiment.em_only),
        qed_order=int(m.background.qed_order),
        qed_profile_power=int(m.background.qed_profile_power),
        processes=str(m.processes),
        gV=float(m.gV),
        gA=float(m.gA),
        me=float(m.me),
        mass0=float(m.electron.mass0),
        dofs_e=int(m.electron.dofs),
        T0=float(experiment.electron.temperature),
        logx_min=float(ev.logx_min),
        logx_max=float(ev.logx_max),
        integrator=str(ev.integrator),
        step_control=str(ev.step_control),
        rtol=float(ev.error_norm.rtol),
        dlogx=float(ev.dlogx),
        dlogx_max=float(ev.dlogx_max),
        nsamples=int(cfg.collision.nsamples),
        batchsize=int(cfg.training.batchsize),
        neff_final=experiment.march_neff[-1] if experiment.march_neff else None,
        T_EM_ratio_final=experiment.march_T_EM_ratio[-1],
        # a stuck or degenerate march still writes what it committed; say so in the record so a
        # consumer need not infer it from the endpoint
        march_incomplete=bool(experiment.march_logx[-1] < float(ev.logx_max) - 1e-9),
    )
    meta.update(experiment.npz_meta_extra())
    arrays = march_npz_arrays(
        [math.exp(lx) for lx in experiment.march_logx],
        experiment.march_T_EM_ratio,
        meta,
        neff=experiment.march_neff or None,
        rho_nu=e_species or None,
        rho_nu0=experiment.e_start_species,
        dofs=[float(nu.dofs) for nu in experiment.particles],
        extra=experiment.npz_arrays_extra(),
    )
    path = save_npz(os.path.join(cfg.base_dir, npz_dir), cfg.evaluation.march_npz_name, arrays)
    LOGGER.info(f"Wrote march npz {path}")
