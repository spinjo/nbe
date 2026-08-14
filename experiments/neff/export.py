"""Paper artefact: the neff march curves as one npz per run.

`results.pdf` renders T_EM(x), N_eff(x) and the per-species rho_nu(x) and then drops them -- telemetry.npz
carries only the summed n/n0, e/e0 and the solver diagnostics. This module persists the curves the paper
figure needs, in `experiments/best/export.py`'s format (arrays + a JSON `meta` string). Consumed by
`paper/neff_evolution.py`.

Which arrays are present follows the run: Run A (em_only) has no neutrino, so no `neff`/`rho_nu`; Run C
(nu-coupling on) has no `T_ref_over_T0`, since the entropy reference is only valid with the coupling
off. `T_ref_over_T0` is carried for inspection -- `paper/neff_evolution.py` rebuilds its own reference.
"""

import json
import os

import numpy as np

from beans.logger import LOGGER


def march_npz_arrays(
    x,
    T_EM_over_T0,
    meta,
    *,
    T_ref_over_T0=None,
    neff=None,
    rho_nu=None,
    rho_nu0=None,
    dofs=None,
    extra=None,
):
    """{name: array} for one march: `x` = exp(logx) at the committed steps (x0 first), the per-step
    curves, and `meta` as a JSON string. `rho_nu` is (n_steps, n_species) and `rho_nu0` its x0 anchor,
    so a per-species ratio needs no dofs bookkeeping. Optional curves are omitted rather than NaN-padded
    -- a consumer tests for the key and gets a clear KeyError instead of a silently flat line."""
    arrays = {
        "x": np.asarray(x, dtype=float),
        "T_EM_over_T0": np.asarray(T_EM_over_T0, dtype=float),
    }
    if T_ref_over_T0 is not None:
        arrays["T_ref_over_T0"] = np.asarray(T_ref_over_T0, dtype=float)
    if neff is not None:
        arrays["neff"] = np.asarray(neff, dtype=float)
    if rho_nu is not None:
        # a required triple: without this the missing partner surfaces as a len() TypeError inside
        # the shape checks below instead of as the message this function otherwise works to give
        if rho_nu0 is None or dofs is None:
            raise ValueError("rho_nu needs rho_nu0 and dofs (one entry per species)")
        arrays["rho_nu"] = np.asarray(rho_nu, dtype=float)
        arrays["rho_nu0"] = np.asarray(rho_nu0, dtype=float)
        arrays["dofs"] = np.asarray(dofs, dtype=float)
    n_steps = len(arrays["x"])
    # a length mismatch here would draw a curve against the wrong x; fail at write time, not in the figure
    for name, arr in arrays.items():
        if name not in ("rho_nu0", "dofs") and len(arr) != n_steps:
            raise ValueError(
                f"{name}: {len(arr)} entries, expected {n_steps} (one per committed step)"
            )
    if "rho_nu" in arrays:
        n_species = len(arrays["rho_nu0"])
        if arrays["rho_nu"].shape != (n_steps, n_species):
            raise ValueError(
                f"rho_nu: shape {arrays['rho_nu'].shape} is not ({n_steps}, {n_species})"
            )
        if len(arrays["dofs"]) != n_species:
            raise ValueError(f"dofs: {len(arrays['dofs'])} entries, expected {n_species}")
    # `extra` carries arrays on a DIFFERENT axis than the committed steps (a conditional march's
    # endpoint curves over the m_phi control points), so it is added past the per-step length checks.
    for name, arr in (extra or {}).items():
        arrays[name] = np.asarray(arr, dtype=float)
    arrays["meta"] = json.dumps(dict(meta, n_steps=n_steps))
    return arrays


def write_march_npz(out_dir, name, arrays):
    """np.savez the record into `out_dir`, created if missing; returns the written path."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.npz")
    if os.path.exists(path):
        LOGGER.warning(f"Overwriting {path}")
    np.savez(path, **arrays)
    return path
