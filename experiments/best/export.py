"""Paper artefacts: the BEST Fig-2 collision curves as npz, one file per curve.

Format is `paper/best_baseline.py`'s (the official BEST solver's own output, which is the source of
truth here): float64 arrays `p`, `C`, `C_std` and a JSON string `meta`. The semi-analytical curve
omits `C_std` -- its error is deterministic quadrature truncation, not a 1-sigma MC error. Consumed
by `paper/best_collision.py`. `prefix` keeps one process' file set apart from another's in the shared
`paper/` directory (`beans_collision_*` for 2->2, `beans_collision_2to3_*` for 2->3).
"""

import json
import os

import numpy as np

from beans.logger import LOGGER

# the semi-analytical curve three times: on the shared grid (what the ratio panels divide by), on a
# denser one drawn as a smooth line, and on the LEARNED f -- the last separates beans' fit error
# from its MC error; see `paper/best_collision.py`. 2->3 has none of them (no reference exists).
DEFAULT_PREFIX = "beans_collision"


def is_analytic(key):
    """The one discriminator of the two key spaces: analytic curves are named ("analytic",
    "analytic_dense", "analytic_fit"), MC budgets are the integer sample count they were drawn at."""
    return isinstance(key, str)


def _f64(x):
    return np.asarray(x.detach().cpu().numpy(), dtype=float)  # the format contract is float64


def collision_npz_records(collision_data, meta_common, meta_by_key=None, prefix=DEFAULT_PREFIX):
    """[(filename, arrays)] for `_eval_collision`'s output: one record per MC budget plus any
    semi-analytical curves. `meta_common` holds run-level provenance copied into every record;
    `meta_by_key` optionally adds per-curve fields, keyed as `collision_data` is."""
    meta_by_key = meta_by_key or {}
    records = []
    for key, d in collision_data.items():
        arrays = {"p": _f64(d["y"]), "C": _f64(d["net"])}
        if is_analytic(key):
            name = f"{prefix}_{key}.npz"
            meta = dict(meta_common, kind="beans_analytic", n_grid=len(arrays["p"]))
        else:
            name = f"{prefix}_n{int(key)}.npz"
            arrays["C_std"] = _f64(d["net_std"])
            meta = dict(meta_common, kind="beans_mc", nsamples=int(key))
        meta.update(meta_by_key.get(key, {}))
        arrays["meta"] = json.dumps(meta)
        records.append((name, arrays))
    return records


def write_collision_npz(
    out_dir, collision_data, meta_common, meta_by_key=None, prefix=DEFAULT_PREFIX
):
    """np.savez every record into `out_dir`, created if missing; returns the written paths."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for name, arrays in collision_npz_records(collision_data, meta_common, meta_by_key, prefix):
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            LOGGER.warning(f"Overwriting {path}")
        np.savez(path, **arrays)
        paths.append(path)
    return paths
