"""Paper artefacts: the BEST Fig-2 collision curves as npz, one file per curve, consumed by
`paper/best_collision.py`.

Format is `paper/best_baseline.py`'s -- the official BEST solver's own output, the source of truth
here: float64 arrays `p`, `C`, `C_std` and a JSON string `meta`. The semi-analytical curves omit
`C_std`; their error is deterministic quadrature truncation, not a 1-sigma MC error. `prefix` keeps
one process' file set apart from another's in the shared `paper/` directory (`beans_collision_*` for
2->2, `beans_collision_2to3_*` for 2->3).
"""

import json
import os

import numpy as np

from beans.logger import LOGGER

DEFAULT_PREFIX = "beans_collision"


def is_analytic(key):
    """The one discriminator of the two key spaces: analytic curves are named ("analytic",
    "analytic_dense", "analytic_fit"), MC curves by the sample count they were drawn at."""
    return isinstance(key, str)


def _f64(x):
    return np.asarray(x.detach().cpu().numpy(), dtype=float)  # the format contract is float64


def write_collision_npz(
    out_dir,
    collision_data,
    meta_common,
    *,
    quadrature=None,
    chunking=None,
    prefix=DEFAULT_PREFIX,
):
    """np.savez one record per `_eval_collision` curve into `out_dir`, created if missing; returns
    the written paths. `meta_common` is the run-level provenance every record carries, `quadrature`
    the analytic curves' resolution and `chunking` each MC budget's {nsamples_drawn, ...}."""
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for key, curve in collision_data.items():
        arrays = {"p": _f64(curve["y"]), "C": _f64(curve["net"])}
        if is_analytic(key):
            name = f"{prefix}_{key}.npz"
            # n_grid off the array: analytic_dense lives on its own denser grid
            meta = dict(
                meta_common, **(quadrature or {}), kind="beans_analytic", n_grid=len(arrays["p"])
            )
        else:
            name = f"{prefix}_n{int(key)}.npz"
            arrays["C_std"] = _f64(curve["net_std"])
            meta = dict(
                meta_common, **(chunking or {}).get(key, {}), kind="beans_mc", nsamples=int(key)
            )
        arrays["meta"] = json.dumps(meta)
        path = os.path.join(out_dir, name)
        if os.path.exists(path):
            LOGGER.warning(f"Overwriting {path}")
        np.savez(path, **arrays)
        paths.append(path)
    return paths
