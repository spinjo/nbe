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

DEFAULT_PREFIX = "beans_collision"

_ANALYTIC_NOTE = (
    "semi-analytical benchmark (experiments/best/analytic.py); deterministic quadrature, so C_std "
    "is absent by design. Evaluated on the exact f0, so the MC curves' deviation from it includes "
    "the pretrain fit error (pretrain_rel_l2) on top of the MC error."
)
_MC_NOTE = (
    "`nsamples` is the REQUESTED budget; `nsamples_drawn` is what the chunking rounded it up to "
    "(nsamples_per_chunk*accumulate). C_std is the 1-sigma standard error of the mean of the inner "
    "MC; it carries no estimate of the outer learned-f error (see pretrain_rel_l2)."
)


def curve_meta(quadrature, chunking):
    """Per-curve meta for `collision_npz_records`, keyed as `collision_data` is.

    The semi-analytical curve appears three times: on the shared grid (what the ratio panels divide
    by), on a denser one drawn as a smooth line, and on the LEARNED f -- the last separates beans'
    fit error from its MC error. 2->3 has none of them, and the entries are then inert.
    `quadrature` holds the analytic curves' resolution fields; `chunking` maps each MC budget to
    its {nsamples_drawn, nsamples_per_chunk, accumulate}."""
    analytic = dict(
        quadrature,
        f_source="closed-form f0 (experiments/best/initial.py), NOT the learned fit",
        note=_ANALYTIC_NOTE,
    )
    meta = {
        "analytic": analytic,
        "analytic_dense": dict(analytic, off_grid="line only; never divided into"),
        "analytic_fit": dict(
            analytic,
            f_source="the LEARNED fit (particle.get_f), NOT the closed-form f0",
            note="Same quadrature as `analytic`, on beans' pretrained f. The difference between "
            "the two IS the pretrain fit error expressed in C. The MC path clamps every leg at "
            "f_eval_floor, so this is not the MC's own integrand.",
        ),
    }
    for nsamples, chunk_meta in chunking.items():
        meta[nsamples] = dict(chunk_meta, note=_MC_NOTE)
    return meta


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
