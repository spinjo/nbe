"""Re-read a finished (m_phi, r) march at a finer eval grid, off its saved state -- no re-marching.

`paper/neff_bsm.pdf` draws one flat cell per evaluated point, so the eval grid IS the picture's
resolution. That grid is a READ-OUT knob: `evaluation.num_masses` / `num_r` set where the endpoint is
reported, and they are decoupled from the (continuous) condition prior the march itself was trained
on and from the pretrain gate (`evaluation.gate_points`). So a denser picture needs no new physics,
only the same end-of-march state read at more points.

The run harness cannot do this on its own: `save_march_npz` hangs off `_report_march`, so a
`train=false` warm start restores the state and then never writes an npz. This script takes the short
path instead -- rebuild the experiment, load `states/state_run<idx>.pt`, call `npz_arrays_extra()`,
and splice the result into the run's existing npz. Everything else there (the march curves, the meta,
the git sha) is copied through untouched, and a `regrid` block is added so the file says what
happened to it.

THE CONFIG IS REBUILT FROM TODAY'S TREE, not from the run's frozen config.yaml -- that one predates
option renames and drops and no longer composes. So this takes the run's config NAME and its command
line, exactly as the scan script issued them, and composes those against the current defaults. That
is a real assumption (a default that moved since the run moves with it), so it is checked rather than
trusted: `--verify` re-reads at the ORIGINAL eval grid and diffs against the npz the run itself
wrote. Run that first. If it reproduces, the drift did not reach this read-out; if it does not, the
saved state and today's code disagree and no finer grid off it is worth having.

`--drift` additionally lists the keys where the run's own config.yaml and the composed one differ.

Verify, then regrid:
  venv/bin/python scripts/neff_iia_regrid.py runs/scan33/C_plane \
      --npz runs/scan33/npz/C_plane.npz --verify
  venv/bin/python scripts/neff_iia_regrid.py runs/scan33/C_plane \
      --npz runs/scan33/npz/C_plane.npz --out runs/scan33/npz/C_plane_fine.npz \
      --num-masses 121 --num-r 61
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf, open_dict

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

from run import EXPERIMENTS  # noqa: E402  -- dispatch on cfg.exp_type, not a fixed class:

# the BSM family spans neff_iia (no mixing, 2 species) and neff_iia_atao (3 eigenstates),
# and loading a state with the wrong one trips the species-count assert in init_particles

# the arrays the eval grid produces; everything else in the npz is march output and is copied through
REGRID_KEYS = (
    "m_phi",
    "r_by_point",
    "neff_by_mass",
    "T_EM_ratio_by_mass",
    "T_EM_ratio_asymptote_by_mass",
)
# Run bookkeeping only (scan33's C_plane names); the numerics come from the config. No npz keys: this
# script writes the npz itself.
# The default moved neff_bsm_rho -> neff_bsm_cond on 2026-09-20 (the plane went onto the ATAO mixing
# leg); to re-read a state from an archived NO-MIXING plane, restore parked/neff_bsm_rho.yaml into
# config/ and pass --config-name neff_bsm_rho. The rebuild reads today's tree either way, so a
# --verify failure on an old state means the config it was marched with no longer composes.
DEFAULT_CONFIG = "neff_bsm_cond"
DEFAULT_OVERRIDES = (
    "exp_type=neff_iia_atao",
    "exp_name=scan33",
    "seed=0",
    "run_name=C_plane",
    "evaluation.gate_points=5",
)


def build_config(config_name, overrides, run_dir, num_masses, num_r, warm_idx, gpus):
    """Today's config for this run, with the eval grid raised and the state pointed at run_dir.

    `save=false` is what makes this non-destructive: it turns off the config dump, the log file and
    the state write, so nothing under run_dir is touched. train/evaluate/plot are off because the
    only thing wanted is the endpoint read-out, which hangs off the restored state alone."""
    with initialize_config_dir(config_dir=os.path.join(REPO, "config"), version_base=None):
        cfg = compose(config_name=config_name, overrides=list(overrides))
    with open_dict(cfg):
        cfg.evaluation.num_masses = int(num_masses)
        if num_r is not None:  # r-fixed configs declare no num_r; open_dict would invent one
            cfg.evaluation.num_r = int(num_r)
        cfg.evaluation.march_npz_dir = None
        cfg.warm_start_idx = int(warm_idx)
        cfg.run_idx = 0  # _init_experiment reads run_idx + 1; save=false means nothing is written
        cfg.run_dir = run_dir  # the frozen config carries the cluster's path; the state sits here
        cfg.save = False
        cfg.train = False
        cfg.evaluate = False
        cfg.plot = False
        if gpus is not None:
            cfg.gpus = int(gpus)
    return cfg


def report_drift(cfg, run_dir):
    """Keys the run's own config.yaml and the composed one disagree on. Renamed and dropped options
    show up here as one-sided, which is the point: this is the list to read before believing a
    re-read off a state that old."""
    path = os.path.join(run_dir, "config.yaml")
    if not os.path.exists(path):
        print(f"no config.yaml in {run_dir}: cannot report drift")
        return
    old = OmegaConf.to_container(OmegaConf.load(path), resolve=False)
    new = OmegaConf.to_container(cfg, resolve=False)
    # the keys this script sets on purpose, plus the run identity, are not drift
    skip = {"save", "train", "evaluate", "plot", "run_idx", "run_dir", "warm_start_idx", "jobid"}

    def walk(a, b, prefix=""):
        for key in sorted(set(a) | set(b)):
            if not prefix and key in skip:
                continue
            path_ = f"{prefix}{key}"
            va, vb = a.get(key, "<absent>"), b.get(key, "<absent>")
            if isinstance(va, dict) and isinstance(vb, dict):
                walk(va, vb, f"{path_}.")
            elif va != vb:
                print(f"  {path_}: run={va!r} now={vb!r}")

    print(f"config drift, {run_dir}/config.yaml vs today's tree:")
    walk(old, new)


def load_experiment(cfg):
    exp = EXPERIMENTS[cfg.exp_type](cfg)
    exp._init()
    # full_run()'s init sequence up to the state load, and no further -- see base_experiment.py
    exp.init_physics_pre()
    exp.init_particles()
    exp.condition0 = exp.condition_prior.zeros(device=exp.device, dtype=exp.dtype)
    exp.init_physics_post()
    exp._load_warm_state()
    return exp


def chunk_endpoints(exp, chunk):
    """Make `_endpoint_by_mass` walk the eval grid in blocks instead of one batch.

    It prepares every species at every eval point at once, which is right for the 975-point grid a
    march reports on and is what OOMs at the tens of thousands this script exists to ask for -- the
    sampler alone wants ~6 GB at 20k points. The read-out is a pure function of the condition row,
    so blocking it changes nothing but the peak.

    Wrapping the METHOD rather than reimplementing it keeps `npz_arrays_extra` the single owner of
    which arrays an export carries: this only changes how many rows reach the GPU at a time."""
    full = exp.eval_conditions
    per_point = exp._endpoint_by_mass

    def blocked():
        temps, neffs = [], []
        for i in range(0, len(full), chunk):
            exp.eval_conditions = full[i : i + chunk]
            t, n = per_point()
            temps += t
            if n is not None:
                neffs += n
        exp.eval_conditions = full
        return temps, (neffs or None)

    exp._endpoint_by_mass = blocked


def verify(arrays, src_npz):
    """The re-read at the run's OWN eval grid, against the npz the run wrote. Anything past float
    noise means the state and today's code disagree, and the regrid is not trustworthy."""
    src = np.load(src_npz, allow_pickle=True)
    worst = 0.0
    for key in REGRID_KEYS:
        if key not in src.files:
            print(f"  {key:32s} absent from the source npz, skipped")
            continue
        a, b = np.asarray(src[key], dtype=float), np.asarray(arrays[key], dtype=float)
        if a.shape != b.shape:
            print(f"  {key:32s} SHAPE {a.shape} vs {b.shape} -- different grid, not a check")
            worst = np.inf
            continue
        d = float(np.abs(a - b).max())
        worst = max(worst, d)
        print(f"  {key:32s} max |delta| = {d:.3e}")
    return worst


def splice(src_npz, arrays, run_dir, counts):
    """The source npz with its eval-grid arrays replaced. The march curves and the meta -- git sha,
    prior, window, `march_incomplete` -- are the finished run's and stay exactly as they were; the
    `regrid` block is what keeps the file from silently claiming to be the original export."""
    src = np.load(src_npz, allow_pickle=True)
    out = {k: src[k] for k in src.files}
    missing = [k for k in REGRID_KEYS if k in src.files and k not in arrays]
    assert not missing, f"the re-read did not produce {missing}, which the source npz carries"
    for key, value in arrays.items():
        out[key] = np.asarray(value)

    meta = json.loads(str(src["meta"]))
    meta["regrid"] = {
        "source_npz": os.path.basename(src_npz),
        "source_run": run_dir,
        "num_masses": int(counts[0]),
        "num_r": int(counts[1]) if counts[1] is not None else None,
        "points_before": int(len(np.atleast_1d(src["m_phi"]))),
        "points_after": int(len(np.asarray(arrays["m_phi"]))),
        "note": "endpoint re-read off the saved end-of-march state; the march itself is unchanged",
    }
    out["meta"] = json.dumps(meta)
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run_dir", help="the finished run, e.g. runs/scan33/C_plane")
    p.add_argument(
        "--npz", required=True, help="that run's exported npz: verified and spliced into"
    )
    p.add_argument("--out", help="where to write the re-gridded npz; omit with --verify")
    p.add_argument("--num-masses", type=int, default=121)
    p.add_argument("--num-r", type=int, default=61)
    p.add_argument("--config-name", default=DEFAULT_CONFIG)
    p.add_argument("--override", action="append", default=None, help="repeatable; replaces the set")
    p.add_argument("--warm-idx", type=int, default=0, help="which states/state_run<N>.pt to read")
    p.add_argument(
        "--gpus", type=int, default=None, help="0 forces CPU; default keeps the config's"
    )
    p.add_argument(
        "--chunk",
        type=int,
        default=2000,
        help="eval points read per batch; the peak scales with it, the answer does not",
    )
    p.add_argument("--drift", action="store_true", help="list config keys that moved since the run")
    p.add_argument(
        "--verify",
        action="store_true",
        help="re-read at the SOURCE npz's own grid and diff against it; writes nothing",
    )
    args = p.parse_args()

    src = np.load(args.npz, allow_pickle=True)
    # an r-fixed (mass-amortized) march carries no r axis; its grid is the mass axis alone
    plane = "r_by_point" in src.files
    if args.verify:  # the run's own grid, read off its meta rather than retyped
        num_r = len(set(np.asarray(src["r_by_point"]).round(9).tolist())) if plane else None
        num_masses = len(np.asarray(src["m_phi"])) // (num_r or 1)
        print(
            f"verifying at the source grid: {num_masses} masses"
            + (f" x {num_r} r values" if plane else " (r-fixed)")
        )
    else:
        assert args.out, "--out is required unless --verify"
        num_masses, num_r = args.num_masses, (args.num_r if plane else None)

    for n, name in ((num_masses, "num_masses"), (num_r, "num_r")):
        # the harness asserts this too, but late: after the state has been loaded
        assert n is None or n % 2 == 1, (
            f"{name}={n} must be odd, so the grid contains the reference point"
        )

    overrides = args.override if args.override is not None else DEFAULT_OVERRIDES
    cfg = build_config(
        args.config_name, overrides, args.run_dir, num_masses, num_r, args.warm_idx, args.gpus
    )
    if args.drift:
        report_drift(cfg, args.run_dir)

    t0 = time.time()
    exp = load_experiment(cfg)
    chunk_endpoints(exp, args.chunk)
    with torch.no_grad():
        arrays = exp.npz_arrays_extra()
    neff = np.asarray(arrays["neff_by_mass"])
    print(f"re-read {len(neff)} points in {time.time() - t0:.0f}s on {exp.device}")
    print(f"N_eff over the grid: {neff.min():.6f} .. {neff.max():.6f}")

    if args.verify:
        print(f"against {args.npz}:")
        worst = verify(arrays, args.npz)
        print(f"worst disagreement over every eval-grid array: {worst:.3e}")
        return

    out = splice(args.npz, arrays, args.run_dir, (num_masses, num_r))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    np.savez(args.out, **out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
