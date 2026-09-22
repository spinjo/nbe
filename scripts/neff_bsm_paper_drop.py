"""Build `paper/neff_bsm/`'s npz drop for `paper/neff_bsm.py` out of a finished scan.

The figure draws one flat cell per eval point, so its resolution is a READ-OUT knob, decoupled from
the march (../REPRODUCE.md section 7): the shipped `neff_bsm.pdf` is a 201 x 101 re-read of a saved
state via `neff_iia_regrid.py`, not the march's own 39 x 25 npz. Publishing raw march npz would be
5x coarser in mass than the figure they replace.

The paper draws ONE plane (2026-09-22): the plane's error is its amortization gap against per-point
marches (up to ~1.5e-3, test1/test2), which a seed spread does not measure. The figure refuses a
folder with more than one plane, so this script refuses to write next to npz it did not produce. A
re-read off a saved state is only as good as its `--verify` (the config is rebuilt from today's
tree, not the run's frozen one), so verify runs first and a failure is fatal.

Run:
  venv/bin/python scripts/neff_bsm_paper_drop.py runs/nbe16 --plane P_plane_s0 \
      --num-masses 201 --num-r 101
  venv/bin/python paper/neff_bsm.py                    # paper/neff_bsm is the default --npz-dir
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGRID = os.path.join(REPO, "scripts", "neff_iia_regrid.py")

# read off the run's frozen config and replayed as overrides, so the re-read composes the SAME
# experiment the march did. Everything else comes from today's defaults, which is what --verify tests.
CARRY = (
    "seed",
    "model.bsm.r",
    "training.batchsize",
    "collision.nsamples",
    "evaluation.gate_points",
    "picard.min_iters",
    "picard.max_iters",
    "picard.cap_commits",
)


def overrides_for(scan, arm):
    run_dir = os.path.join(scan, arm)
    cfg = OmegaConf.load(os.path.join(run_dir, "config.yaml"))
    out = [f"exp_name={os.path.basename(scan)}", f"run_name={arm}"]
    for key in CARRY:
        v = OmegaConf.select(cfg, key)
        if v is not None:
            out.append(f"{key}={str(v).lower() if isinstance(v, bool) else v}")
    return out


def run_regrid(scan, arm, npz, out, num_masses, num_r, config_name, extra):
    cmd = [sys.executable, REGRID, os.path.join(scan, arm), "--npz", npz]
    cmd += ["--config-name", config_name]
    for o in overrides_for(scan, arm):
        cmd += ["--override", o]
    cmd += extra
    if out is None:
        cmd += ["--verify"]
    else:
        cmd += ["--out", out, "--num-masses", str(num_masses), "--num-r", str(num_r)]
    print("  $ " + " ".join(cmd[1:]))
    r = subprocess.run(cmd, cwd=REPO)
    if r.returncode:
        raise SystemExit(f"FAILED on {arm} (exit {r.returncode}) -- nothing written")


def main():
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("scan", help="the finished round directory, e.g. runs/nbe16")
    p.add_argument("--plane", required=True, help="the amortized (m_phi, r) arm to regrid")
    p.add_argument("--num-masses", type=int, default=201)
    p.add_argument("--num-r", type=int, default=101)
    p.add_argument("--out", default=os.path.join(REPO, "paper", "neff_bsm"))
    # neff_bsm_cond since 2026-09-20; an archived no-mixing plane needs parked/neff_bsm_rho.yaml
    # put back into config/ and named here
    p.add_argument("--config-name", default="neff_bsm_cond")
    p.add_argument("--chunk", type=int, default=None, help="eval points per batch (peak memory)")
    p.add_argument("--gpus", type=int, default=None)
    p.add_argument("--skip-verify", action="store_true", help="only if verify already passed")
    args = p.parse_args()

    extra = []
    if args.chunk is not None:
        extra += ["--chunk", str(args.chunk)]
    if args.gpus is not None:
        extra += ["--gpus", str(args.gpus)]

    arm = args.plane
    states = os.path.join(args.scan, arm, "states")
    if not os.path.isdir(states) or not os.listdir(states):
        raise SystemExit(
            f"{states} is empty -- the regrid reads states/state_run<N>.pt; re-sync it from the "
            "cluster (the run DID write one, grep the log for 'Saving state at')."
        )
    npz = os.path.join(args.scan, "npz", f"{arm}.npz")
    dst = os.path.join(args.out, f"{arm}_fine.npz")
    os.makedirs(args.out, exist_ok=True)
    stale = sorted(
        f for f in os.listdir(args.out) if f.endswith(".npz") and f != os.path.basename(dst)
    )
    if stale:
        raise SystemExit(
            f"{args.out} already holds {stale}: the figure draws exactly one plane. Remove them "
            "first (git rm them in paper/neff_bsm/)"
        )
    if not args.skip_verify:
        print("== verify: re-read at the run's OWN grid vs its npz")
        run_regrid(args.scan, arm, npz, None, 0, 0, args.config_name, extra)
    print(f"\n== regrid to {args.num_masses} x {args.num_r} -> {dst}")
    run_regrid(args.scan, arm, npz, dst, args.num_masses, args.num_r, args.config_name, extra)
    d = np.load(dst, allow_pickle=True)
    assert "r_by_point" in d.files and "neff_by_mass" in d.files, f"{dst} is not a (m_phi, r) plane"
    print("\nnow: venv/bin/python paper/neff_bsm.py")


if __name__ == "__main__":
    main()
