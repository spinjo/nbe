"""BEST's own collision-rate baseline, run through BEST's code.

Writes best_collision/best_baseline[_2to3].npz.

Run: venv/bin/python paper/best_baseline.py
     venv/bin/python paper/best_baseline.py --process 2to3
     venv/bin/python paper/best_baseline.py --n-grid 20 --neval 1e4  (pipeline check)
"""

import argparse
import json
import os
import subprocess
import sys
import time
import types

import gvar  # vegas draws from gvar.RNG; gvar.ranseed is the only way to seed it
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BEST_DIR = os.environ.get("BEST_DIR", os.path.normpath(os.path.join(HERE, "..", "..", "best")))

# q_min/q_max set BEST's own Vegas + interpolation grid; shrinking them would bias BEST itself,
# so only the recorded p1 points below are restricted.
Q_MIN, Q_MAX = 0.1, 50.0
SOLVER_N_GRID = 272
P_MAX = 20.0
N_GRID = 100  # must equal COLLISION_N_GRID in experiments/best/export.py
COUPLING = 1.0
MASS = 1.0
NEVAL = int(1e6)
NITN = 2
ALPHA = 0.5
DELTA_WIDTH = 0.01
SEED = 0
WARMUP_NITN = 10

# (force_target_side, integrator_suffix, multiplicity) per pass, mirroring besthep's own
# _compute_rates_vegas; None/"" is its symmetric branch, which places the target itself.
SLOTS = {
    "2to2": [(None, "", 2.0)],
    "2to3": [("input", "_in", 2.0), ("output", "_out", 3.0)],
}
OUT_LEGS = {"2to2": ["phi", "phi"], "2to3": ["phi", "phi", "phi"]}


def install_mpi_stub():
    """besthep does `from mpi4py import MPI` at import; there is no MPI runtime here. One rank."""

    class Comm:
        def Get_rank(self):
            return 0

        def Get_size(self):
            return 1

        def Split(self, color, key):
            return self

        def Allreduce(self, sendbuf, recvbuf, op=None):
            recvbuf[...] = sendbuf  # a sum over the single rank is the identity

        def bcast(self, obj, root=0):
            return obj

    mpi = types.ModuleType("mpi4py.MPI")
    mpi.COMM_WORLD, mpi.SUM = Comm(), "SUM"
    pkg = types.ModuleType("mpi4py")
    pkg.MPI = mpi
    sys.modules["mpi4py"], sys.modules["mpi4py.MPI"] = pkg, mpi


# verbatim from compare_rates.py
def init_nonthermal(r, r0=3.0, width=2.0, amplitude=1.0):
    return amplitude / (1 + np.exp((r - r0) / width))


def matrix_element_constant(momenta, coupling):
    if momenta is not None and momenta.ndim == 3:
        return np.full(momenta.shape[2], coupling**2)
    return coupling**2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--process", choices=sorted(SLOTS), default="2to2")
    ap.add_argument("--n-grid", type=int, default=N_GRID)
    ap.add_argument("--neval", type=float, default=NEVAL)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    neval = int(args.neval)
    proc = f"phi_{args.process}"
    slots = SLOTS[args.process]

    gvar.ranseed(args.seed)
    install_mpi_stub()
    sys.path.insert(0, BEST_DIR)
    from besthep import BEST

    solver = BEST(q_min=Q_MIN, q_max=Q_MAX, n_grid=SOLVER_N_GRID)
    solver.initialize_species("phi", init_nonthermal, stat="boson", mass=MASS)
    solver.add_process(
        proc,
        ["phi", "phi"],
        OUT_LEGS[args.process],
        matrix_element_constant,
        coupling=COUPLING,
        neval=neval,
        nitn=NITN,
        delta_width=DELTA_WIDTH,
    )

    def integrators_for(side, suffix):
        """One cached forward/backward pair per slot; both attrs must stay set while built."""
        solver._force_target_side, solver._integrator_suffix = side, suffix
        return {m: solver.setup_collision_integrator(proc, 0, m) for m in ("forward", "backward")}

    integrators = [
        (integrators_for(side, suffix), side, suffix, mult) for side, suffix, mult in slots
    ]

    # our own recorded range, not solver.r_grids["phi"]: independent of the solver's grid
    p = np.logspace(np.log10(Q_MIN), np.log10(P_MAX), args.n_grid)

    def integrate(integs, side, suffix, p1, nitn, neval):
        solver._force_target_side, solver._integrator_suffix = side, suffix
        return {
            mode: integ(
                solver.collision_integrand_batch(
                    proc, "phi", float(p1), DELTA_WIDTH, mode=mode, t=0.0
                ),
                nitn=nitn,
                neval=neval,
                alpha=ALPHA,
            )
            for mode, integ in integs.items()
        }

    # discarded warm-up pass, so no recorded point sees a cold Vegas map
    for integs, side, suffix, _ in integrators:
        integrate(integs, side, suffix, p[0], WARMUP_NITN, neval // WARMUP_NITN)

    C, C_std = np.zeros(len(p)), np.zeros(len(p))
    n_dropped = 0
    t0 = time.time()
    for i, p1 in enumerate(p):
        var = 0.0
        for integs, side, suffix, mult in integrators:
            res = integrate(integs, side, suffix, p1, NITN, neval)
            # mirrors BEST: a slot whose Vegas error exceeds its value is dropped from C
            if any(v.mean != 0 and v.sdev / abs(v.mean) > 1.0 for v in res.values()):
                n_dropped += 1
                continue
            C[i] += mult * (res["backward"].mean - res["forward"].mean)
            var += mult**2 * (res["forward"].sdev ** 2 + res["backward"].sdev ** 2)
        C_std[i] = np.sqrt(var)

        if (i + 1) % max(1, len(p) // 10) == 0:
            el = time.time() - t0
            print(
                f"  {i + 1}/{len(p)}  ({el:.0f}s, eta {el / (i + 1) * (len(p) - i - 1):.0f}s)",
                flush=True,
            )
    wall = time.time() - t0

    try:
        sha = subprocess.check_output(
            ["git", "-C", BEST_DIR, "rev-parse", "HEAD"], text=True
        ).strip()
    except Exception:
        sha = "unknown"
    import vegas

    figure = "Fig. 2 right panel" if args.process == "2to2" else "Fig. 4's process"
    meta = dict(
        source=f"BEST (arXiv:2603.28848) {figure}, via best/scripts/compare_rates.py",
        process=args.process,
        best_git_sha=sha,
        vegas_version=vegas.__version__,
        q_min=Q_MIN,
        q_max=Q_MAX,
        solver_n_grid=SOLVER_N_GRID,
        p_max=P_MAX,
        n_grid=args.n_grid,
        coupling=COUPLING,
        mass=MASS,
        neval=neval,
        nitn=NITN,
        alpha=ALPHA,
        delta_width=DELTA_WIDTH,
        multiplicities=[mult for _, _, mult in slots],
        # paper/best_collision.py reads this for its samples-per-point column
        vegas_integrals_per_point=NITN * 2 * len(slots),
        seed=args.seed,
        warmup=f"nitn={WARMUP_NITN}, neval={neval // WARMUP_NITN} at p=q_min, discarded, per slot",
        f0="1/(1+exp((p-3)/2))",
        M_squared="coupling**2",
        n_dropped=n_dropped,
        wall_s=round(wall, 1),
        note=(
            "C[f](p) = df/dt at t=0 in BEST units (H=0). C_std is the Vegas MC error; the "
            "Gaussian energy delta (delta_width) carries a further O(sigma_E^2) systematic of "
            "BEST's own. f is evaluated through BEST's log-grid interpolator, not the exact f0."
        ),
    )
    # a reduced pipeline check must not overwrite the reference file the figure is measured against
    reference = args.n_grid == N_GRID and neval == NEVAL
    stem = "best_baseline" if args.process == "2to2" else f"best_baseline_{args.process}"
    out = os.path.join(HERE, "best_collision", f"{stem}.npz" if reference else f"{stem}_check.npz")
    np.savez(out, p=p, C=C, C_std=C_std, meta=json.dumps(meta))

    print(f"\n{'p':>10} {'C':>13} {'C_std':>11} {'rel':>7}")
    for i in np.linspace(0, len(p) - 1, min(12, len(p)), dtype=int):
        print(f"{p[i]:10.3f} {C[i]:13.4e} {C_std[i]:11.3e} {C_std[i] / abs(C[i]):7.3f}")
    big = np.abs(C) > 0.02 * np.abs(C).max()
    print(
        f"\nmedian rel. MC error where |C| is sizable: {np.median(C_std[big] / np.abs(C[big])):.4f}"
    )
    print(f"dropped slots (rel_err > 1): {n_dropped} of {len(p) * len(slots)};  wall {wall:.0f}s")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
