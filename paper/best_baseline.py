"""BEST's collision rate C[f](p) at t = 0, computed with BEST's own code (the repo at $BEST_DIR).

Writes best_collision/best_baseline.npz (--process 2to2) or best_baseline_2to3.npz (--process 2to3).
"""

import argparse
import json
import os
import sys
import types

import gvar  # vegas draws from gvar.RNG
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BEST_DIR = os.environ.get("BEST_DIR", os.path.normpath(os.path.join(HERE, "..", "..", "best")))

Q_MIN, Q_MAX = 0.1, 50.0
SOLVER_N_GRID = 272
P_MAX = 20.0
N_GRID = 100  # = COLLISION_N_GRID in experiments/best/export.py
COUPLING = 1.0
MASS = 1.0
NEVAL = int(1e6)
NITN = 2
ALPHA = 0.5
DELTA_WIDTH = 0.01
SEED = 0
WARMUP_NITN = 10

# (force_target_side, integrator_suffix, multiplicity) per pass, as in besthep's _compute_rates_vegas
SLOTS = {
    "2to2": [(None, "", 2.0)],
    "2to3": [("input", "_in", 2.0), ("output", "_out", 3.0)],
}
OUT_LEGS = {"2to2": ["phi", "phi"], "2to3": ["phi", "phi", "phi"]}


def install_mpi_stub():
    """A one-rank stand-in for mpi4py, which besthep imports."""

    class Comm:
        def Get_rank(self):
            return 0

        def Get_size(self):
            return 1

        def Split(self, color, key):
            return self

        def Allreduce(self, sendbuf, recvbuf, op=None):
            recvbuf[...] = sendbuf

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
    args = ap.parse_args()
    proc = f"phi_{args.process}"
    slots = SLOTS[args.process]

    gvar.ranseed(SEED)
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
        neval=NEVAL,
        nitn=NITN,
        delta_width=DELTA_WIDTH,
    )

    def integrators_for(side, suffix):
        """One forward/backward integrator pair per slot."""
        solver._force_target_side, solver._integrator_suffix = side, suffix
        return {m: solver.setup_collision_integrator(proc, 0, m) for m in ("forward", "backward")}

    integrators = [
        (integrators_for(side, suffix), side, suffix, mult) for side, suffix, mult in slots
    ]

    p = np.logspace(np.log10(Q_MIN), np.log10(P_MAX), N_GRID)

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

    # discarded warm-up pass
    for integs, side, suffix, _ in integrators:
        integrate(integs, side, suffix, p[0], WARMUP_NITN, NEVAL // WARMUP_NITN)

    C, C_std = np.zeros(len(p)), np.zeros(len(p))
    for i, p1 in enumerate(p):
        var = 0.0
        for integs, side, suffix, mult in integrators:
            res = integrate(integs, side, suffix, p1, NITN, NEVAL)
            # as in BEST: a slot whose Vegas error exceeds its value is dropped
            if any(v.mean != 0 and v.sdev / abs(v.mean) > 1.0 for v in res.values()):
                continue
            C[i] += mult * (res["backward"].mean - res["forward"].mean)
            var += mult**2 * (res["forward"].sdev ** 2 + res["backward"].sdev ** 2)
        C_std[i] = np.sqrt(var)

    meta = dict(
        process=args.process,
        q_min=Q_MIN,
        q_max=Q_MAX,
        solver_n_grid=SOLVER_N_GRID,
        p_max=P_MAX,
        n_grid=N_GRID,
        coupling=COUPLING,
        mass=MASS,
        neval=NEVAL,
        nitn=NITN,
        alpha=ALPHA,
        delta_width=DELTA_WIDTH,
        multiplicities=[mult for _, _, mult in slots],
        seed=SEED,
    )
    stem = "best_baseline" if args.process == "2to2" else f"best_baseline_{args.process}"
    out = os.path.join(HERE, "best_collision", f"{stem}.npz")
    np.savez(out, p=p, C=C, C_std=C_std, meta=json.dumps(meta))


if __name__ == "__main__":
    main()
