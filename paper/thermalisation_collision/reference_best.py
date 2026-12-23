"""BEST's collision rate C[f](p) at t = 0, computed with BEST's own code (the repo at $BEST_DIR).

--process <n_in>to<n_out> is phi^n_in <-> phi^n_out with the observed phi among the n_in, i.e.
besthep's input-side pass alone (multiplicity n_in, BEST Eq. 7). Writes
reference_best_<process>.npz.
"""

import argparse
import os
import sys
import types

import gvar  # vegas draws from gvar.RNG
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
BEST_DIR = os.environ.get("BEST_DIR", os.path.join(HERE, "..", "..", "..", "best"))

Q_MIN, Q_MAX = 0.1, 50.0
SOLVER_N_GRID = 272
P_MAX = 20.0
N_GRID = 100  # = COLLISION_N_GRID in experiments/thermalisation/export.py
COUPLING = 1.0
MASS = 1.0
NEVAL = int(1e6)
NITN = 2
ALPHA = 0.5
DELTA_WIDTH = 0.01
SEED = 0
WARMUP_NITN = 10

PROCESSES = ("2to2", "3to2", "2to3", "4to2", "3to3", "2to4", "5to2", "4to3", "3to4", "2to5", "5to5")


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
    ap.add_argument("--process", choices=PROCESSES, default="2to2")
    args = ap.parse_args()
    proc = f"phi_{args.process}"
    n_in, n_out = (int(n) for n in args.process.split("to"))
    mult = float(n_in)

    gvar.ranseed(SEED)
    install_mpi_stub()
    sys.path.insert(0, BEST_DIR)
    from besthep import BEST

    solver = BEST(q_min=Q_MIN, q_max=Q_MAX, n_grid=SOLVER_N_GRID)
    solver.initialize_species("phi", init_nonthermal, stat="boson", mass=MASS)
    solver.add_process(
        proc,
        ["phi"] * n_in,
        ["phi"] * n_out,
        matrix_element_constant,
        coupling=COUPLING,
        neval=NEVAL,
        nitn=NITN,
        delta_width=DELTA_WIDTH,
    )

    solver._force_target_side = "input"  # besthep would put it on the side with more legs
    integrators = {
        m: solver.setup_collision_integrator(proc, 0, m) for m in ("forward", "backward")
    }

    p = np.logspace(np.log10(Q_MIN), np.log10(P_MAX), N_GRID)

    def integrate(p1, nitn, neval):
        return {
            mode: integ(
                solver.collision_integrand_batch(
                    proc, "phi", float(p1), DELTA_WIDTH, mode=mode, t=0.0
                ),
                nitn=nitn,
                neval=neval,
                alpha=ALPHA,
            )
            for mode, integ in integrators.items()
        }

    # discarded warm-up pass
    integrate(p[0], WARMUP_NITN, NEVAL // WARMUP_NITN)

    C, C_std = np.zeros(len(p)), np.zeros(len(p))
    for i, p1 in enumerate(p):
        res = integrate(p1, NITN, NEVAL)
        # as in BEST: a pass whose Vegas error exceeds its value is dropped, leaving C = 0
        if any(v.mean != 0 and v.sdev / abs(v.mean) > 1.0 for v in res.values()):
            continue
        C[i] = mult * (res["backward"].mean - res["forward"].mean)
        C_std[i] = mult * np.hypot(res["forward"].sdev, res["backward"].sdev)

    np.savez_compressed(f"{HERE}/reference_best_{args.process}.npz", p=p, C=C, C_std=C_std)


if __name__ == "__main__":
    main()
