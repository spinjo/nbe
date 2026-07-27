"""BEST's own 2->2 collision-rate baseline (Fig. 2, right/massive panel), run through BEST's code.

Produces `best_baseline.npz` with C[f](p) and its Monte-Carlo error on BEST's momentum grid, for
overlaying beans' `best_2to2_collision` output on the paper's reference points.

Setup follows Yoon, arXiv:2603.28848 Sec. V.A + App. C and `best/scripts/compare_rates.py`:
single scalar phi, phi phi -> phi phi, |M|^2 = lambda^2 = 1, m_phi = 1, H = 0,
f0(p) = 1/(1 + exp((p - 3)/2)), solver grid q in [0.1, 50] with 272 log-spaced points, Vegas
neval = 1e6, nitn = 2, alpha = 0.5, fractional energy-delta width w = 0.01
(sigma_E = w (E_in + E_out)/2), multiplicity n_alpha^a = 2 (Eq. 12). Rates are recorded on 100
log-spaced points over [0.1, 20] -- a subrange of the solver grid, not a change to it.

Run: venv/bin/python paper/best_baseline.py                            (~5 min, single process)
     venv/bin/python paper/best_baseline.py --n-grid 20 --neval 1e4    (pipeline check, <1 min)

Two implementation notes:

  * BEST parallelises over grid points with MPI, one cached Vegas integrator per rank reused
    across that rank's points ("integrator reuse", Sec. III D; App. C notes that nitn = 2 only
    suffices because of it). The rank count behind Fig. 2 is not recorded, so this script takes
    the one-rank limit: a single integrator adapting over the whole grid in ascending order --
    both the simplest way to run it and the best-adapted one. Measured on the 200-point grid,
    the per-point MC error is 1.6% under full reuse, 2.0% under 16 blocks (results
    statistically indistinguishable, median pull 0.8 sigma) and 7.5% with a fresh integrator
    per point, whose scatter is visibly larger than Fig. 2's.

  * BEST's `_compute_rates_vegas` returns means only, so the loop below mirrors
    `besthep.BEST.compute_collision_rate` in order to keep the Vegas `sdev`. Everything it
    calls -- integrator setup, integrand, multiplicity, the rel_err > 1 drop rule -- is BEST's.

The map is warmed on a discarded pass before the first recorded point. BEST preserves it across
grid points *and time steps* (Sec. III D), so in an evolution run no map is ever cold; only a
one-shot t=0 benchmark starts from scratch, and without the warm-up the first four points carry
an inflated MC error (5.8%, 3.0%, 1.9%, 1.5% against a settled 1.3%) that is an artefact of the
benchmark rather than of the method. The pass costs one grid point's worth of evaluations.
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
# the official solver, https://github.com/best-hep/best, cloned next to this repo
BEST_DIR = os.environ.get("BEST_DIR", os.path.normpath(os.path.join(HERE, "..", "..", "best")))

# --- paper Sec. V.A / compare_rates.py --------------------------------------------------------
# The solver grid and the recorded grid are deliberately different. q_min/q_max set BEST's Vegas
# integration domain (setup_collision_integrator builds [q_min, q_max] per momentum) as well as
# the log grid f is interpolated on, so shrinking them would truncate real phase space and bias
# BEST near the upper end. They stay at the paper's own values; only the p1 points we evaluate and
# record are restricted, which costs BEST nothing (collision_integrand_batch takes p1 as a float,
# not a grid index).
Q_MIN, Q_MAX = 0.1, 50.0
SOLVER_N_GRID = 272  # paper Sec. V.A ("all runs"); the shipped compare_rates.py has 200
P_MAX = 20.0  # recorded range: beyond it |C| is ~1e-11 of its peak and the figure shows noise only
N_GRID = 100  # recorded points; must equal _COLLISION_N_GRID in experiments/best/experiment.py
COUPLING = 1.0  # lambda
MASS = 1.0  # m_phi (right panel of Fig. 2; the left panel is m_phi = 0)
NEVAL = int(1e6)
NITN = 2
ALPHA = 0.5
DELTA_WIDTH = 0.01  # fractional width w of the Gaussian energy delta, Eq. (15)
MULT = 2.0  # n_alpha^a for phi phi <-> phi phi, Eq. (12); BEST applies it in the callers
SEED = 0
WARMUP_NITN = 10  # discarded adaptation pass at p = q_min, at neval/WARMUP_NITN per iteration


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


# --- BEST's own initial condition and matrix element (compare_rates.py, verbatim) --------------
def init_nonthermal(r, r0=3.0, width=2.0, amplitude=1.0):
    return amplitude / (1 + np.exp((r - r0) / width))


def matrix_element_constant(momenta, coupling):
    if momenta is not None and momenta.ndim == 3:
        return np.full(momenta.shape[2], coupling**2)
    return coupling**2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-grid", type=int, default=N_GRID)
    ap.add_argument("--neval", type=float, default=NEVAL)
    ap.add_argument("--seed", type=int, default=SEED)
    args = ap.parse_args()
    neval = int(args.neval)

    gvar.ranseed(args.seed)
    install_mpi_stub()
    sys.path.insert(0, BEST_DIR)
    from besthep import BEST

    solver = BEST(q_min=Q_MIN, q_max=Q_MAX, n_grid=SOLVER_N_GRID)
    solver.initialize_species("phi", init_nonthermal, stat="boson", mass=MASS)
    solver.add_process(
        "phi_2to2",
        ["phi", "phi"],
        ["phi", "phi"],
        matrix_element_constant,
        coupling=COUPLING,
        neval=neval,
        nitn=NITN,
        delta_width=DELTA_WIDTH,
    )
    integrators = {
        mode: solver.setup_collision_integrator("phi_2to2", 0, mode)
        for mode in ("forward", "backward")
    }

    # our own output grid, NOT solver.r_grids["phi"] -- see the Q_MAX/P_MAX comment above
    p = np.logspace(np.log10(Q_MIN), np.log10(P_MAX), args.n_grid)

    def integrate(p1, nitn, neval):
        return {
            mode: integ(
                solver.collision_integrand_batch(
                    "phi_2to2", "phi", float(p1), DELTA_WIDTH, mode=mode, t=0.0
                ),
                nitn=nitn,
                neval=neval,
                alpha=ALPHA,
            )
            for mode, integ in integrators.items()
        }

    integrate(p[0], WARMUP_NITN, neval // WARMUP_NITN)  # discarded; see the module docstring

    C, C_std = np.zeros(len(p)), np.zeros(len(p))
    n_dropped = 0
    t0 = time.time()
    for i, p1 in enumerate(p):
        res = integrate(p1, NITN, neval)
        # BEST discards a contribution whose Vegas error exceeds its value, leaving C = 0 there.
        if any(v.mean != 0 and v.sdev / abs(v.mean) > 1.0 for v in res.values()):
            n_dropped += 1
            continue
        C[i] = MULT * (res["backward"].mean - res["forward"].mean)
        C_std[i] = MULT * np.hypot(res["forward"].sdev, res["backward"].sdev)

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

    meta = dict(
        source="BEST (arXiv:2603.28848) Fig. 2 right panel, via best/scripts/compare_rates.py",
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
        multiplicity=MULT,
        seed=args.seed,
        warmup=f"nitn={WARMUP_NITN}, neval={neval // WARMUP_NITN} at p=q_min, discarded",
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
    out = os.path.join(HERE, "best_baseline.npz")
    np.savez(out, p=p, C=C, C_std=C_std, meta=json.dumps(meta))

    print(f"\n{'p':>10} {'C':>13} {'C_std':>11} {'rel':>7}")
    for i in np.linspace(0, len(p) - 1, min(12, len(p)), dtype=int):
        print(f"{p[i]:10.3f} {C[i]:13.4e} {C_std[i]:11.3e} {C_std[i] / abs(C[i]):7.3f}")
    big = np.abs(C) > 0.02 * np.abs(C).max()
    print(
        f"\nmedian rel. MC error where |C| is sizable: {np.median(C_std[big] / np.abs(C[big])):.4f}"
    )
    print(f"dropped (rel_err > 1): {n_dropped};  wall {wall:.0f}s")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
