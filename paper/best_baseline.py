"""BEST's own collision-rate baseline, run through BEST's code, for two processes.

`--process 2to2` (default) is Fig. 2's right/massive panel, phi phi -> phi phi; `--process 2to3` is
Fig. 4's cannibal, phi phi <-> phi phi phi. Each produces C[f](p) and its Monte-Carlo error on the
same momentum grid beans records, for overlaying beans' `best_*_collision` output on the paper's
reference points.

Setup follows Yoon, arXiv:2603.28848 Sec. V.A + App. C and `best/scripts/compare_rates.py`:
single scalar phi, |M|^2 = lambda^2 = 1, m_phi = 1, H = 0, f0(p) = 1/(1 + exp((p - 3)/2)), solver
grid q in [0.1, 50] with 272 log-spaced points, Vegas neval = 1e6, nitn = 2, alpha = 0.5, fractional
energy-delta width w = 0.01 (sigma_E = w (E_in + E_out)/2). Rates are recorded on 100 log-spaced
points over [0.1, 20] -- a subrange of the solver grid, not a change to it.

Run: venv/bin/python paper/best_baseline.py                          (~3 min, single process)
     venv/bin/python paper/best_baseline.py --process 2to3           (~9 min: 8 Vegas integrals per
                                                                     point in 9-D, not 4 in 6-D)
     venv/bin/python paper/best_baseline.py --n-grid 20 --neval 1e4  (pipeline check, <1 min,
                                                                     writes *_check.npz)

Three implementation notes:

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

  * The two processes differ only in their SLOTS. For phi phi -> phi phi the observed phi appears
    twice on each side of an otherwise symmetric reaction, so `_compute_rates_vegas` takes one pass
    with the target auto-placed on the input side and weights it by 2. For phi phi <-> phi phi phi
    the sides are not interchangeable, so it takes two passes -- target forced onto the input side
    (weight 2) and onto the output side (weight 3) -- with a separate integrator cache each
    (`_integrator_suffix`). `SLOTS` below is exactly that table; the observed-side sign is already
    folded into BEST's integrand, which is why `backward - forward` is the rate on both slots.

The map is warmed on a discarded pass before the first recorded point. BEST preserves it across
grid points *and time steps* (Sec. III D), so in an evolution run no map is ever cold; only a
one-shot t=0 benchmark starts from scratch, and without the warm-up the first four points carry
an inflated MC error (5.8%, 3.0%, 1.9%, 1.5% against a settled 1.3%) that is an artefact of the
benchmark rather than of the method. The pass costs one grid point's worth of evaluations, per slot.

BEST's own 2->3 example (`best/examples/2to3m1.py`) runs neval = 1e7; this script keeps 1e6 for both
processes, so the two baselines are quoted at the same budget. The recorded MC error says what that
costs.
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
SEED = 0
WARMUP_NITN = 10  # discarded adaptation pass at p = q_min, at neval/WARMUP_NITN per iteration

# (force_target_side, integrator_suffix, multiplicity n_alpha^a of Eq. 12) per pass, mirroring
# besthep._compute_rates_vegas. None/"" is its symmetric branch, which places the target itself.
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


# --- BEST's own initial condition and matrix element (compare_rates.py, verbatim) --------------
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
        """One cached forward/backward pair per slot. Both attributes are BEST's own switches:
        `_integrator_suffix` keys the cache, `_force_target_side` is read again inside
        `collision_integrand_batch`, so they must stay set while the integrand is built."""
        solver._force_target_side, solver._integrator_suffix = side, suffix
        return {m: solver.setup_collision_integrator(proc, 0, m) for m in ("forward", "backward")}

    integrators = [
        (integrators_for(side, suffix), side, suffix, mult) for side, suffix, mult in slots
    ]

    # our own output grid, NOT solver.r_grids["phi"] -- see the Q_MAX/P_MAX comment above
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

    for integs, side, suffix, _ in integrators:  # discarded; see the module docstring
        integrate(integs, side, suffix, p[0], WARMUP_NITN, neval // WARMUP_NITN)

    C, C_std = np.zeros(len(p)), np.zeros(len(p))
    n_dropped = 0
    t0 = time.time()
    for i, p1 in enumerate(p):
        var = 0.0
        for integs, side, suffix, mult in integrators:
            res = integrate(integs, side, suffix, p1, NITN, neval)
            # BEST discards a slot whose Vegas error exceeds its value, leaving it out of C. With a
            # single slot (2->2) that empties the point, exactly as before.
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
        # what one recorded point actually costs: nitn iterations of neval, per mode, per slot. Not
        # the same as `neval`, and not the same count on the two processes --
        # paper/best_collision.py reads this for its samples-per-point column.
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
    # a reduced pipeline check must not overwrite the reference the collision figure is measured
    # against; its npz is not one anyone wants to keep either
    reference = args.n_grid == N_GRID and neval == NEVAL
    stem = "best_baseline" if args.process == "2to2" else f"best_baseline_{args.process}"
    out = os.path.join(HERE, f"{stem}.npz" if reference else f"{stem}_check.npz")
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
