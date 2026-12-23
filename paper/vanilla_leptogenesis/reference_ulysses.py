"""reference_ulysses302_*.csv: ULYSSES v3.0.2 EtaB_1BE1F_CaseS2 (2605.16540 Case S2) run as shipped,
with K and epsilon set directly (k1 and epsilon1ab overridden). Runs in the ULYSSES venv, from the
repository root:

  <venv>/bin/python -I paper/vanilla_leptogenesis/reference_ulysses.py fig5 <eps> [thermal]
  <venv>/bin/python -I paper/vanilla_leptogenesis/reference_ulysses.py kappa

fig5: K = 0.1, 10 on z = 0.01..20 from f_N(z0) = 0 or f_N^eq (thermal), at 2605 Fig. 5's epsilon
(not printed there; 4.156e-7 reproduces its curves). kappa: the final efficiency kappa_f = (4/3)
|N_B-L(z_end)| / epsilon on the conditional pages' 21 K, both starts, epsilon 1e-6.
"""

import multiprocessing
import os
import subprocess
import sys
import time

import numpy as np
from ulysses.etab1BE1F_CaseS2 import EtaB_1BE1F_CaseS2

HERE = os.path.dirname(os.path.abspath(__file__))
CLONE = os.path.join(HERE, "..", "..", "..", "ulysses", "ulysses")
FIG5_K = (0.1, 10.0)
FIG5_Z = (1e-2, 20.0)
KAPPA_K = tuple(10.0 ** (k / 10) for k in range(-10, 11))
KAPPA_PROCS = 4
KAPPA_EPS = 1e-6
KAPPA_Z0 = 1e-2


class FixedK(EtaB_1BE1F_CaseS2):
    """The shipped class at a given K and epsilon (split evenly over the flavours)."""

    def __init__(self, K, eps, **kwargs):
        super().__init__(**kwargs)
        self._k_in, self._eps_in = K, eps

    @property
    def k1(self):
        return self._k_in

    def epsilon1ab(self, a, b):
        return self._eps_in / 3.0 if a == b else 0.0


def run(K, eps, zmin, zmax, ic):
    """(z, N_B-L) of one shipped CaseS2 solve."""
    model = FixedK(K, eps, zmin=zmin, zmax=zmax, initial_abundance=ic)
    _ = model.EtaB  # the property runs the solve
    return model.ys[:, 0], model.ys[:, 1]


def _tag(K):
    return f"k{K:g}".replace(".", "p")


def _sha():
    out = subprocess.check_output(["git", "-C", CLONE, "describe", "--tags", "--always"], text=True)
    sha = subprocess.check_output(["git", "-C", CLONE, "rev-parse", "--short", "HEAD"], text=True)
    return f"{out.strip()} {sha.strip()}"


def _write(path, header, names, cols):
    with open(path, "w") as f:
        for line in header:
            f.write(f"# {line}\n")
        f.write(",".join(names) + "\n")
        for row in zip(*cols, strict=True):
            f.write(",".join(v if isinstance(v, str) else f"{v:.10e}" for v in row) + "\n")


def fig5(eps, thermal=False):
    sha = _sha()
    for K in FIG5_K:
        t0 = time.time()
        z, n = run(K, eps, *FIG5_Z, ic=int(thermal))
        head = [
            f"ULYSSES {sha} EtaB_1BE1F_CaseS2 as shipped "
            f"(paper/vanilla_leptogenesis/reference_ulysses.py fig5{' thermal' * thermal}), "
            f"K = {K:g}, eps = {eps:.6g}, "
            f"f_N(z0 = {FIG5_Z[0]:g}) = {'f_N^eq' if thermal else '0'}, "
            f"z = {FIG5_Z[0]:g}..{FIG5_Z[1]:g} "
            "on the class's 200 log nodes; N_BL = the class's Nl (signed, per photon); "
            f"wall {time.time() - t0:.0f} s",
            "source: code output",
        ]
        _write(
            os.path.join(
                HERE,
                f"reference_ulysses302_cases2_fig5_{'thermal_' if thermal else ''}{_tag(K)}.csv",
            ),
            head,
            ["z", "N_BL"],
            [z, n],
        )


def _kappa_row(task):
    """One (ic, K) solve of kappa(): the csv row and its wall time."""
    ic, name, K = task
    t0 = time.time()
    z_end = 50.0 if K < 0.1 else 20.0
    z, n = run(float(K), KAPPA_EPS, KAPPA_Z0, z_end, ic=ic)
    i20 = int(np.argmin(abs(z - 20.0)))
    kappa_f = 4.0 / 3.0 * abs(n[-1]) / KAPPA_EPS
    row = (name, K, KAPPA_EPS, z[-1], n[-1], kappa_f, n[i20] / n[-1] - 1.0)
    return row, time.time() - t0


def kappa():
    sha = _sha()
    tasks = [(ic, name, K) for ic, name in ((0, "zero"), (1, "thermal")) for K in KAPPA_K]
    t0 = time.time()
    with multiprocessing.get_context("fork").Pool(KAPPA_PROCS) as pool:
        out = pool.map(_kappa_row, tasks, chunksize=1)  # in task order
    rows, walls = [r for r, _ in out], [w for _, w in out]
    head = [
        f"ULYSSES {sha} EtaB_1BE1F_CaseS2 "
        "(paper/vanilla_leptogenesis/reference_ulysses.py kappa), as shipped; "
        f"eps = {KAPPA_EPS:g} as shipped, z0 = {KAPPA_Z0:g}, "
        "initial_abundance 0 (ic zero) / 1 (thermal), the class's "
        "200 log z nodes to z_end; kappa_f = (4/3) |N_BL(z_end)| / eps; "
        "dN20 = N_BL(z ~ 20)/N_BL(z_end) - 1 "
        f"(window check, 0 where z_end = 20); wall {sum(walls):.0f} s summed over the solves, "
        f"{time.time() - t0:.0f} s elapsed in {KAPPA_PROCS} processes",
        "source: code output",
    ]
    cols = list(zip(*rows, strict=True))
    _write(
        os.path.join(HERE, "reference_ulysses302_kappa.csv"),
        head,
        ["ic", "K", "eps", "z_end", "N_BL", "kappa_f", "dN20"],
        cols,
    )


if __name__ == "__main__":
    if sys.argv[1] == "fig5":
        fig5(float(sys.argv[2]), thermal=sys.argv[3:] == ["thermal"])
    else:
        kappa()
