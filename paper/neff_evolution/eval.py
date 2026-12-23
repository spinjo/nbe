"""{evolution,spectra}.npz for neff_evolution.py, from the neff_precision run and its twin with
equilibrium neutrinos (NBE_mu,T). The march npz carries x, T_EM and the energies of the three mass
eigenstates; each run's endpoint_spectra.npz holds their f at the end of the march on the comoving
grid y. Both are rotated to flavours with the vacuum PMNS, F_a = sum_i |U_ai|^2 F_i. CPU, seconds.
"""

import os
import sys

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import experiments.neff.mixing as mx  # noqa: E402

RUNS = "runs/reproduce1"
OUT = "paper/neff_evolution"


def pmns_sq():
    """P[a, i] = |U_ai|^2, eigenstates in ascending order as in the march."""
    _, U = torch.linalg.eigh(mx.vacuum_matrix(dtype=torch.float64))
    return U.square().numpy()


def endpoint_spectra(run):
    d = np.load(f"{RUNS}/{run}/plots_0/endpoint_spectra.npz")
    return d["z"], pmns_sq() @ np.array([d[f"f_learned_{i}"] for i in range(3)])  # (flavour, y)


def main():
    march = np.load(f"{RUNS}/npz/neff_precision.npz")
    p = pmns_sq()
    np.savez_compressed(
        f"{OUT}/evolution.npz",
        x=march["x"],
        T=march["T_EM_over_T0"],
        rho_nu=march["rho_nu"] @ p.T,
        rho_nu0=p @ march["rho_nu0"],
    )
    y, f = endpoint_spectra("neff_precision")
    _, f_eq = endpoint_spectra("neff_precision_muT")
    np.savez_compressed(f"{OUT}/spectra.npz", y=y, f=f, muT=f_eq)


if __name__ == "__main__":
    main()
