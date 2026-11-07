"""neff_evolution/neff_spectra.npz for neff_evolution.py's page 2, from two finished neff runs that
differ only in the neutrino particle group: the spectral arm (learned) and the equilibrium-ansatz arm
(equilibrium_fd on every neutrino module).

Each run's plots_0/endpoint_spectra.npz holds f of the three mass eigenstates at the end of the march
on the comoving grid y; they are rotated to flavours with the vacuum PMNS, F_a = sum_i |U_ai|^2 f_i.
"""

import argparse
import json
import os

import numpy as np
import torch

import experiments.neff.mixing as mx

OUT = "paper/neff_evolution/neff_spectra.npz"
SPECIES = ["nu_e", "nu_mu", "nu_tau"]


def pmns_sq():
    """P[a, i] = |U_ai|^2, eigenstates in ascending order as in the march."""
    _, U = torch.linalg.eigh(mx.vacuum_matrix(dtype=torch.float64))
    return U.square().numpy()


def load_arm(exp_dir, run):
    spec = np.load(os.path.join(exp_dir, run, "plots_0", "endpoint_spectra.npz"))
    f = np.array([spec[f"f_learned_{i}"] for i in range(len(SPECIES))])
    return spec["z"], pmns_sq() @ f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir", help="e.g. runs/neff_table")
    ap.add_argument("--spectral", required=True, help="run_name of the learned-spectrum arm")
    ap.add_argument("--ansatz", required=True, help="run_name of the equilibrium_fd arm")
    args = ap.parse_args()

    y, f_spectral = load_arm(args.exp_dir, args.spectral)
    _, f_ansatz = load_arm(args.exp_dir, args.ansatz)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    np.savez(
        OUT,
        y=y,
        f_spectral=f_spectral,  # (species, y)
        f_ansatz=f_ansatz,
        f_equilibrium=1.0 / (np.exp(y) + 1.0),
        meta=json.dumps(dict(species=SPECIES, spectral=args.spectral, ansatz=args.ansatz)),
    )


if __name__ == "__main__":
    main()
