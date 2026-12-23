"""thermalisation_evolution.npz for thermalisation_evolution.py: n/n0 and rho/rho0 over t of the
coupling-conditional march. CPU, seconds."""

import numpy as np

RUN = "runs/reproduce1/thermalisation_2to3_cond"
OUT = "paper/thermalisation_evolution"

if __name__ == "__main__":
    d = np.load(f"{RUN}/plots_0/coupling.npz")
    np.savez_compressed(
        f"{OUT}/thermalisation_evolution.npz",
        coupling=d["couplings"],
        t=d["t"],
        n=d["n_over_n0"],
        e=d["e_over_e0"],
    )
