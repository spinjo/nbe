"""{ne_ar,mixture}.npz for noble_gas.py: the species temperatures T(t) of the two runs and their
common limit T_inf (Eq. (76)). CPU, seconds.
"""

import numpy as np

RUNS = {"ne_ar": "runs/reproduce1/noble_gas", "mixture": "runs/reproduce1/noble_gas_mixture"}
OUT = "paper/noble_gas"


def main(name):
    d = np.load(f"{RUNS[name]}/plots_0/noble_gas.npz")
    n = d["mass_densities"] / d["masses"]
    T_inf = np.sum(n * d["temperatures"]) / np.sum(n)  # energy and number conservation
    np.savez_compressed(f"{OUT}/{name}.npz", t=d["t"], T=d["T"], T_inf=T_inf, species=d["species"])


if __name__ == "__main__":
    for name in RUNS:
        main(name)
