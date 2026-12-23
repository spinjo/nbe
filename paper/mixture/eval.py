"""mixture.npz for mixture.py: h, its target and its weighted components of the converged massless
boson fit with 10 mixture components. CPU, seconds.
"""

import numpy as np

RUN = "runs/reproduce1/equilibrium_boson_m0_components"
OUT = "paper/mixture"

if __name__ == "__main__":
    d = np.load(f"{RUN}/plots_0/mixture.npz")
    np.savez_compressed(
        f"{OUT}/mixture.npz",
        y=d["y"],
        h=d["g_learned"],
        h_target=d["g_true"],
        h_components=d["g_components"],
    )
