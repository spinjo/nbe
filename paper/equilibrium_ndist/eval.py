"""The npz of equilibrium_ndist.py: h of the fits with M mixture components (runs <case>_n<M>) and
its target. CPU, seconds.
"""

import numpy as np

RUNS = "runs/reproduce1/equilibrium_"
OUT = "paper/equilibrium_ndist"
CASES = ("boson_m0", "boson_m1", "fermion_m0", "fermion_m1")
N_DIST = (3, 5, 10, 50)


def main(case):
    fits = [np.load(f"{RUNS}{case}_n{n}/plots_0/mixture.npz") for n in N_DIST]
    np.savez_compressed(
        f"{OUT}/{case}.npz",
        n_dist=np.array(N_DIST),
        y=fits[0]["y"],
        h=np.stack([d["g_learned"] for d in fits]),
        h_target=fits[0]["g_true"],
    )


if __name__ == "__main__":
    for case in CASES:
        main(case)
