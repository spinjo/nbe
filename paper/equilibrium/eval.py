"""The npz of equilibrium.py: h and its target of the four converged fits, and <case>_mae.npz, the
validation MAE per iteration of SEEDS runs with natural gradient, Adam and Adam for 10^4 iterations.
The runs are <case>, and <case>_<optimiser>_s<seed> with optimiser in natgrad, adam, adam_long. CPU,
seconds.
"""

import numpy as np

RUNS = "runs/reproduce1/equilibrium_"
OUT = "paper/equilibrium"
CASES = ("boson_m0", "boson_m1", "fermion_m0", "fermion_m1")
MAE_CASES = ("boson_m0", "fermion_m0")
OPTIMISERS = {"natgrad": 1, "adam": 1, "adam_long": 10}  # -> every n-th iteration kept
SEEDS = 10


def fit(case):
    d = np.load(f"{RUNS}{case}/plots_0/mixture.npz")
    np.savez_compressed(f"{OUT}/{case}.npz", y=d["y"], h=d["g_learned"], h_target=d["g_true"])


def mae(case):
    out = {}
    for name, every in OPTIMISERS.items():
        paths = [f"{RUNS}{case}_{name}_s{s}/plots_0/telemetry.npz" for s in range(SEEDS)]
        runs = [np.load(path) for path in paths]
        step = runs[0]["aux/pretrain_val_step"].astype(int)
        keep = (step == 1) | (step % every == 0)
        out[f"{name}_step"] = step[keep]
        out[f"{name}_mae"] = np.stack([d["aux/pretrain_val_mae"][keep] for d in runs])
    np.savez_compressed(f"{OUT}/{case}_mae.npz", **out)


if __name__ == "__main__":
    for case in CASES:
        fit(case)
    for case in MAE_CASES:
        mae(case)
