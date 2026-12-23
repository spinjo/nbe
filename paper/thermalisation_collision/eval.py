"""The npz of thermalisation_collision.py: C[f](p) of the collision operator runs and its MC error,
one column per sampling variant. nbe_<process>.npz: p <= 100; nbe_2to2_y20.npz: BEST's grid p <= 20,
with the semi-analytical rate. The runs are collision_<process>_<variant> and
collision_2to2_y20_<variant>, each with evaluation.collision_npz_dir set to its own directory. CPU,
seconds.
"""

import glob

import numpy as np

RUNS = "runs/reproduce1/collision_"
OUT = "paper/thermalisation_collision"
SIDES = ("2to2", "3to2", "2to3", "4to2", "3to3", "2to4", "5to2", "4to3", "3to4", "2to5", "5to5")
VARIANTS = ("plain", "madnis", "backward", "backward_madnis")
NSAMPLES = 10**6


def curves(name, variants):
    out = {}
    for variant in variants:
        (path,) = glob.glob(f"{RUNS}{name}_{variant}/nbe_collision*_n{NSAMPLES}.npz")
        d = np.load(path)
        out |= {"p": d["p"], f"C_{variant}": d["C"], f"C_std_{variant}": d["C_std"]}
    return out


if __name__ == "__main__":
    for side in SIDES:
        np.savez_compressed(f"{OUT}/nbe_{side}.npz", **curves(side, VARIANTS))
    exact, dense = (
        np.load(f"{RUNS}2to2_y20_plain/nbe_collision_{k}.npz")
        for k in ("analytic", "analytic_dense")
    )
    np.savez_compressed(
        f"{OUT}/nbe_2to2_y20.npz",
        **curves("2to2_y20", VARIANTS[:2]),
        C_analytic=exact["C"],
        p_dense=dense["p"],
        C_analytic_dense=dense["C"],
    )
