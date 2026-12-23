"""The npz of cosimp.py: Y(z) of the three runs, and spectra.npz, their f(y) at Z. CPU, seconds."""

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
from experiments.cosimp.export_spectra import main as export_spectra  # noqa: E402

RUNS = "runs/reproduce1/cosimp_"
OUT = "paper/cosimp"
VARIANTS = {"f": "learned", "muT": "eq_muT", "mu": "eq_mu"}  # run -> model.variant
Z = (10.0, 14.0, 20.0, 60.0)


def yields(run):
    d = np.load(f"{RUNS}{run}/yields.npz")
    np.savez_compressed(f"{OUT}/{run}.npz", z=d["z"], Y=d["Y"])


def spectra():
    path = f"{RUNS}spectra.npz"
    export_spectra(*(f"{RUNS}{run}" for run in VARIANTS), path)
    d = np.load(path)
    rows = [int(np.argmin(np.abs(d["z"] / z - 1))) for z in Z]
    f = {run: d[f"f_{variant}"][rows] for run, variant in VARIANTS.items()}
    np.savez_compressed(f"{OUT}/spectra.npz", z=d["z"][rows], y=d["q"], **f)


if __name__ == "__main__":
    for run in VARIANTS:
        yields(run)
    spectra()
