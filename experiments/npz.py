"""The one writer behind the paper npz artefacts, shared by the per-experiment export modules."""

import os

import numpy as np


def save_npz(out_dir, name, arrays):
    """np.savez the record as out_dir/name.npz, out_dir created if missing; returns the path."""
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f"{name}.npz")
    np.savez(path, **arrays)
    return path
