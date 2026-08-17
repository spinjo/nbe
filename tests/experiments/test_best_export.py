"""The paper npz contract for the BEST Fig-2 collision curves: filenames, key sets and the grid.
Pure round-trip on synthetic data -- no experiment is constructed, per the standing no-heavy-e2e
preference."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.best.experiment import BestThermalizationExperiment
from experiments.best.export import write_collision_npz

BASELINE_NPZ = Path(__file__).resolve().parents[2] / "paper" / "best_baseline.npz"


def _curve(n, scale):
    return {
        "y": torch.linspace(0.1, 50.0, n),
        "net": scale * torch.ones(n),
        "net_std": 0.1 * scale * torch.ones(n),
    }


def test_collision_npz_roundtrip(tmp_path):
    """One file per curve; MC files carry C_std, the analytic file does not (deterministic
    quadrature); per-curve meta identifies the kind and the budget, and the analytic quadrature
    fields never leak into an MC record."""
    data = {1000: _curve(5, 1.0), 10000: _curve(5, 2.0), "analytic": _curve(5, 3.0)}
    meta_common = {"n_grid": 5, "run_name": "test_0000"}

    paths = write_collision_npz(
        str(tmp_path),
        data,
        meta_common,
        quadrature={"n_F": 200},
        chunking={1000: {"accumulate": 1}},
    )
    assert {p.rsplit("/", 1)[-1] for p in paths} == {
        "beans_collision_n1000.npz",
        "beans_collision_n10000.npz",
        "beans_collision_analytic.npz",
    }

    mc = np.load(tmp_path / "beans_collision_n10000.npz")
    assert set(mc.files) == {"p", "C", "C_std", "meta"}
    assert np.allclose(mc["C"], 2.0) and np.allclose(mc["C_std"], 0.2)
    mc_meta = json.loads(str(mc["meta"]))
    assert mc_meta["kind"] == "beans_mc" and mc_meta["nsamples"] == 10000
    assert mc_meta["run_name"] == "test_0000" and "accumulate" not in mc_meta
    assert "n_F" not in mc_meta  # the analytic quadrature fields stay on the analytic records
    assert (
        json.loads(str(np.load(tmp_path / "beans_collision_n1000.npz")["meta"]))["accumulate"] == 1
    )

    ana = np.load(tmp_path / "beans_collision_analytic.npz")
    assert set(ana.files) == {"p", "C", "meta"}  # no C_std by design
    ana_meta = json.loads(str(ana["meta"]))
    assert ana_meta["kind"] == "beans_analytic" and ana_meta["n_F"] == 200
    assert np.allclose(ana["p"], np.linspace(0.1, 50.0, 5))


def test_collision_npz_prefix_separates_the_two_processes(tmp_path):
    """2->2 and 2->3 export into the same paper/ directory, so the stem is what keeps them apart.
    The 2->3 set carries no analytic curve (analytic.py is 2->2 only)."""
    data = {1000: _curve(5, 1.0), 1000000: _curve(5, 2.0)}
    paths = write_collision_npz(str(tmp_path), data, {}, prefix="beans_collision_2to3")
    assert {p.rsplit("/", 1)[-1] for p in paths} == {
        "beans_collision_2to3_n1000.npz",
        "beans_collision_2to3_n1000000.npz",
    }
    # and the default stem is untouched, so paper/best_collision.py's 2->2 glob still matches
    assert write_collision_npz(str(tmp_path), {1000: _curve(5, 1.0)}, {})[0].endswith(
        "beans_collision_n1000.npz"
    )


def test_collision_grid_matches_best_baseline():
    """beans' collision grid must land element-wise on BEST's, so paper/best_collision.py never
    interpolates. Tolerance is 1 ulp: torch's 10**linspace and numpy's logspace differ there."""
    assert BestThermalizationExperiment._COLLISION_N_GRID == 100
    beans = (
        10
        ** torch.linspace(
            math.log10(BestThermalizationExperiment._COLLISION_P_MIN),
            math.log10(BestThermalizationExperiment._COLLISION_P_MAX),
            BestThermalizationExperiment._COLLISION_N_GRID,
            dtype=torch.float64,  # the experiment runs under use_float64
        )
    ).numpy()

    best = np.load(BASELINE_NPZ)["p"]  # git-tracked, so a miss is a real failure, not a skip
    assert best.shape == beans.shape
    assert np.allclose(beans, best, rtol=1e-12, atol=0.0)
