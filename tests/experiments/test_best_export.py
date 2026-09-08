"""The paper npz contract for the BEST Fig-2 collision curves: filenames, key sets and the grid."""

import json
import math
from pathlib import Path

import numpy as np
import torch

from experiments.best.export import (
    ANALYTIC_N_F,
    COLLISION_N_GRID,
    COLLISION_P_MAX,
    COLLISION_P_MIN,
    write_collision_npz,
)

BASELINE_NPZ = (
    Path(__file__).resolve().parents[2] / "paper" / "best_collision" / "best_baseline.npz"
)


def _curve(n, scale):
    return {
        "y": torch.linspace(0.1, 50.0, n),
        "net": scale * torch.ones(n),
        "net_std": 0.1 * scale * torch.ones(n),
    }


def test_collision_npz_roundtrip(tmp_path):
    """One file per curve, C_std on the MC files only, and per-curve meta naming the kind and the
    budget without the analytic quadrature fields leaking into an MC record."""
    data = {1000: _curve(5, 1.0), 10000: _curve(5, 2.0), "analytic": _curve(5, 3.0)}
    meta_common = {"n_grid": 5, "run_name": "test_0000"}

    paths = write_collision_npz(
        str(tmp_path), data, meta_common, {1000: {"accumulate": 1}}, prefix="beans_collision"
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
    assert set(ana.files) == {"p", "C", "meta"}  # deterministic quadrature, so no C_std
    ana_meta = json.loads(str(ana["meta"]))
    assert ana_meta["kind"] == "beans_analytic" and ana_meta["n_F"] == ANALYTIC_N_F
    assert np.allclose(ana["p"], np.linspace(0.1, 50.0, 5))


def test_collision_npz_prefix_separates_the_two_processes(tmp_path):
    """The filename stem is what keeps 2->2 and 2->3 apart in a shared paper/ directory."""
    data = {1000: _curve(5, 1.0), 1000000: _curve(5, 2.0)}
    paths = write_collision_npz(str(tmp_path), data, {}, {}, prefix="beans_collision_2to3")
    assert {p.rsplit("/", 1)[-1] for p in paths} == {
        "beans_collision_2to3_n1000.npz",
        "beans_collision_2to3_n1000000.npz",
    }


def test_collision_grid_matches_best_baseline():
    """beans' collision grid lands element-wise on BEST's, so paper/best_collision.py never
    interpolates. Tolerance is 1 ulp: torch's 10**linspace and numpy's logspace differ there."""
    beans = (
        10
        ** torch.linspace(
            math.log10(COLLISION_P_MIN),
            math.log10(COLLISION_P_MAX),
            COLLISION_N_GRID,
            dtype=torch.float64,  # the experiment runs under use_float64
        )
    ).numpy()

    best = np.load(BASELINE_NPZ)["p"]  # git-tracked, so a miss is a real failure, not a skip
    assert best.shape == beans.shape
    assert np.allclose(beans, best, rtol=1e-12, atol=0.0)
