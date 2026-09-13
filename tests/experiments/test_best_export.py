"""The paper npz contract for the BEST Fig-2 collision curves: filenames, key sets and the grid."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from omegaconf import OmegaConf

from experiments.best.export import (
    COLLISION_N_GRID,
    COLLISION_P_MAX,
    COLLISION_P_MIN,
    save_collision_npz,
)

BASELINE_NPZ = (
    Path(__file__).resolve().parents[2] / "paper" / "best_collision" / "best_baseline.npz"
)


def _curve(n, scale, mc=True):
    curve = {"y": torch.linspace(0.1, 50.0, n), "net": scale * torch.ones(n)}
    if mc:
        curve["net_std"] = 0.1 * scale * torch.ones(n)
    return curve


def _experiment(tmp_path, collision_data, prefix="beans_collision"):
    cfg = OmegaConf.create(
        {
            "save": True,
            "base_dir": str(tmp_path),
            "exp_name": "best_2to2_collision",
            "run_dir": str(tmp_path / "test_0000"),
            "run_idx": 0,
            "seed": 0,
            "jobid": None,
            "model": {"coupling": 1.5},
            "evaluation": {"collision_npz_dir": "paper", "collision_npz_prefix": prefix},
        }
    )
    return SimpleNamespace(
        cfg=cfg,
        device=torch.device("cpu"),
        collision_data=collision_data,
        particles=[SimpleNamespace(get_mass=lambda: torch.ones(1))],
        pretrain_rel_l2=7.65e-5,
    )


def _written(tmp_path):
    return {p.name for p in (tmp_path / "paper").glob("*.npz")}


def test_collision_npz_roundtrip(tmp_path):
    """One file per curve, C_std on the MC files only, and per-curve meta naming the budget and
    the run without the MC fields leaking into the analytic record."""
    data = {1000: _curve(5, 1.0), 10000: _curve(5, 2.0), "analytic": _curve(5, 3.0, mc=False)}
    save_collision_npz(_experiment(tmp_path, data), {1000: 1000, 10000: 12000}, wall_s=1.0)
    assert _written(tmp_path) == {
        "beans_collision_n1000.npz",
        "beans_collision_n10000.npz",
        "beans_collision_analytic.npz",
    }

    mc = np.load(tmp_path / "paper" / "beans_collision_n10000.npz")
    assert set(mc.files) == {"p", "C", "C_std", "meta"}
    assert np.allclose(mc["C"], 2.0) and np.allclose(mc["C_std"], 0.2)
    mc_meta = json.loads(str(mc["meta"]))
    assert mc_meta["nsamples"] == 10000 and mc_meta["nsamples_drawn"] == 12000
    assert mc_meta["run_name"] == "test_0000" and mc_meta["coupling"] == 1.5
    assert mc_meta["pretrain_rel_l2"] == 7.65e-5

    ana = np.load(tmp_path / "paper" / "beans_collision_analytic.npz")
    assert set(ana.files) == {"p", "C", "meta"}  # deterministic quadrature, so no C_std
    ana_meta = json.loads(str(ana["meta"]))
    assert "nsamples" not in ana_meta and ana_meta["n_grid"] == 5  # off its own array, not the grid
    assert np.allclose(ana["p"], np.linspace(0.1, 50.0, 5))


def test_collision_npz_prefix_separates_the_two_processes(tmp_path):
    """The filename stem is what keeps 2->2 and 2->3 apart in a shared paper/ directory."""
    data = {1000: _curve(5, 1.0), 1000000: _curve(5, 2.0)}
    experiment = _experiment(tmp_path, data, prefix="beans_collision_2to3")
    save_collision_npz(experiment, {1000: 1000, 1000000: 1000000}, wall_s=1.0)
    assert _written(tmp_path) == {
        "beans_collision_2to3_n1000.npz",
        "beans_collision_2to3_n1000000.npz",
    }


def test_collision_npz_skipped_without_a_directory(tmp_path):
    """collision_npz_dir is null in every config that is not a paper export run."""
    experiment = _experiment(tmp_path, {1000: _curve(5, 1.0)})
    experiment.cfg.evaluation.collision_npz_dir = None
    save_collision_npz(experiment, {1000: 1000}, wall_s=1.0)
    assert not (tmp_path / "paper").exists()


def test_collision_grid_matches_best_baseline():
    """beans' collision grid lands element-wise on BEST's, so paper/best_collision.py never
    interpolates. Tolerance is a few ulp: torch's logspace and numpy's differ there."""
    beans = torch.logspace(
        math.log10(COLLISION_P_MIN),
        math.log10(COLLISION_P_MAX),
        COLLISION_N_GRID,
        dtype=torch.float64,  # the experiment runs under use_float64
    ).numpy()

    best = np.load(BASELINE_NPZ)["p"]  # git-tracked, so a miss is a real failure, not a skip
    assert best.shape == beans.shape
    assert np.allclose(beans, best, rtol=1e-12, atol=0.0)
