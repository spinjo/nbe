"""best/: the coupling-conditioned amplitude, the Fig-2 collision npz and the coupling page."""

import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from omegaconf import OmegaConf

from beans.condition import ConditionPrior, LogAxis
from beans.particle import LearnedParticle
from experiments.best.bath import BestCollisionTerm
from experiments.best.export import (
    COLLISION_N_GRID,
    COLLISION_P_MAX,
    COLLISION_P_MIN,
    save_collision_npz,
)
from tests.conftest import GEN_KWARGS, TINY_MLP

BASELINE_NPZ = (
    Path(__file__).resolve().parents[2] / "paper" / "best_collision" / "best_baseline.npz"
)


def test_amplitude_follows_live_rho_per_row():
    prior = ConditionPrior(coupling=LogAxis(1.0))
    p = LearnedParticle(
        net=TINY_MLP,
        condition_dim=prior.dim,
        mass=1.0,
        mass0=1.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(GEN_KWARGS, n_dist=4),
    )
    term = BestCollisionTerm(
        idxs_in=(0, 0), idxs_out=(0, 0), particles=[p], coupling=2.0, condition_prior=prior
    )
    condition = torch.tensor([[-1.0], [0.0], [0.5], [1.0]])
    p.prepare(condition)
    amp = term.get_amplitude(torch.ones(4, 6, 2, 4))
    assert amp.shape == (4, 1) and torch.allclose(amp, 4.0 * 10.0**condition)

    p.prepare(torch.zeros(4, 1))
    amp2 = term.get_amplitude(torch.ones(4, 6, 2, 4))
    assert torch.allclose(amp2, torch.full((4, 1), 4.0))


def _curve(n, scale, mc=True):
    curve = {"y": torch.linspace(0.1, 50.0, n), "net": scale * torch.ones(n)}
    if mc:
        curve["net_std"] = 0.1 * scale * torch.ones(n)
    return curve


def test_collision_npz_roundtrip(tmp_path):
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
            "evaluation": {
                "collision_npz_dir": "paper",
                "collision_npz_prefix": "beans_collision",
            },
        }
    )
    data = {1000: _curve(5, 1.0), 10000: _curve(5, 2.0), "analytic": _curve(5, 3.0, mc=False)}
    experiment = SimpleNamespace(
        cfg=cfg,
        device=torch.device("cpu"),
        collision_data=data,
        particles=[SimpleNamespace(get_mass=lambda: torch.ones(1))],
        pretrain_rel_l2=7.65e-5,
    )
    save_collision_npz(experiment, {1000: 1000, 10000: 12000}, wall_s=1.0)
    assert {p.name for p in (tmp_path / "paper").glob("*.npz")} == {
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
    assert set(ana.files) == {"p", "C", "meta"}
    ana_meta = json.loads(str(ana["meta"]))
    assert "nsamples" not in ana_meta and ana_meta["n_grid"] == 5  # off its own array
    assert np.allclose(ana["p"], np.linspace(0.1, 50.0, 5))


def test_collision_grid_matches_best_baseline():
    """paper/best_collision.py never interpolates; a few ulp separate torch and numpy logspace."""
    beans = torch.logspace(
        math.log10(COLLISION_P_MIN),
        math.log10(COLLISION_P_MAX),
        COLLISION_N_GRID,
        dtype=torch.float64,
    ).numpy()
    best = np.load(BASELINE_NPZ)["p"]  # git-tracked, so a miss is a real failure, not a skip
    assert best.shape == beans.shape
    assert np.allclose(beans, best, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize(
    ("exp_type", "n_collapse"),
    [("best_2to2", 1), ("best_2to3", 2)],  # 2->2 conserves N, so only T_fit gets a collapse page
)
def test_coupling_page_collapses_rescaled_family(exp_type, n_collapse, tmp_path, monkeypatch):
    """f(t; lambda) == f(lambda^2 t; 1) shows no deviation; only relaxing meters get a page."""
    import matplotlib  # local: importing the plots module at collection would set the backend

    matplotlib.use("Agg")
    from experiments.best import plots

    lines = []
    monkeypatch.setattr(plots.LOGGER, "info", lines.append)

    lams = [0.5, 1.0, 2.0]
    t = torch.logspace(0, 4, 200)
    curves = [[float(1.0 + torch.log10(ti * lam**2)) for lam in lams] for ti in t]
    cfg = OmegaConf.create(
        {
            "exp_type": exp_type,
            "exp_name": exp_type,
            "seed": 0,
            "model": {"mass": 1.0, "coupling": 1.0, "log_coupling_width": 1.0},
            "evolution": {"t_max": 2.0e4},
            "training": {"batchsize": 300},
            "collision": {"nsamples": 400, "accumulate_nsamples": 1},
        }
    )
    plots._plot_coupling(
        cfg,
        str(tmp_path),
        dict(
            couplings=lams,
            number_changing=exp_type == "best_2to3",
            march_logx=t.tolist(),
            march_n_lam=curves,
            n_start_lam=[1.0] * 3,
            march_e_lam=curves,
            e_start_lam=[1.0] * 3,
            march_T_lam=curves,
        ),
    )
    assert (tmp_path / "coupling.pdf").stat().st_size > 0
    npz = np.load(tmp_path / "coupling.npz")
    assert npz["couplings"].tolist() == lams
    assert npz["n_over_n0"].shape == (len(t), len(lams))
    assert npz["e_over_e0"].shape == (len(t), len(lams))
    assert npz["n0"].tolist() == npz["e0"].tolist() == [1.0] * 3
    assert np.allclose(npz["lam2"], [0.25, 1.0, 4.0])
    assert json.loads(str(npz["meta"]))["exp_type"] == exp_type
    collapse_lines = [ln for ln in lines if ln.startswith("Collapse")]
    assert len(collapse_lines) == n_collapse
    for ln in collapse_lines:
        devs = [float(part.split(":")[1]) for part in ln.split("= ")[1].split()]
        assert max(devs) < 1e-3  # log-grid interpolation of a log curve, not a fit error
