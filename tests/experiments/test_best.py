"""best/: the coupling-conditioned amplitude and the coupling page."""

import json

import numpy as np
import torch
from omegaconf import OmegaConf

from beans.condition import ConditionPrior, LogAxis
from beans.particle import LearnedParticle
from experiments.best.bath import BestCollisionTerm
from tests.conftest import GEN_KWARGS, TINY_MLP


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


def test_coupling_page_collapses_rescaled_family(tmp_path, monkeypatch):
    """f(t; lambda) == f(lambda^2 t; 1) shows no deviation; only relaxing meters get a page."""
    exp_type = "best_2to3"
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
            number_changing=True,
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
    assert len(collapse_lines) == 2
    for ln in collapse_lines:
        devs = [float(part.split(":")[1]) for part in ln.split("= ")[1].split()]
        assert max(devs) < 1e-3  # log-grid interpolation of a log curve, not a fit error
