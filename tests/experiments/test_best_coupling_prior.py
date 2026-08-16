"""best/'s coupling conditioning: |M|^2 = coupling^2 * scale(condition), read off the LIVE prepared condition.

Unit-level only (per the standing no-heavy-e2e preference): the amplitude and the prior wiring, not
a march."""

import json

import numpy as np
import pytest
import torch

from beans.conditioning import ConditionPrior, LogAxis
from beans.particle import LearnedParticle
from experiments.best.bath import BestCollisionTerm, Cannibal2to3, Elastic2to2


@pytest.fixture(autouse=True)
def _fp64():
    torch.set_default_dtype(torch.float64)


def _particle(condition_dim):
    from functools import partial

    from beans.mlp import MLP

    return LearnedParticle(
        net=partial(MLP, hidden_channels=8, hidden_layers=2, activation="tanh"),
        condition_dim=condition_dim,
        mass=1.0,
        mass0=1.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(n_dist=4, conc_mean=2, conc_std=5, rate_mean=1, rate_std=1),
    )


def _term(prior, particle, coupling=2.0):
    return BestCollisionTerm(
        idxs_in=(0, 0),
        idxs_out=(0, 0),
        particles=[particle],
        coupling=coupling,
        condition_prior=prior,
        multiplicity=2.0,
    )


def test_amplitude_is_the_plain_scalar_without_a_prior():
    """Absent prior, or one whose axis was switched off at the config surface -> exactly the historic
    constant coupling^2, no per-row tensor."""
    p = _particle(0)
    p.prepare(torch.zeros(3, 0))
    for prior in (None, ConditionPrior(), ConditionPrior(coupling=None)):
        term = _term(prior, p)
        assert term.coupling_sq() == pytest.approx(4.0)
        amp, _ = term.get_amplitude(torch.ones(3, 5, 2, 4))
        assert amp.shape == (3, 5)
        assert torch.allclose(amp, torch.full((3, 5), 4.0))


def test_amplitude_follows_the_live_rho_row_by_row():
    """The row that supplies f and the row that supplies lambda^2 are the same row: re-preparing the
    particle at different control points must move the amplitude with it, with no separate call."""
    prior = ConditionPrior(coupling=LogAxis(1.0))
    p = _particle(prior.dim)
    term = _term(prior, p)
    condition = torch.tensor([[-1.0], [0.0], [0.5], [1.0]])
    p.prepare(condition)
    amp, _ = term.get_amplitude(torch.ones(4, 6, 2, 4))
    assert amp.shape == (4, 6)
    expect = 4.0 * 10.0 ** (1.0 * condition.reshape(-1))
    assert torch.allclose(amp, expect.unsqueeze(-1).expand(4, 6))

    p.prepare(torch.zeros(4, 1))  # re-prepare -> the amplitude follows, no restaging needed
    amp2, _ = term.get_amplitude(torch.ones(4, 6, 2, 4))
    assert torch.allclose(amp2, torch.full((4, 6), 4.0))


def test_coupling_grid_spans_the_prior_in_lambda_not_lambda_squared():
    """log_coupling_width is a half-width in decades of the RATE FACTOR coupling^2, so a width of 1
    means lambda^2 in [0.1, 10] and lambda in [0.316, 3.16]."""
    prior = ConditionPrior(coupling=LogAxis(1.0))
    scale = prior.value("coupling", prior.gate_grid(3))
    assert torch.allclose(scale, torch.tensor([0.1, 1.0, 10.0]))
    lam = [float(s) ** 0.5 for s in scale]
    assert lam[0] == pytest.approx(0.31622776601, rel=1e-9)
    assert lam[2] == pytest.approx(3.1622776601, rel=1e-9)


def test_snapshot_times_are_the_papers_fig34_grid():
    """results.pdf snapshots the paper's window at its own t's; at the shipped t_max that is
    literally BEST Fig 3/4's (0, 5e3, 1e4, 1.5e4, 2e4)."""
    from experiments.best.plots import snapshot_times

    assert snapshot_times(2.0e4) == [0.0, 5e3, 1e4, 1.5e4, 2e4]


@pytest.mark.parametrize(
    ("exp_type", "n_collapse"),
    [("best_2to2", 1), ("best_2to3", 2)],  # 2->2 conserves N, so only T_fit gets a collapse page
)
def test_coupling_page_collapses_an_exactly_rescaled_family(
    exp_type, n_collapse, tmp_path, monkeypatch
):
    """coupling.pdf's whole claim: a family obeying f(t; lambda) == f(lambda^2 t; 1) must show ZERO
    deviation from the reference master curve. Feed it exactly such a family and read the logged
    deviations back; only the RELAXING meters may get a collapse page."""
    import matplotlib
    from omegaconf import OmegaConf

    matplotlib.use("Agg")
    from experiments.best import plots

    lines = []
    monkeypatch.setattr(plots.LOGGER, "info", lines.append)

    lams = [0.5, 1.0, 2.0]
    t = torch.logspace(0, 4, 200)
    # one master curve, sampled per coupling at its OWN rescaled clock u = lambda^2 t
    curves = [[float(1.0 + torch.log10(ti * lam**2)) for lam in lams] for ti in t]
    cfg = OmegaConf.create(
        {
            "exp_type": exp_type,
            "exp_name": exp_type,
            "run_dir": f"runs/{exp_type}/rho_s0",  # coupling.npz's meta names the run it came from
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
    # the curves are persisted too, so the paper figure never needs the (hours-long) march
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


@pytest.mark.parametrize("bath_cls", [Elastic2to2, Cannibal2to3])
def test_every_process_of_a_bath_gets_the_prior(bath_cls):
    """2->3 decomposes into C2 and C3 and BOTH carry |M|^2 = coupling^2, so a prior reaching only one
    of them would silently rescale the channels against each other."""
    prior = ConditionPrior(coupling=LogAxis(0.5))
    p = _particle(prior.dim)
    bath = bath_cls(coupling=1.5, particles=[p], mP=1.0, mass0=1.0, condition_prior=prior)
    assert bath.process_list
    for proc in bath.process_list:
        assert proc.condition_prior is prior
        assert proc.coupling == 1.5
