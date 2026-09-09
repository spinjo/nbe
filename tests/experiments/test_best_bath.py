"""best/'s coupling conditioning: |M|^2 = coupling^2 * scale(condition), off the live condition."""

import torch

from beans.conditioning import ConditionPrior, LogAxis
from beans.particle import LearnedParticle
from experiments.best.bath import BestCollisionTerm
from tests.conftest import GEN_KWARGS, TINY_MLP


def _particle(condition_dim):
    return LearnedParticle(
        net=TINY_MLP,
        condition_dim=condition_dim,
        mass=1.0,
        mass0=1.0,
        is_boson=True,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(GEN_KWARGS, n_dist=4),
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


def test_amplitude_is_the_plain_scalar_without_a_coupling_axis():
    """With an empty prior, or with its coupling axis switched off, the amplitude is the bare
    constant coupling^2 that beans/bath.py multiplies straight into the integrand."""
    p = _particle(0)
    p.prepare(torch.zeros(3, 0))
    for prior in (ConditionPrior(), ConditionPrior(coupling=None)):
        term = _term(prior, p)
        assert term.get_amplitude(torch.ones(3, 5, 2, 4)) == 4.0


def test_amplitude_follows_the_live_rho_row_by_row():
    """Re-preparing the particle at different control points moves the amplitude with it, so the row
    supplying f and the row supplying lambda^2 are the same row."""
    prior = ConditionPrior(coupling=LogAxis(1.0))
    p = _particle(prior.dim)
    term = _term(prior, p)
    condition = torch.tensor([[-1.0], [0.0], [0.5], [1.0]])
    p.prepare(condition)
    integrand = torch.ones(4, 6)  # the (B, N) integrand the amplitude broadcasts against
    amp = term.get_amplitude(torch.ones(4, 6, 2, 4))
    expect = 4.0 * 10.0 ** (1.0 * condition.reshape(-1))
    assert torch.allclose(amp * integrand, expect.unsqueeze(-1).expand(4, 6))

    p.prepare(torch.zeros(4, 1))  # the amplitude follows, no restaging needed
    amp2 = term.get_amplitude(torch.ones(4, 6, 2, 4))
    assert torch.allclose(amp2 * integrand, torch.full((4, 6), 4.0))
