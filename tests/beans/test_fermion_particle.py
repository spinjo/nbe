"""Fermion-focused coverage for LearnedParticle / EquilibriumParticle (particle.py) and the
stepper pins. Boson corners are kept alongside so shared-code regressions surface here too."""

import pytest
import torch

from beans.particle import DegenerateProposalError, EquilibriumParticle, LearnedParticle

from ..conftest import GEN_KWARGS, TINY_MLP, direct_particle


def _equi_moments(mass, T, mu, nlag, quadrature="adaptive"):
    # chem_pot carries mu as well: the node escalation only arms on a particle whose own mu can
    # exceed 0, which is how every production caller reaches _get_equi_moments
    p = EquilibriumParticle(
        mass=mass,
        is_boson=False,
        temperature=T,
        dofs=1,
        chem_pot=mu,
        num_quad=nlag,
        quadrature=quadrature,
    )
    Tt = torch.tensor([[T]], dtype=torch.float64)
    mut = torch.tensor([[mu]], dtype=torch.float64)
    mst = torch.tensor([[mass]], dtype=torch.float64)
    return p, p._get_equi_moments(temperature=Tt, chemical_potential=mut, mass=mst)


def _mlp_particle(n_dist=6, mass=0.5, is_boson=True, condition_dim=1, seed=0, **kwargs):
    # condition_dim>0 MLP: distinct condition rows -> distinct per-row params, so a wrong
    # batch/sample pairing cannot hide behind identical rows.
    torch.manual_seed(seed)
    return LearnedParticle(
        net=TINY_MLP,
        condition_dim=condition_dim,
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        generator_kwargs=dict(GEN_KWARGS, n_dist=n_dist),
        **kwargs,
    )


@pytest.mark.parametrize("mass", [0.0, 1.0])
def test_get_f_is_bounded(mass):
    """f = f_bare/(1+f_bare) <= 1 for any generator/eta state (Pauli exclusion)."""
    torch.manual_seed(3)
    p = direct_particle(n_dist=8, mass=mass, is_boson=False)
    p.prepare(torch.zeros(1, 0))
    f = p.get_f(torch.linspace(1e-3, 12.0, 400).unsqueeze(0)).squeeze(0)
    assert (f >= 0).all() and (f <= 1.0).all()


# --- 1-D input pairs diagonally (each y_i at its own control point) for both statistics ------


@pytest.mark.parametrize("is_boson", [True, False])
def test_get_f_and_log_prob_1d_are_diagonal(is_boson):
    p = _mlp_particle(is_boson=is_boson, condition_dim=1, seed=1)
    B = 16
    condition = torch.linspace(-1.0, 1.0, B).unsqueeze(-1)  # distinct rows
    p.prepare(condition)
    y = torch.linspace(0.1, 5.0, B)

    f_1d = p.get_f(y)
    lp_1d = p.get_log_prob(y)
    assert f_1d.shape == (B,)
    assert lp_1d.shape == (B,)

    # row-wise reference: (B, 1) input evaluates row i at its own y_i -> the diagonal
    f_ref = p.get_f(y.unsqueeze(-1)).squeeze(-1)
    lp_ref = p.get_log_prob(y.unsqueeze(-1)).squeeze(-1)
    torch.testing.assert_close(f_1d, f_ref)
    torch.testing.assert_close(lp_1d, lp_ref)


@pytest.mark.parametrize("is_boson", [True, False])
def test_get_log_prob_b1_matches_2d(is_boson):
    # flow-trainer contract: prepared at one control point (B=1), a 1-D (n,) query returns (n,).
    p = _mlp_particle(is_boson=is_boson, condition_dim=1, seed=2)
    p.prepare(torch.zeros(1, 1))
    y = torch.linspace(0.1, 5.0, 20)
    lp = p.get_log_prob(y)
    assert lp.shape == (20,)
    torch.testing.assert_close(lp, p.get_log_prob(y.unsqueeze(0)).squeeze(0))


# --- fractional sampling factors don't crash the sample() count math ------------------------


@pytest.mark.parametrize("is_boson", [True, False])
def test_learned_sample_fractional_factor(is_boson):
    p = _mlp_particle(is_boson=is_boson, condition_dim=0, pauli_oversample=2.5, seed=3)
    p.prepare(torch.zeros(1, 0))
    y, _ = p.sample(nsamples=17)
    assert y.shape == (1, 17)


@pytest.mark.parametrize("is_boson", [True, False])
def test_equilibrium_sample_fractional_factor(is_boson):
    torch.manual_seed(4)
    p = EquilibriumParticle(
        mass=0.5,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        n_dist=20,
        envelope_oversample=2.5,
        pauli_oversample=1.5,
    )
    p.prepare(torch.zeros(1, 0))
    y, _ = p.sample(nsamples=17)
    assert y.shape == (1, 17)


# --- degenerate fermion (mu-m)/T -- quadrature escalation ------------------------------------


def test_degenerate_fermion_escalates():
    """Above (mu-m)/T = 6 the 16-node moment quadrature auto-escalates to 128 nodes, and the
    escalated moments match an explicit 128-node reference. Pinned to laggauss: the escalation guard
    exists for the Laguerre branch, where the Fermi surface sits off the exp(-zeta) node
    support."""
    mass, T, deg = 1.0, 1.0, 10.0
    mu = mass + deg * T
    _, m16 = _equi_moments(mass, T, mu, 16, "laggauss")  # 16 -> auto-escalates internally
    _, m128 = _equi_moments(mass, T, mu, 128, "laggauss")
    for a, b in zip(m16, m128, strict=True):
        torch.testing.assert_close(a, b)


def test_below_threshold_no_escalation():
    """Below the threshold the configured node count is used (moments differ from the escalated
    reference, confirming 16 nodes were actually used)."""
    mass, T, deg = 1.0, 1.0, 2.0  # deg < 6
    mu = mass + deg * T
    _, m16 = _equi_moments(mass, T, mu, 16, "laggauss")
    _, m128 = _equi_moments(mass, T, mu, 128, "laggauss")
    # 16 vs 128 must actually differ here, or the escalation guard would be untested. Pinned to
    # laggauss: adaptive at m/T=1 picks hermgauss, where 16 nodes already match 128.
    assert abs(float(m16[1] / m128[1]) - 1.0) > 1e-5


def test_degenerate_learned_fermion_sample_runs_dry():
    """LearnedParticle.sample raises DegenerateProposalError when the mean Pauli acceptance (norm)
    collapses, driven here by a large forced eta so f -> 1."""
    p = _mlp_particle(is_boson=False, condition_dim=0, mass=0.2, seed=7)
    p.prepare(torch.zeros(1, 0))
    gp = p.net.generator_params  # force a huge eta scale -> f_bare >> 1 -> tiny acceptance norm
    gp.data.copy_(p.generator.mixture.shift_log_norm(gp.data, 15.0))
    p.prepare(torch.zeros(1, 0))
    assert float(p.norm.detach().min()) < 1.0 / (p.pauli_oversample * 200)
    with pytest.raises(DegenerateProposalError, match="acceptance probability is ~0"):
        p.sample(nsamples=4)
