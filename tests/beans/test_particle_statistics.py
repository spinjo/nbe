"""LearnedParticle and EquilibriumParticle across both statistics, fermion corners included."""

import math

import pytest
import torch

from beans.particle import DegenerateProposalError, EquilibriumParticle, LearnedParticle

from ..conftest import GEN_KWARGS, TINY_MLP, direct_particle


def _equi_moments(mass, T, mu, nlag, quadrature="adaptive", dofs=1):
    # chem_pot carries mu as well: the node escalation only arms on a particle whose own mu can
    # exceed 0, which is how every production caller reaches _get_equi_moments
    p = EquilibriumParticle(
        mass=mass,
        is_boson=False,
        temperature=T,
        dofs=dofs,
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


@pytest.mark.parametrize("is_boson", [True, False])
def test_get_f_and_log_prob_1d_are_diagonal(is_boson):
    """A 1-D y pairs diagonally with the control points: each y_i is evaluated at its own row."""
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
    """The flow-trainer contract: prepared at one control point, a 1-D query returns one value
    per sample."""
    p = _mlp_particle(is_boson=is_boson, condition_dim=1, seed=2)
    p.prepare(torch.zeros(1, 1))
    y = torch.linspace(0.1, 5.0, 20)
    lp = p.get_log_prob(y)
    assert lp.shape == (20,)
    torch.testing.assert_close(lp, p.get_log_prob(y.unsqueeze(0)).squeeze(0))


@pytest.mark.parametrize("is_boson", [True, False])
def test_learned_sample_fractional_factor(is_boson):
    """A fractional oversample factor still yields exactly the requested number of draws."""
    p = _mlp_particle(is_boson=is_boson, condition_dim=0, pauli_oversample=2.5, seed=3)
    p.prepare(torch.zeros(1, 0))
    y, _ = p.sample(nsamples=17)
    assert y.shape == (1, 17)


@pytest.mark.parametrize("is_boson", [True, False])
def test_equilibrium_sample_fractional_factor(is_boson):
    """The same fractional-factor count math on the equilibrium sampler's two oversample stages."""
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


def test_degenerate_fermion_escalates():
    """Past (mu-m)/T = 6 the moment quadrature escalates to 128 nodes and matches an explicit
    reference, on the Laguerre branch the guard exists for."""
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


def test_massless_boson_energy_density_is_the_analytic_constant():
    """A massless boson with 2 dofs carries the analytic pi^2/15 T^4."""
    ph = EquilibriumParticle(
        mass=0.0, is_boson=True, temperature=1.0, dofs=2, mass0=1.0, n_dist=100
    )
    ph.prepare(torch.zeros(1, 0))
    assert float(ph.get_energy_density()[0]) == pytest.approx(math.pi**2 / 15, rel=1e-5)


def test_fermion_moments_match_an_independent_quadrature_reference():
    """Equilibrium fermion moments at m = T = 1, mu = 0, plus the exact rho - 3P = 2 m^2 eta."""
    _, (eta, n, rho, P) = _equi_moments(1.0, 1.0, 0.0, 128, quadrature="hermgauss", dofs=4)
    assert float(n) == pytest.approx(0.3069937319, rel=1e-4)
    assert float(rho) == pytest.approx(1.0628256989, rel=1e-4)
    assert float(P) == pytest.approx(0.3176054867, rel=1e-4)
    assert float(eta) == pytest.approx(0.0550046194, rel=1e-4)
    assert float(rho - 3 * P) == pytest.approx(2 * float(eta), rel=1e-10)
