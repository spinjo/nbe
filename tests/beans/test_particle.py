"""LearnedParticle and EquilibriumParticle: f, log_prob, sampling, moments, logx and reinit."""

import math

import pytest
import scipy.integrate
import torch

from beans.particle import (
    DegenerateProposalError,
    EquilibriumParticle,
    ParticleState,
    boson_moments,
)

from ..conftest import direct_particle, mlp_particle


def _equi_moments(mass, T, mu, nlag, quadrature="adaptive", dofs=1):
    # the node escalation only arms on a particle that learns mu
    p = EquilibriumParticle(
        mass=mass,
        is_boson=False,
        temperature=T,
        dofs=dofs,
        learn_chemical_potential=True,
        num_quad=nlag,
        quadrature=quadrature,
    )
    Tt, mut, mst = (torch.tensor([[v]], dtype=torch.float64) for v in (T, mu, mass))
    return p._get_equi_moments(temperature=Tt, chemical_potential=mut, mass=mst)


@pytest.mark.parametrize("mass", [0.0, 1.0])
def test_get_f_is_bounded(mass):
    """A fermion's f = f_bare/(1+f_bare) stays in [0, 1] (Pauli exclusion)."""
    torch.manual_seed(3)
    p = direct_particle(n_dist=8, mass=mass, is_boson=False)
    p.prepare(torch.zeros(1, 0))
    f = p.get_f(torch.linspace(1e-3, 12.0, 400).unsqueeze(0)).squeeze(0)
    assert (f >= 0).all() and (f <= 1.0).all()


@pytest.mark.parametrize("is_boson", [True, False])
def test_get_f_and_log_prob_1d_are_diagonal(is_boson):
    """A 1-D y pairs diagonally with the control points: each y_i is evaluated at its own row."""
    torch.manual_seed(1)
    p = mlp_particle(mass=0.5, is_boson=is_boson, n_dist=6)
    B = 16
    p.prepare(torch.linspace(-1.0, 1.0, B).unsqueeze(-1))  # distinct rows
    y = torch.linspace(0.1, 5.0, B)
    f_1d, lp_1d = p.get_f(y), p.get_log_prob(y)
    assert f_1d.shape == (B,) and lp_1d.shape == (B,)
    torch.testing.assert_close(f_1d, p.get_f(y.unsqueeze(-1)).squeeze(-1))
    torch.testing.assert_close(lp_1d, p.get_log_prob(y.unsqueeze(-1)).squeeze(-1))


@pytest.mark.parametrize("is_boson", [True, False])
def test_get_log_prob_b1_matches_2d(is_boson):
    """Prepared at one control point, a 1-D query returns one log_prob per sample."""
    torch.manual_seed(2)
    p = mlp_particle(mass=0.5, is_boson=is_boson, n_dist=6)
    p.prepare(torch.zeros(1, 1))
    y = torch.linspace(0.1, 5.0, 20)
    lp = p.get_log_prob(y)
    assert lp.shape == (20,)
    torch.testing.assert_close(lp, p.get_log_prob(y.unsqueeze(0)).squeeze(0))


@pytest.mark.parametrize("equilibrium", [False, True])
@pytest.mark.parametrize("is_boson", [True, False])
def test_sample_fractional_oversample_yields_the_requested_count(equilibrium, is_boson):
    """A fractional Pauli oversample factor still yields exactly the requested number of draws."""
    torch.manual_seed(4)
    kw = dict(mass=0.5, is_boson=is_boson, n_dist=20)
    if equilibrium:
        p = EquilibriumParticle(temperature=1.0, dofs=1, pauli_oversample=1.5, **kw)
    else:
        p = direct_particle(pauli_oversample=2.5, **kw)
    p.prepare(torch.zeros(1, 0))
    y, _ = p.sample(nsamples=17)
    assert y.shape == (1, 17)


def test_degenerate_fermion_escalates_only_past_the_threshold():
    """Past (mu-m)/T = 6 the Laguerre moments escalate to 128 nodes; below it 16 nodes are used."""
    mass, T = 1.0, 1.0
    m16 = _equi_moments(mass, T, mass + 10.0 * T, 16, "laggauss")
    m128 = _equi_moments(mass, T, mass + 10.0 * T, 128, "laggauss")
    for a, b in zip(m16, m128, strict=True):
        torch.testing.assert_close(a, b)
    m16 = _equi_moments(mass, T, mass + 2.0 * T, 16, "laggauss")
    m128 = _equi_moments(mass, T, mass + 2.0 * T, 128, "laggauss")
    assert abs(float(m16[1] / m128[1]) - 1.0) > 1e-5


def test_degenerate_learned_fermion_sample_runs_dry():
    """sample raises DegenerateProposalError once a huge eta collapses the Pauli acceptance."""
    torch.manual_seed(7)
    p = direct_particle(mass=0.2, is_boson=False, n_dist=6)
    gp = p.net.generator_params
    gp.data.copy_(p.generator.mixture.shift_log_norm(gp.data, 15.0))
    p.prepare(torch.zeros(1, 0))
    assert float(p.norm.detach().min()) < 1.0 / (p.pauli_oversample * 200)
    with pytest.raises(DegenerateProposalError, match="acceptance probability is ~0"):
        p.sample(nsamples=4)


def test_massless_boson_energy_density_is_the_analytic_constant():
    """A massless boson with 2 dofs carries the analytic pi^2/15 T^4."""
    ph = EquilibriumParticle(mass=0.0, is_boson=True, temperature=1.0, dofs=2, n_dist=100)
    ph.prepare(torch.zeros(1, 0))
    assert float(ph.get_energy_density()[0]) == pytest.approx(math.pi**2 / 15, rel=1e-12)


def test_massless_boson_f_is_exact_where_the_series_is_not():
    """The massless law is 1/expm1 at every y, also below T/n_dist where the k-series fails."""
    p = EquilibriumParticle(mass=0.0, is_boson=True, temperature=1.3, dofs=2, n_dist=100)
    p.prepare(torch.zeros(1, 0))
    y = torch.tensor([[1.3e-3, 0.13, 3.9]])
    torch.testing.assert_close(p.get_f(y), 1 / torch.expm1(y / 1.3), rtol=1e-12, atol=0)


@pytest.mark.parametrize("g_measure", ["eta", "number", "energy"])
def test_massless_boson_draws_its_own_log_prob(g_measure):
    """E_q[g/q] = int g dy for g = e^-y: the Zipf draw, its tilt and its normalisation agree."""
    torch.manual_seed(0)
    p = EquilibriumParticle(
        mass=0.0, is_boson=True, temperature=1.0, dofs=2, n_dist=100, g_measure=g_measure
    )
    p.prepare(torch.zeros(1, 0))
    ys, log_q = p.sample_outer(200_000)
    w = torch.exp(-ys - log_q)
    assert float(w.mean()) == pytest.approx(1.0, abs=5 * float(w.std()) / math.sqrt(w.numel()))


@pytest.mark.parametrize("mass", [0.0, 0.7, 5.0])
def test_learned_boson_number_is_exact(mass):
    """n = 2 eta <E> in closed form equals the adaptive integral of 2 E q(y) to fp64."""
    torch.manual_seed(0)
    p = direct_particle(mass=mass, n_dist=5)
    p.prepare(torch.zeros(1, 0))
    with torch.no_grad():

        def two_E_q(y):
            yt = torch.tensor([[y]])
            return float(2 * p.get_energy(yt) * p.get_log_prob(yt).exp())

        moment = scipy.integrate.quad(two_E_q, 0, math.inf, epsabs=0, epsrel=1e-13, limit=500)[0]
        n = float(p.get_number_density())
    assert n == pytest.approx(float(p.eta_bare) * moment, rel=1e-13)


def test_fermion_moments_match_an_independent_quadrature_reference():
    """Equilibrium fermion moments at m = T = 1, mu = 0, plus the exact rho - 3P = 2 m^2 eta."""
    eta, n, rho, P = _equi_moments(1.0, 1.0, 0.0, 128, quadrature="hermgauss", dofs=4)
    assert float(n) == pytest.approx(0.3069937319, rel=1e-4)
    assert float(rho) == pytest.approx(1.0628256989, rel=1e-4)
    assert float(P) == pytest.approx(0.3176054867, rel=1e-4)
    assert float(eta) == pytest.approx(0.0550046194, rel=1e-4)
    assert float(rho - 3 * P) == pytest.approx(2 * float(eta), rel=1e-10)


@pytest.mark.parametrize("is_boson", [True, False])
def test_equilibrium_fit_quantity_matches_closed_form(is_boson):
    """The vmapped fit_quantity of a learnable (T, mu) particle equals the analytic y^2*f."""
    p = EquilibriumParticle(
        mass=0.0,
        is_boson=is_boson,
        temperature=1.0,
        dofs=1,
        learn_temperature=True,
        learn_chemical_potential=True,
    )
    p.set_logx(0.0)
    with torch.no_grad():
        p.net.generator_params[0] = 0.1
        p.net.generator_params[1] = -0.3
    condition = torch.zeros(128, p.condition_dim)
    p.prepare(condition)
    y = p.sample(1)[0].reshape(-1).detach()
    arg = (p.get_energy(y) - p.get_chemical_potential()[0]) / p.get_temperature()[0]
    f = 1.0 / torch.expm1(arg) if is_boson else torch.sigmoid(-arg)
    torch.testing.assert_close(p.fit_quantity(condition, y), y**2 * f, rtol=1e-10, atol=1e-12)


def test_set_logx_scales_mass_and_propagates_to_partner():
    """The effective mass is exp(logx)*mass/mass0, on the particle and its equilibrium partner."""
    p = direct_particle(mass=2.0, n_dist=5)  # mass0 == 1.0
    assert p.logx == 0.0
    p.prepare(torch.zeros(1, 0))
    torch.testing.assert_close(p.get_mass(), torch.full((1,), 2.0))
    p.set_logx(math.log(3.0))
    assert p.equilibrium_partner.logx == math.log(3.0)
    p.prepare(torch.zeros(1, 0))
    torch.testing.assert_close(p.get_mass(), torch.full((1,), 6.0))
    torch.testing.assert_close(p.equilibrium_partner.get_mass(), torch.full((1,), 6.0))


@pytest.mark.parametrize("is_boson", [True, False])
def test_eta_log_shift_scales_f_bare_exactly(is_boson):
    """A uniform logit shift leaves the mixture shape unchanged and scales f_bare by exp(delta)."""
    torch.manual_seed(2)
    p = direct_particle(mass=1.0, is_boson=is_boson)
    condition = torch.zeros(4, 0)
    p.set_logx(0.0)
    p.prepare(condition)
    y = torch.linspace(0.1, 8, 20).unsqueeze(0).expand(4, -1)
    f_bare_old = p._f_bare(y)[0].detach().clone()
    delta = 0.4
    gp = p.net.generator_params
    gp.data.copy_(p.generator.mixture.shift_log_norm(gp.data, delta))
    p.prepare(condition)
    f_bare_new = p._f_bare(y)[0].detach()
    torch.testing.assert_close(f_bare_new, f_bare_old * math.exp(delta), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("head", ["direct", "mlp"])
def test_reinit_generator_params_is_seeded_and_in_place(head):
    """reinit redraws in place (the optimizer's Parameter survives), reproducibly per sub_seed."""
    p = direct_particle() if head == "direct" else mlp_particle()
    live = p.net.generator_params if head == "direct" else p.net.output_layer.weight
    before = live.detach().clone()

    p.reinit_generator_params(sub_seed=42)
    first = live.detach().clone()
    assert not torch.equal(first, before)
    p.reinit_generator_params(sub_seed=42)
    assert torch.equal(first, live)
    p.reinit_generator_params(sub_seed=43)
    assert not torch.allclose(first, live)
    assert live is (p.net.generator_params if head == "direct" else p.net.output_layer.weight)
    if head == "direct":
        torch.testing.assert_close(p._eta_log_corr(live), torch.zeros(()), atol=1e-9, rtol=0)


def test_forward_is_pure_no_cache_leak():
    """forward reads no prepared state: garbage in _state and .mass leaves it unchanged."""
    torch.manual_seed(0)
    p = direct_particle(n_dist=5)
    p.prepare(torch.zeros(1, 0))
    condition = torch.zeros(8, 0)
    y = torch.linspace(0.05, 6.0, 8)
    args = (condition, y, *p.natgrad_constants(condition))
    before = torch.func.vmap(p)(*args)

    na = p.generator.mixture.num_params
    p._state = ParticleState(
        torch.randn(3, na), torch.rand(3, 1), torch.rand(3), torch.rand(3), False
    )
    p.mass = torch.rand(3)
    torch.testing.assert_close(torch.func.vmap(p)(*args), before, rtol=0, atol=0)


def _boson_rho_P(T, mass, dofs, k):
    return boson_moments(T, torch.zeros_like(T), mass, dofs, k)[2:]


def test_boson_moments_massless_limit():
    """rho = g pi^2/30 T^4 and P = rho/3 pin the prefactor and the k-sum."""
    k = torch.arange(1, 101).double()
    rho, P = _boson_rho_P(torch.tensor(2.0), torch.tensor(1e-4), 2.0, k)
    assert rho.shape == () and P.shape == ()
    assert float(rho) == pytest.approx(2.0 * math.pi**2 / 30 * 2.0**4, rel=1e-5)
    assert float(P) == pytest.approx(float(rho) / 3, rel=1e-6)


def test_boson_moments_vmap_grad_matches_central_difference():
    k = torch.arange(1, 21).double()

    def rho_of_T(T, m):
        return _boson_rho_P(T, m, 2.0, k)[0]

    T = torch.tensor([0.8, 1.3, 2.5])
    m = torch.tensor([0.4, 1.1, 0.2])
    g = torch.func.vmap(torch.func.grad(rho_of_T))(T, m)
    assert torch.isfinite(g).all() and (g > 0).all()
    h = 1e-6
    fd = torch.stack(
        [(rho_of_T(t + h, mi) - rho_of_T(t - h, mi)) / (2 * h) for t, mi in zip(T, m, strict=True)]
    )
    assert torch.allclose(g, fd, rtol=1e-6)


def test_boson_moments_underflow_cleanly_at_large_mass():
    """At the large m/T of a frozen tail the series decays to zero with finite gradients."""
    k = torch.arange(1, 101).double()
    T = torch.tensor(1.0, requires_grad=True)
    rho, P = _boson_rho_P(T, torch.tensor(300.0), 2.0, k)
    assert torch.isfinite(rho) and torch.isfinite(P) and 0.0 <= float(rho.detach()) < 1e-100
    (rho + P).backward()
    assert torch.isfinite(T.grad)
    rho_far, P_far = _boson_rho_P(torch.tensor(1.0), torch.tensor(1e4), 2.0, k)
    assert float(rho_far) == 0.0 and float(P_far) == 0.0


@pytest.mark.parametrize("mu_over_T", [5.0, 20.0])
def test_boson_moments_at_large_chemical_potential(mu_over_T):
    """n and rho match quadrature of the Bose-Einstein integrals where e^(k mu/T) overflows."""
    T, m = 1.0, 24.0
    mu = mu_over_T * T
    k = torch.arange(1, 101).double()
    eta, n, rho, P = boson_moments(*(torch.tensor(v) for v in (T, mu, m)), 1.0, k)

    def integral(power):
        def f(p):
            E = math.hypot(p, m)
            return p**2 * E**power / math.expm1((E - mu) / T)

        return scipy.integrate.quad(f, 0.0, 60.0, epsabs=0, epsrel=1e-12)[0] / (2 * math.pi**2)

    assert float(n) == pytest.approx(integral(0), rel=1e-9)
    assert float(rho) == pytest.approx(integral(1), rel=1e-9)


@pytest.mark.parametrize("make", [direct_particle, mlp_particle])
def test_comoving_reference_carries_any_abundance(make):
    """corr is uncapped below, so a uniform logit shift scales n exactly through any freeze-out."""
    particle = make(mass=5.0, eta_freezeout=True)
    cond = torch.zeros(1, particle.condition_dim)
    particle.prepare(cond)
    n0 = particle.get_number_density()
    particle.shift_log_abundance(-43.0)
    particle.prepare(cond)
    torch.testing.assert_close(
        particle.get_number_density(), n0 * math.exp(-43.0), rtol=1e-10, atol=0
    )
