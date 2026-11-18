"""The tilt: the measure g_p(y) = y^2*E^(p-1)*f, p in {0,1,2} for g_measure eta/number/energy."""

import math

import pytest
import torch
import torch.distributions as D

from beans.particle import EquilibriumParticle, LearnedParticle

from ..conftest import GEN_KWARGS, equilibrium_at_mu

MEASURES = ("eta", "number", "energy")
CASES = [(0.0, True), (2.0, True), (1.0, False)]


def _learned(mass, is_boson, g_measure="number", temperature=1.3, n_dist=8, seed=0, **kw):
    torch.manual_seed(seed)
    p = LearnedParticle(
        condition_dim=0,
        mass=mass,
        is_boson=is_boson,
        temperature=temperature,
        dofs=1,
        g_measure=g_measure,
        generator_kwargs=dict(n_dist=n_dist, **GEN_KWARGS),
        **kw,
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, 0))
    return p


def _equi(mass, is_boson, g_measure="number", temperature=1.3, mu=0.0, seed=0, **kw):
    torch.manual_seed(seed)
    kw.update(mass=mass, is_boson=is_boson, temperature=temperature, dofs=2, g_measure=g_measure)
    p = equilibrium_at_mu(mu, **kw) if mu else EquilibriumParticle(**kw)
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, 0))
    return p


@pytest.mark.parametrize(
    "mass,is_boson,measure", [(*case, m) for case, m in zip(CASES, MEASURES, strict=True)]
)
def test_learned_forward_equals_g_weight_times_f(mass, is_boson, measure):
    """The vmapped fit_quantity equals g_weight*f, so the energy reads the per-sample mass_T."""
    p = _learned(mass, is_boson, g_measure=measure, n_dist=5)
    y = torch.linspace(0.1, 5.0, 11)
    g_fit = p.fit_quantity(torch.zeros(y.shape[0], 0), y).reshape(-1)
    g_manual = (p.g_weight(y) * p.get_f(y)).reshape(-1)
    torch.testing.assert_close(g_fit, g_manual, rtol=1e-9, atol=1e-12)


def test_equilibrium_forward_e_power_factor_consistent_across_measures():
    """f recovered as fit_quantity/g_weight agrees across eta/number/energy at identical theta."""
    mass, is_boson = 1.0, False
    y = torch.linspace(0.1, 5.0, 11)
    condition = torch.zeros(y.shape[0], 0)
    fs = []
    for meas in MEASURES:
        p = _equi(mass, is_boson, g_measure=meas, learn_temperature=True, seed=0)
        fs.append(p.fit_quantity(condition, y).reshape(-1) / p.g_weight(y).reshape(-1))
    torch.testing.assert_close(fs[0], fs[1], rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(fs[1], fs[2], rtol=1e-9, atol=1e-12)


def test_to_number_units_boundary_conversion():
    """to_number_units maps an energy-measure g onto the number one, and is the identity at p=1."""
    p_num = _learned(1.5, True, g_measure="number")
    p_eng = _learned(1.5, True, g_measure="energy")
    p_eng.net.generator_params.data.copy_(p_num.net.generator_params.data)
    y = torch.linspace(0.2, 5.0, 20)
    g_num = p_num.fit_quantity(torch.zeros(y.shape[0], 0), y).reshape(-1)
    g_eng = p_eng.fit_quantity(torch.zeros(y.shape[0], 0), y).reshape(-1)
    torch.testing.assert_close(p_eng.to_number_units(y, g_eng), g_num, rtol=1e-9, atol=1e-12)
    assert p_num.to_number_units(y, g_num) is g_num


@pytest.mark.parametrize(
    "ctor,mass,is_boson,measure,mu",
    [
        (_learned, 2.0, True, "number", 0.0),
        (_learned, 1.5, False, "energy", 0.0),
        (_equi, 3.0, True, "number", 0.0),
        (_equi, 2.0, False, "number", 0.5),
    ],
)
@torch.no_grad()
def test_sample_outer_zero_variance(ctor, mass, is_boson, measure, mu):
    """q_p is exactly proportional to g_p, so g_p/q_p is constant up to fp64 round-off."""
    kw = dict(mu=mu) if mu else {}
    p = ctor(mass, is_boson, g_measure=measure, seed=1, **kw)
    y, lq = p.sample_outer(5_000)
    y = y.reshape(-1)
    r = (p.g_weight(y) * p.get_f(y)).reshape(-1) / lq.reshape(-1).exp()
    assert float(r.std() / r.mean()) < 1e-9


@pytest.mark.parametrize(
    "sampler,density,mass,is_boson",
    [
        ("sample_outer", "outer_log_prob", 2.0, False),
        ("sample", "get_log_prob", 0.0, True),
        ("sample", "get_log_prob", 1.5, False),
    ],
)
def test_sampler_log_q_is_its_density(sampler, density, mass, is_boson):
    """A sampler's returned log_q is the density the stepper recomputes at those points."""
    p = _learned(mass, is_boson, seed=5)
    y, lq = getattr(p, sampler)(1000)
    torch.testing.assert_close(lq, getattr(p, density)(y), rtol=1e-9, atol=1e-9)


@torch.no_grad()
def _energy_moment_ratio(p, sampler, N):
    # (mean, se) of E g/q over real draws, relative to the analytic moment 2 pi^2 e / dofs
    e_ana = float(p.get_energy_density().reshape(-1)[0]) * 2 * math.pi**2 / p.dofs
    y, lq = sampler(N)
    y, q = y.reshape(-1), lq.reshape(-1).exp()
    ee = p.get_energy(y).reshape(-1) * (y**2 * p.get_f(y)).reshape(-1) / q
    return float(ee.mean()) / e_ana, float(ee.std() / math.sqrt(N)) / e_ana


@pytest.mark.parametrize(
    "mass,mu,is_boson,measure", [(0.13, 0.0, True, "number"), (1.3, 0.65, False, "energy")]
)
def test_equilibrium_massive_sampler_law(mass, mu, is_boson, measure):
    """Real draws from sample and sample_outer reproduce the analytic energy moment."""
    # the boson case redraws its k-categorical on rejection, the acceptance-bias hazard
    p = _equi(mass, is_boson, mu=mu, g_measure=measure, seed=1)
    for sampler in (p.sample, p.sample_outer):
        r, se = _energy_moment_ratio(p, sampler, 40_000)
        assert abs(r - 1) < 6 * se + 1e-9, f"{sampler.__name__}: {r:.5f} +- {se:.5f}"


@pytest.mark.parametrize("mass,mu,T", [(1.3, 0.0, 1.3), (0.13, -0.5, 1.3)])
def test_equilibrium_kmix_accepted_marginal_matches_eta(mass, mu, T):
    """softmax(mix_logits[0])_k times the acceptance I_k/M_k is proportional to eta_k."""
    p = _equi(mass, True, mu=mu, temperature=T)
    k = p.k.reshape(-1)[:20]
    a = k * mass / T
    K1 = torch.special.modified_bessel_k1(a)
    I_k = a * torch.exp(a) * K1
    M_k = 1 + (math.pi * a / 2).sqrt()
    eta_k = torch.exp(k * (mu / T)) / (2 * k**2) * (a * K1)
    ratio = torch.softmax(p.mix_logits[0].reshape(-1), 0)[:20] * (I_k / M_k) / eta_k
    assert float(ratio.std() / ratio.mean()) < 1e-9


@pytest.mark.parametrize("mass,mu,T", [(1.3, 0.0, 1.3), (0.13, -0.65, 1.3)])
def test_equilibrium_number_kmix_accepted_marginal_matches_number_density(mass, mu, T):
    """The accepted mixture marginal is proportional to the number target's k-th series term."""
    p = _equi(mass, True, mu=mu, temperature=T)
    k = p.k.reshape(-1)[:8]
    mT = mass / T
    a = k * mT
    K0 = torch.special.modified_bessel_k0(a)
    K1 = torch.special.modified_bessel_k1(a)
    number_k = torch.exp(k * (mu / T)) / k**3 * (a**2 * (K0 + 2 * K1 / a))

    zeta = torch.linspace(1e-6, 300.0, 300_001)
    sq = (math.pi * a / 2).sqrt()
    sigma = sq / (1 + sq)
    Eeng = mT * T + (T / k).unsqueeze(-1) * zeta
    A = (zeta + 2 * a.unsqueeze(-1)).sqrt() / (zeta.sqrt() + (2 * a.unsqueeze(-1)).sqrt())
    g2 = D.Gamma(2.0, 1.0).log_prob(zeta).exp()
    g32 = D.Gamma(1.5, 1.0).log_prob(zeta).exp()
    genv = (1 - sigma).unsqueeze(-1) * g2 + sigma.unsqueeze(-1) * g32
    Pprime = torch.trapezoid(A * Eeng * genv, zeta, dim=-1) / torch.trapezoid(
        Eeng * genv, zeta, dim=-1
    )
    ratio = torch.softmax(p.mix_logits[p.g_power].reshape(-1), 0)[:8] * Pprime / number_k
    assert float(ratio.std() / ratio.mean()) < 1e-6  # trapezoid-grid-limited
