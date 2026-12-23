"""Particle moments and draw laws against independent references."""

import math

import pytest
import scipy.integrate
import scipy.special
import torch

from nbe.particle import EquilibriumParticle, kseries_moments

from ..conftest import direct_particle, equilibrium_at_mu, mlp_particle


@pytest.mark.parametrize("statistics", ["bose", "fermi", "boltzmann"])
def test_equilibrium_f_and_log_prob_are_f_and_its_draw_law(statistics):
    """The pair from one series evaluation: get_f, and a density over |p| that integrates to 1."""
    p = EquilibriumParticle(mass=0.5, statistics=statistics, temperature=1.3, dofs=2, n_dist=6)
    p.prepare(torch.zeros(2, 0))
    y = torch.linspace(1e-6, 60.0, 400001, dtype=torch.float64).expand(2, -1)
    f, log_prob = p.get_f_and_log_prob(y)
    torch.testing.assert_close(f, p.get_f(y), rtol=1e-12, atol=0)
    norm = torch.trapezoid(log_prob.exp(), y[0])
    torch.testing.assert_close(norm, torch.ones_like(norm), rtol=1e-4, atol=0)


@pytest.mark.parametrize("mass", [0.0, 5.0])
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


def test_fermi_moments_match_an_independent_quadrature_reference():
    """Equilibrium fermion moments at m = T = 1, mu = 0, plus the exact rho - 3P = 2 m^2 eta."""
    p = EquilibriumParticle(
        mass=1.0, statistics="fermi", temperature=1.0, dofs=4, num_quad=128, quadrature="hermgauss"
    )
    T, mu, m = (torch.tensor([[v]]) for v in (1.0, 0.0, 1.0))
    eta, n, rho, P = p._get_equi_moments(temperature=T, chemical_potential=mu, mass=m)
    assert float(n) == pytest.approx(0.3069937319, rel=1e-4)
    assert float(rho) == pytest.approx(1.0628256989, rel=1e-4)
    assert float(P) == pytest.approx(0.3176054867, rel=1e-4)
    assert float(eta) == pytest.approx(0.0550046194, rel=1e-4)
    assert float(rho - 3 * P) == pytest.approx(2 * float(eta), rel=1e-10)


def test_kseries_moments_at_large_chemical_potential():
    """n and rho match quadrature of the Bose-Einstein integrals where e^(k mu/T) overflows."""
    T, mu, m = 1.0, 20.0, 24.0
    k = torch.arange(1, 101).double()
    eta, n, rho, P = kseries_moments(*(torch.tensor(v) for v in (T, mu, m)), 1.0, k)

    def integral(power):
        def f(p):
            E = math.hypot(p, m)
            return p**2 * E**power / math.expm1((E - mu) / T)

        return scipy.integrate.quad(f, 0.0, 60.0, epsabs=0, epsrel=1e-12)[0] / (2 * math.pi**2)

    assert float(n) == pytest.approx(integral(0), rel=1e-9)
    assert float(rho) == pytest.approx(integral(1), rel=1e-9)


def _shape_rows(particle):
    """The head parameters that set only the shape: every output but the number one."""
    if particle.condition_dim == 0:
        return [particle.net.generator_params[:-1]]
    layer = particle.net.output_layer
    return [layer.weight[:-1], layer.bias[:-1]]


@pytest.mark.parametrize("make", [direct_particle, mlp_particle])
def test_a_freeze_out_boson_number_is_the_head_number_at_any_shape(make):
    """Under exponential_eta corr = ln(n/n_0) exactly: a shape move at fixed corr leaves n alone."""
    torch.manual_seed(4)
    particle = make(mass=3.0, exponential_eta=True)
    cond = torch.rand(16, particle.condition_dim)
    particle.prepare(cond)
    n = particle.get_number_density()
    with torch.no_grad():
        for rows in _shape_rows(particle):
            rows += 0.3 * torch.randn_like(rows)
    particle.prepare(cond)
    torch.testing.assert_close(particle.get_number_density(), n, rtol=1e-12, atol=0)


def _grid_moments(p, params, consts, cond, mass):
    """K int (1, E) g dy of a frozen snapshot on a dense log grid, E at mass."""
    y = torch.logspace(-6, math.log10(400.0), 40001)
    g = torch.func.vmap(lambda yi: torch.func.functional_call(p, params, (cond[0], yi, *consts)))(y)
    gn = g * y  # d y = y d ln y
    E = (y.square() + mass**2).sqrt()
    lny = y.log()
    return [p.moment_scale * float(torch.trapezoid(w * gn, lny)) for w in (1.0, E)]


@pytest.mark.parametrize(
    "kind, mass, statistics",
    [("learned", 0.3, "bose"), ("equilibrium", 30.0, "fermi"), ("learned", 30.0, "boltzmann")],
)
def test_moments_of_at_a_shifted_mass_matches_a_dense_grid(kind, mass, statistics):
    """A frozen snapshot's g at the next step's mass: n unchanged, energy shifted by
    int (E_new - E_own) g, both against a dense grid of the same g."""
    torch.manual_seed(0)
    if kind == "learned":
        p = direct_particle(mass=mass, statistics=statistics)
    else:
        p = equilibrium_at_mu(-0.3, mass=mass, statistics=statistics, temperature=1.0)
        with torch.no_grad():
            p.net.generator_params[0] = 0.1
    cond = torch.zeros(1, 0)
    with torch.no_grad():
        p.set_logx(0.0)
        p.prepare(cond)
        params = {k: v.detach().clone() for k, v in p.named_parameters()}
        consts = tuple(t.reshape(-1)[0].detach() for t in p.natgrad_constants(cond))
        n_own, e_own = p.moments_of(cond, params, consts)
        p.set_logx(0.05)
        p.prepare(cond)
        n_new, e_new = p.moments_of(cond, params, consts, mass=p.mass)
        n_grid, e_grid = _grid_moments(p, params, consts, cond, float(p.mass))
        _, e_grid_own = _grid_moments(p, params, consts, cond, mass)
    assert float(n_new) == float(n_own)
    # a fermion's closed form is a quadrature of its own (learned: ~1e-4)
    rel = 1e-8 if statistics != "fermi" else 1e-6 if kind == "equilibrium" else 2e-4
    assert float(n_own) == pytest.approx(n_grid, rel=rel)
    shift = float(e_new - e_own)
    assert shift == pytest.approx(e_grid - e_grid_own, rel=1e-4)


@pytest.mark.parametrize(
    "mass, mu, T",
    [(0.0, 0.0, 1.3), (2.0, 2.6, 1.3), (6500.0, 0.0, 1.3)],
)
def test_boltzmann_moments_are_the_bessel_closed_forms(mass, mu, T):
    """Maxwell-Boltzmann (eta, n, rho, P) are the K1/K2 closed forms at any mu, also mu > m; at
    m/T 5000 log eta stays exact where eta underflows."""
    g = 3
    p = EquilibriumParticle(
        mass=mass, statistics="boltzmann", temperature=T, dofs=g, learn_chemical_potential=True
    )
    with torch.no_grad():
        p.net.generator_params[0] = mu / T
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, 0))
    if mass == 0.0:  # m K1(m/T) -> T, m^2 K2(m/T) -> 2 T^2
        a, b = T, 2 * T * T
    else:  # e^(m/T) m K1, e^(m/T) m^2 K2: finite at m/T 5000
        a, b = (mass**nu * float(scipy.special.kve(nu, mass / T)) for nu in (1, 2))
    scaled = (T * a / 2, T * b, mass**2 * T * a + 3 * T**2 * b, T**2 * b)
    log_s = (mu - mass) / T
    expected = [g / (2 * math.pi**2) * math.exp(log_s) * t for t in scaled]
    got = (
        p.get_eta_density(),
        p.get_number_density(),
        p.get_energy_density(),
        p.get_pressure_density(),
    )
    for name, value, want in zip(("eta", "n", "rho", "P"), got, expected, strict=True):
        assert float(value[0]) == pytest.approx(want, rel=1e-12, abs=1e-300), name
    log_eta = math.log(g * T * a / (4 * math.pi**2)) + log_s
    assert float(p.log_eta_density[0]) == pytest.approx(log_eta, rel=1e-12)


def _at_logx0(p):
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, 0))
    return p


def _learned(mass, statistics, mu=0.0):
    return _at_logx0(direct_particle(mass, statistics, temperature=1.3))


def _equi(mass, statistics, mu=0.0):
    kw = dict(mass=mass, statistics=statistics, temperature=1.3, dofs=2)
    return _at_logx0(equilibrium_at_mu(mu, **kw) if mu else EquilibriumParticle(**kw))


@pytest.mark.parametrize(
    "ctor,mass,statistics,mu",
    [
        (_learned, 2.0, "bose", 0.0),
        (_learned, 1.5, "fermi", 0.0),
        (_equi, 3.0, "bose", 0.0),
        (_equi, 2.0, "fermi", 0.5),
        (_learned, 1.5, "boltzmann", 0.0),
        (_equi, 2.0, "boltzmann", 2.5),
    ],
)
@torch.no_grad()
def test_sample_skewed_zero_variance(ctor, mass, statistics, mu):
    """The skewed density is exactly proportional to g = y^2 f, so g/q is constant to round-off."""
    torch.manual_seed(1)
    p = ctor(mass, statistics, mu)
    y, lq = p.sample_skewed(5_000)
    y = y.reshape(-1)
    r = (p.g_weight(y) * p.get_f(y)).reshape(-1) / lq.reshape(-1).exp()
    assert float(r.std() / r.mean()) < 1e-9


@torch.no_grad()
def _energy_moment_ratio(p, sampler, N):
    # (mean, se) of E g/q over real draws, relative to the analytic moment 2 pi^2 e / dofs
    e_ana = float(p.get_energy_density().reshape(-1)[0]) * 2 * math.pi**2 / p.dofs
    y, lq = sampler(N)
    y, q = y.reshape(-1), lq.reshape(-1).exp()
    ee = p.get_energy(y).reshape(-1) * (y**2 * p.get_f(y)).reshape(-1) / q
    return float(ee.mean()) / e_ana, float(ee.std() / math.sqrt(N)) / e_ana


@pytest.mark.parametrize(
    "mass,mu,statistics",
    [(0.13, 0.0, "bose"), (1.3, 0.65, "fermi"), (1.3, 1.9, "boltzmann")],
)
def test_equilibrium_massive_sampler_law(mass, mu, statistics):
    """Real draws from sample and sample_skewed reproduce the analytic energy moment."""
    # the boson case redraws its k-categorical on rejection, the acceptance-bias hazard
    torch.manual_seed(1)
    p = _equi(mass, statistics, mu)
    for sampler in (p.sample, p.sample_skewed):
        r, se = _energy_moment_ratio(p, sampler, 40_000)
        assert abs(r - 1) < 6 * se + 1e-9, f"{sampler.__name__}: {r:.5f} +- {se:.5f}"
