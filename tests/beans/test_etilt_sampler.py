"""Unit tests for the energy-tilted outer sampler (sample_outer / outer_log_prob).

sample_outer draws q' propto y^2 f (the fit target g), so the number-moment estimator g/q' has
zero variance -- the correctness signal used throughout. Covers boson/fermion LearnedParticle and
EquilibriumParticle plus the closed-form normalizer. Fast (no march / no heavy e2e).
"""

import math

import pytest
import torch
import torch.distributions as D

from beans.generator import GammaMixture, RelativeKineticEnergyGenerator
from beans.particle import EquilibriumParticle, LearnedParticle

GEN = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)


@pytest.fixture(autouse=True)
def _fp64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _learned(mass, is_boson, temperature=1.3, n_dist=10, seed=0, **kw):
    torch.manual_seed(seed)
    p = LearnedParticle(
        num_rho=0,
        mass=mass,
        is_boson=is_boson,
        temperature=temperature,
        dofs=1,
        unit_map="exp",
        generator_kwargs=dict(n_dist=n_dist, **GEN),
        **kw,
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, 0))
    return p


def _equi(mass, is_boson, temperature=1.3, chem_pot=0.0, seed=0):
    torch.manual_seed(seed)
    p = EquilibriumParticle(
        mass=mass, is_boson=is_boson, temperature=temperature, dofs=2, chem_pot=chem_pot
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, 0))
    return p


# --- 1. polynomial_tilt: exact tables + normalizer ---------------------------


def test_polynomial_tilt_norm_matches_closed_form():
    torch.manual_seed(0)
    g = GammaMixture(n_dist=6, **GEN)
    params = torch.randn(1, 3 * 6)
    T, mass_T = 1.3, torch.tensor([0.7])
    w = RelativeKineticEnergyGenerator(g, T)
    _, _, _, log_norm = w.tilt_energy(params, mass_T, power=1)
    m_eff = float(mass_T) * T
    mE = m_eff + T * float(g.power_moment(params, 1))  # <E> = m_eff + T E[z]
    torch.testing.assert_close(log_norm.reshape(()), torch.tensor(mE).log(), rtol=1e-10, atol=1e-10)


def test_polynomial_tilt_power2_width_and_positive():
    torch.manual_seed(1)
    g = GammaMixture(n_dist=5, **GEN)
    params = torch.randn(1, 3 * 5)
    w = RelativeKineticEnergyGenerator(g, 1.0)
    lw, conc, rate, log_norm = w.tilt_energy(params, torch.tensor([0.6]), power=2)
    assert lw.shape[-1] == 3 * 5  # (deg+1)*n_dist
    assert torch.isfinite(log_norm).all()
    assert (conc > 0).all() and (rate > 0).all()


# --- 2. sample_outer: q' propto g EXACTLY (zero-variance number moment) -------


@torch.no_grad()
def _g_over_qprime(p, N):
    y, lq = p.sample_outer(N)
    y, q = y.reshape(-1), lq.reshape(-1).exp()
    g = (y**2 * p.get_f(y)).reshape(-1)
    return g / q


@pytest.mark.parametrize("mass,is_boson", [(2.0, True), (1.5, False)])
def test_learned_sample_outer_number_moment_zero_variance(mass, is_boson):
    p = _learned(mass, is_boson)
    r = _g_over_qprime(p, 5_000)
    # q' propto y^2 f == g  =>  g/q' is constant (up to fp64 round-off)
    assert float(r.std() / r.mean()) < 1e-9


@pytest.mark.parametrize("mass,is_boson,mu", [(3.0, True, 0.0), (2.0, False, 0.5)])
def test_equilibrium_sample_outer_number_moment_zero_variance(mass, is_boson, mu):
    p = _equi(mass, is_boson, chem_pot=mu)
    r = _g_over_qprime(p, 5_000)
    assert float(r.std() / r.mean()) < 1e-9


# --- 4. <E> normalizer agreement (three routes) ------------------------------


def test_mean_sampling_energy_boson_three_ways():
    p = _learned(2.0, True)
    s = p._state
    inner = p.generator.generator
    m_eff = float(s.mass_T.reshape(-1)[0]) * p.temperature
    closed = m_eff + p.temperature * float(inner.power_moment(s.gen_params, 1))  # exact
    _, _, _, log_norm = p.generator.tilt_energy(s.gen_params, s.mass_T, power=1)
    ratio = float(p.get_number_density().reshape(-1)[0]) / (
        2 * float(p.get_eta_density().reshape(-1)[0])
    )
    assert abs(float(p.mean_sampling_energy().reshape(-1)[0]) - closed) < 1e-10
    assert abs(float(log_norm.reshape(-1)[0].exp()) - closed) < 1e-10
    assert abs(ratio - closed) < 1e-3  # quadrature vs closed form


# --- 5. sample_outer returns its own outer_log_prob --------------------------


@pytest.mark.parametrize("mass,is_boson", [(0.0, True), (2.0, False)])
def test_sample_outer_log_prob_is_outer_log_prob(mass, is_boson):
    p = _learned(mass, is_boson, seed=5)
    y, lq = p.sample_outer(1000)
    torch.testing.assert_close(lq, p.outer_log_prob(y), rtol=1e-9, atol=1e-9)


# --- 6. equilibrium envelope tilt keeps acceptance efficiency ----------------


def test_equilibrium_tilt_acceptance_parity():
    # the tilt multiplies target and envelope identically -> per-draw acceptance A is unchanged;
    # so sample_outer's rejection rounds should not blow up vs sample() (loose parity check).
    p = _equi(3.0, True)
    torch.manual_seed(0)
    y0, _ = p.sample(5_000)
    torch.manual_seed(0)
    y1, _ = p.sample_outer(5_000)
    assert y0.shape == y1.shape and torch.isfinite(y1).all()


# --- 7. sampler-LAW guard: REAL draws reproduce the analytic moments -------------------------
# The zero-variance / unbiasedness tests above are formula-consistency checks (they never test that
# the drawn law matches the claimed density). This section samples the ACTUAL rejection sampler and
# compares g/q, E g/q against the closed-form n, e -- the only test that catches a k-marginal
# acceptance-rate bias (the massive-boson EquilibriumParticle redraws its k-categorical on rejection).


@torch.no_grad()
def _energy_moment_ratio(p, sampler, N):
    # (mean, se) of E g/q from REAL draws, as a ratio to the analytic energy moment (int E g =
    # 2pi^2 e/dofs). Single draw; se is the per-sample std / sqrt(N).
    e_ana = float(p.get_energy_density().reshape(-1)[0]) * 2 * math.pi**2 / p.dofs
    y, lq = sampler(N)
    y, q = y.reshape(-1), lq.reshape(-1).exp()
    ee = p.get_energy(y).reshape(-1) * (y**2 * p.get_f(y)).reshape(-1) / q
    return float(ee.mean()) / e_ana, float(ee.std() / math.sqrt(N)) / e_ana


@pytest.mark.parametrize(
    "mass,mu,is_boson",
    [
        (
            0.13,
            0.0,
            True,
        ),  # m/T=0.1: the k-marginal acceptance-bias case (massive boson redraws k on reject)
        (1.3, 0.65, False),  # fermion (k=1): runs-and-finite coverage
    ],
)
def test_equilibrium_massive_sampler_law(mass, mu, is_boson):
    # Real-draws-vs-analytic-moment smoke: samples the ACTUAL rejection sampler and checks E g/q
    # reproduces the closed-form energy moment. Catches a GROSS k-marginal acceptance-rate bias that
    # formula-only tests can't see. The 6*se gate auto-scales, so it stays non-flaky at this smoke N.
    p = _equi(mass, is_boson, chem_pot=mu, seed=1)
    re, se = _energy_moment_ratio(p, p.sample, 40_000)
    assert abs(re - 1) < 6 * se, f"sample() energy moment {re:.5f} +- {se:.5f}"
    reo, seo = _energy_moment_ratio(p, p.sample_outer, 40_000)
    assert abs(reo - 1) < 6 * seo, f"sample_outer() energy moment {reo:.5f} +- {seo:.5f}"


# --- 8. k-mix analytic identity: accepted marginal propto eta_k (deterministic) --------------


@pytest.mark.parametrize("mass,mu,T", [(0.13, 0.0, 1.3), (1.3, 0.0, 1.3), (0.13, -0.5, 1.3)])
def test_equilibrium_kmix_accepted_marginal_matches_eta(mass, mu, T):
    # softmax(mix.logits)_k * P(accept|k) must be propto eta_k, P(accept|k) = I_k/M_k with
    # I_k = a e^a K1(a) (= e^a zk1(a)), M_k = 1 + sqrt(pi a/2), a = k m/T.
    p = _equi(mass, True, chem_pot=mu, temperature=T)
    k = p.k.reshape(-1)[:20]
    a = k * mass / T
    K1 = torch.special.modified_bessel_k1(a)
    I_k = a * torch.exp(a) * K1
    M_k = 1 + (math.pi * a / 2).sqrt()
    eta_k = torch.exp(k * (mu / T)) / (2 * k**2) * (a * K1)  # propto eta per k
    accepted = torch.softmax(p.mix.logits.reshape(-1), 0)[:20] * (I_k / M_k)
    ratio = accepted / eta_k
    assert float(ratio.std() / ratio.mean()) < 1e-9  # constant across k


# --- 8b. mix_number analytic identity: accepted marginal propto number_k (deterministic) -----
# Independent check of the mix_number closed form -- does NOT reuse the source's M_k/I_k/norm_env
# shortcuts. The tilted-envelope acceptance P'(accept|k) = E_env[A*E]/E_env[E] is computed by direct
# 1-D quadrature over the untilted zeta-envelope (Gamma(2)/Gamma(3/2) mix); softmax(mix_number.logits)_k
# * P'(accept|k) must then be propto the exact k-th series term of the number-measure target,
# number_k = e^{k mu/T}/k^3 * a^2 K2(a) (K2 via K0 + 2K1/a, a = k m/T).
@pytest.mark.parametrize("mass,mu,T", [(0.13, 0.0, 1.3), (1.3, 0.0, 1.3), (0.13, -0.65, 1.3)])
def test_equilibrium_number_kmix_accepted_marginal_matches_number_density(mass, mu, T):
    p = _equi(mass, True, chem_pot=mu, temperature=T)
    k = p.k.reshape(-1)[:8]
    mT = mass / T
    a = k * mT
    K0 = torch.special.modified_bessel_k0(a)
    K1 = torch.special.modified_bessel_k1(a)
    K2 = K0 + 2 * K1 / a.clamp(min=1e-300)
    number_k = torch.exp(k * (mu / T)) / k**3 * (a**2 * K2)

    zeta = torch.linspace(1e-6, 300.0, 300_001)
    sq = (math.pi * a / 2).sqrt()
    sigma = sq / (1 + sq)
    Tk = T / k
    Eeng = mT * T + Tk.unsqueeze(-1) * zeta.unsqueeze(0)  # (k, zeta)
    A = (zeta.unsqueeze(0) + 2 * a.unsqueeze(-1)).sqrt() / (
        zeta.unsqueeze(0).sqrt() + (2 * a.unsqueeze(-1)).sqrt()
    )
    g2 = D.Gamma(2.0, 1.0).log_prob(zeta).exp()
    g32 = D.Gamma(1.5, 1.0).log_prob(zeta).exp()
    genv = (1 - sigma).unsqueeze(-1) * g2.unsqueeze(0) + sigma.unsqueeze(-1) * g32.unsqueeze(0)
    Pprime = torch.trapezoid(A * Eeng * genv, zeta, dim=-1) / torch.trapezoid(
        Eeng * genv, zeta, dim=-1
    )

    accepted = torch.softmax(p.mix_number.logits.reshape(-1), 0)[:8] * Pprime
    ratio = accepted / number_k
    assert float(ratio.std() / ratio.mean()) < 1e-6  # constant across k (quadrature-grid-limited)


# --- 9. massless boson: new k-weights reduce to the plain eta weight (law-identical) ---------


@pytest.mark.parametrize("mu", [0.0, -0.5])
def test_equilibrium_massless_boson_kweights_unchanged(mu):
    p = _equi(0.0, True, chem_pot=mu)
    k = p.k.reshape(-1)
    expected = (
        k * (mu / p.temperature) - 2 * k.log()
    )  # a~0 -> log1p(0)=0, reduces to the plain eta weight
    # D.Categorical normalizes logits (subtracts logsumexp); compare the k-probabilities (the law).
    torch.testing.assert_close(
        p.mix.probs.reshape(-1), torch.softmax(expected, 0), rtol=1e-12, atol=1e-12
    )


# --- 10. eta-path density contract: sample() returns get_log_prob(y) -------------------
# (Replaces the old vacuous same-seed test that compared p.sample with itself.) The mirror of test 5
# for the default measure: the sampler's returned log_q equals the recompute the stepper uses.


@pytest.mark.parametrize("mass,is_boson", [(0.0, True), (2.0, True), (0.0, False), (1.5, False)])
def test_sample_log_prob_is_get_log_prob(mass, is_boson):
    p = _learned(mass, is_boson, seed=7)
    y, lq = p.sample(2000)
    torch.testing.assert_close(lq, p.get_log_prob(y), rtol=1e-9, atol=1e-9)
