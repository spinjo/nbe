"""Unit tests for the TILT: the measure g_p(y) = y^2*E^(p-1)*f = g_0*E^p, p in {0,1,2} <-> g_measure
in {"eta","number","energy"} (canonical statement in beans/particle.py).

Two halves, both fast (no march / no heavy e2e): the measure itself (tilt weight, fit surface, untilt
back to number units, GN invariance) and the tilted outer sampler (sample_outer / outer_log_prob /
tilt_energy), whose defining property is that q_p propto g_p makes g_p/q_p constant. The stratified
companion of the sampler lives in test_stratified.py.
"""

import math

import pytest
import torch
import torch.distributions as D

from beans.generator import GammaMixture, RelativeKineticEnergyGenerator
from beans.natgrad import PerSampleJacobian
from beans.particle import G_MEASURE_POWERS, EquilibriumParticle, LearnedParticle
from tests.beans.natgrad.conftest import flat_funcs

GEN = dict(conc_mean=2, conc_std=5, rate_mean=1, rate_std=1, num_quad=32)
MEASURES = ("eta", "number", "energy")


@pytest.fixture(autouse=True)
def _fp64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _learned(mass, is_boson, g_measure="number", temperature=1.3, n_dist=8, seed=0, **kw):
    torch.manual_seed(seed)
    p = LearnedParticle(
        condition_dim=0,
        mass=mass,
        is_boson=is_boson,
        temperature=temperature,
        dofs=1,
        g_measure=g_measure,
        generator_kwargs=dict(n_dist=n_dist, **GEN),
        **kw,
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, 0))
    return p


def _equi(mass, is_boson, g_measure="number", temperature=1.3, chem_pot=0.0, seed=0, **kw):
    torch.manual_seed(seed)
    p = EquilibriumParticle(
        mass=mass,
        is_boson=is_boson,
        temperature=temperature,
        dofs=2,
        chem_pot=chem_pot,
        g_measure=g_measure,
        **kw,
    )
    p.set_logx(0.0)
    p.prepare(torch.zeros(1, 0))
    return p


# --- g_measure / g_power ctor wiring ---------------------------------------------------------


def test_g_measure_ctor_and_default():
    p = _learned(1.0, True)
    assert p.g_measure == "number" and p.g_power == 1  # default unchanged
    for measure, power in G_MEASURE_POWERS.items():
        assert _learned(1.0, True, g_measure=measure).g_power == power


def test_g_measure_rejects_unknown_value():
    with pytest.raises(AssertionError):
        _learned(1.0, True, g_measure="boltzmann")  # unknown g_measure value must not silently work


# --- the tilt weight: g_weight / equilibrium_g / the fit surface across p ---------------------


@pytest.mark.parametrize("mass,is_boson", [(0.0, True), (2.0, True), (1.0, False)])
@pytest.mark.parametrize("measure", MEASURES)
def test_g_weight_matches_closed_form(mass, is_boson, measure):
    power = G_MEASURE_POWERS[measure]
    for ctor in (_learned, _equi):
        p = ctor(mass, is_boson, g_measure=measure)
        y = torch.linspace(0.05, 8.0, 37)
        E = p.get_energy(y)
        expected = y**2 if power == 1 else (y**2 / E if power == 0 else y**2 * E)
        torch.testing.assert_close(p.g_weight(y), expected, rtol=1e-10, atol=1e-12)
        torch.testing.assert_close(
            p.equilibrium_g(y), p.g_weight(y) * p._equilibrium_f(y), rtol=1e-10, atol=1e-12
        )
        # p=1 fast path: g_weight is IDENTICALLY y^2 (no energy factor computed at all)
        if power == 1:
            torch.testing.assert_close(p.g_weight(y), y**2, rtol=0, atol=0)


@pytest.mark.parametrize("mass,is_boson", [(0.0, True), (2.0, True), (1.0, False)])
@pytest.mark.parametrize("measure", MEASURES)
def test_learned_forward_equals_g_weight_times_f(mass, is_boson, measure):
    # fit_quantity (the vmapped natgrad forward) must equal the standalone g_weight*f -- catches a
    # vmap-unsafe energy computation (self.mass instead of the per-sample mass_T arg) that a
    # non-batched check like the one above cannot see.
    p = _learned(mass, is_boson, g_measure=measure, n_dist=5)
    y = torch.linspace(0.1, 5.0, 11)
    condition = torch.zeros(y.shape[0], 0)
    g_fit = p.fit_quantity(condition, y).reshape(-1)
    g_manual = (p.g_weight(y) * p.get_f(y)).reshape(-1)
    torch.testing.assert_close(g_fit, g_manual, rtol=1e-9, atol=1e-12)


@pytest.mark.parametrize("mass,is_boson", [(0.0, True), (2.0, True), (1.0, False)])
def test_equilibrium_forward_e_power_factor_consistent_across_measures(mass, is_boson):
    # forward() computes f exactly (no truncated k-series) and multiplies by an E^(p-1) factor
    # for p != 1 -- recovering f = g / g_weight(y) must agree across eta/number/energy for
    # particles sharing identical theta. Comparing recovered-f directly (instead of against
    # get_f(), which uses an independently truncated k-term series and only approximately agrees
    # with forward()'s exact closed form) isolates the E-power factor from that unrelated gap.
    y = torch.linspace(0.1, 5.0, 11)
    condition = torch.zeros(y.shape[0], 0)
    fs = {}
    for meas in MEASURES:
        p = _equi(mass, is_boson, g_measure=meas, learn_temperature=True, seed=0)
        g_fit = p.fit_quantity(condition, y).reshape(-1)
        fs[meas] = g_fit / p.g_weight(y).reshape(-1)
    torch.testing.assert_close(fs["eta"], fs["number"], rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(fs["number"], fs["energy"], rtol=1e-9, atol=1e-12)


# --- the untilt: to_number_units at the pin / telemetry boundary ------------------------------


def test_to_number_units_boundary_conversion():
    p_num = _learned(1.5, True, g_measure="number")
    p_eng = _learned(1.5, True, g_measure="energy")
    p_eng.net.generator_params.data.copy_(p_num.net.generator_params.data)
    y = torch.linspace(0.2, 5.0, 20)

    g_num = p_num.fit_quantity(torch.zeros(y.shape[0], 0), y).reshape(-1)
    g_eng = p_eng.fit_quantity(torch.zeros(y.shape[0], 0), y).reshape(-1)
    torch.testing.assert_close(p_eng.to_number_units(y, g_eng), g_num, rtol=1e-9, atol=1e-12)
    # p=1 is an exact identity (no multiply at all, not just numerically close)
    assert p_num.to_number_units(y, g_num) is g_num


# --- GN-direction oracle: the tilt cancels between residual, Jacobian and weight ---------------


def test_gn_direction_oracle_native_vs_folded_weights():
    """The Gauss-Newton normal-equations step under NATIVE power=2 (residual g_2-t_2, weight
    1/(q*g_2)) equals the step under power=1 (residual g_1-t_1, weight E^2/(q*g_2)) -- folding the
    Jacobian's E-factor into the weight leaves (J^T W J)^-1 J^T W r invariant. Built directly from
    PerSampleJacobian (no stepper/Picard machinery); also pins the structural identity g_2==E*g_1,
    J_2==E*J_1 that the lemma relies on."""
    torch.manual_seed(0)
    p1 = _learned(2.0, True, g_measure="number", n_dist=4)
    p2 = _learned(2.0, True, g_measure="energy", n_dist=4)
    p2.net.generator_params.data.copy_(p1.net.generator_params.data)  # identical theta

    Ns = 40
    y = torch.linspace(0.3, 6.0, Ns)
    condition = torch.zeros(Ns, 0)
    E = p1.get_energy(y)

    def build(p):
        theta, flatten, unflatten = flat_funcs(p)
        args = (condition, y, *p.natgrad_constants(condition))

        def fn(th, *args_s):
            return torch.func.functional_call(p, th, args_s)

        return PerSampleJacobian(fn, theta, args, unflatten)

    g1, J1 = build(p1).value_and_jac()
    g2, J2 = build(p2).value_and_jac()
    torch.testing.assert_close(g2, g1 * E, rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(J2, J1 * E.unsqueeze(-1), rtol=1e-9, atol=1e-12)

    torch.manual_seed(1)
    t1 = g1.detach() + 0.01 * torch.randn_like(g1)
    t2 = t1 * E
    q = torch.rand(Ns) + 0.5
    g2_floor = g2.detach().abs().clamp(min=1e-8)

    r2 = g2 - t2
    W2 = 1.0 / (q * g2_floor)
    JW2 = J2 * W2.unsqueeze(-1)

    r1 = g1 - t1
    Wp = (E**2) / (q * g2_floor)  # folded weight
    JW1 = J1 * Wp.unsqueeze(-1)

    # Compare the NORMAL-EQUATIONS matrix/rhs directly (J^T W J, J^T W r), not a solved step: this
    # Gamma-mixture parametrization is badly conditioned at n_dist=4/Ns=40 (cond(A) ~ 1e17, checked),
    # so torch.linalg.solve amplifies the ~1e-15 floating-point noise between the two paths into an
    # O(1) spurious mismatch -- solving is unnecessary anyway, since identical normal equations imply
    # identical solutions for ANY solver applied identically to both.
    torch.testing.assert_close(JW2.T @ J2, JW1.T @ J1, rtol=1e-9, atol=1e-9)
    torch.testing.assert_close(JW2.T @ r2, JW1.T @ r1, rtol=1e-9, atol=1e-9)


# --- tilt_energy: exact expanded tables + normalizer <E^p> ------------------------------------


def test_tilt_energy_norm_matches_closed_form():
    torch.manual_seed(0)
    g = GammaMixture(n_dist=6, **GEN)
    params = torch.randn(1, 3 * 6)
    T, mass_T = 1.3, torch.tensor([0.7])
    w = RelativeKineticEnergyGenerator(g, T)
    _, _, _, log_norm = w.tilt_energy(params, mass_T, power=1)
    m_eff = float(mass_T) * T
    mE = m_eff + T * float(g.power_moment(params, 1))  # <E> = m_eff + T E[z]
    torch.testing.assert_close(log_norm.reshape(()), torch.tensor(mE).log(), rtol=1e-10, atol=1e-10)


def test_tilt_energy_power2_width_and_positive():
    torch.manual_seed(1)
    g = GammaMixture(n_dist=5, **GEN)
    params = torch.randn(1, 3 * 5)
    w = RelativeKineticEnergyGenerator(g, 1.0)
    lw, conc, rate, log_norm = w.tilt_energy(params, torch.tensor([0.6]), power=2)
    assert lw.shape[-1] == 3 * 5  # (deg+1)*n_dist
    assert torch.isfinite(log_norm).all()
    assert (conc > 0).all() and (rate > 0).all()


def test_tilt_norm_boson_three_ways():
    p = _learned(2.0, True)
    s = p._state
    inner = p.generator.generator
    m_eff = float(s.mass_T.reshape(-1)[0]) * p.temperature
    closed = m_eff + p.temperature * float(inner.power_moment(s.gen_params, 1))  # exact
    _, _, _, log_norm = p.generator.tilt_energy(s.gen_params, s.mass_T, power=1)
    ratio = float(p.get_number_density().reshape(-1)[0]) / (
        2 * float(p.get_eta_density().reshape(-1)[0])
    )
    assert abs(float(p.tilt_norm(1).reshape(-1)[0]) - closed) < 1e-10
    assert abs(float(log_norm.reshape(-1)[0].exp()) - closed) < 1e-10
    assert abs(ratio - closed) < 1e-3  # quadrature vs closed form


# --- the tilted outer sampler: q_p propto g_p EXACTLY (zero-variance moment) -------------------


@torch.no_grad()
def _g_over_qprime(p, N):
    y, lq = p.sample_outer(N)
    y, q = y.reshape(-1), lq.reshape(-1).exp()
    g = (p.g_weight(y) * p.get_f(y)).reshape(-1)
    return g / q


@pytest.mark.parametrize("mass,is_boson", [(2.0, True), (1.5, False)])
@pytest.mark.parametrize("measure", ("number", "energy"))
def test_learned_sample_outer_zero_variance(mass, is_boson, measure):
    # q_p propto g_p exactly => g_p/q_p is constant up to fp64 round-off. At p=2 this is the
    # "energy flux -> machine-zero variance" identity one power up from the p=1 number flux.
    p = _learned(mass, is_boson, g_measure=measure, seed=1)
    r = _g_over_qprime(p, 5_000)
    assert float(r.std() / r.mean()) < 1e-9


@pytest.mark.parametrize("mass,is_boson,mu", [(3.0, True, 0.0), (2.0, False, 0.5)])
def test_equilibrium_sample_outer_zero_variance(mass, is_boson, mu):
    p = _equi(mass, is_boson, chem_pot=mu)
    r = _g_over_qprime(p, 5_000)
    assert float(r.std() / r.mean()) < 1e-9


def test_outer_log_prob_at_eta_is_get_log_prob():
    p = _learned(2.0, True, g_measure="eta")  # p=0: no tilt at all
    y = torch.linspace(0.1, 6.0, 25)
    torch.testing.assert_close(p.outer_log_prob(y), p.get_log_prob(y), rtol=0, atol=0)


@pytest.mark.parametrize("mass,is_boson", [(0.0, True), (2.0, False)])
def test_sample_outer_log_prob_is_outer_log_prob(mass, is_boson):
    p = _learned(mass, is_boson, seed=5)
    y, lq = p.sample_outer(1000)
    torch.testing.assert_close(lq, p.outer_log_prob(y), rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("mass,is_boson", [(0.0, True), (2.0, True), (0.0, False), (1.5, False)])
def test_sample_log_prob_is_get_log_prob(mass, is_boson):
    # the untilted mirror of the test above: sample()'s returned log_q is the recompute the
    # stepper uses
    p = _learned(mass, is_boson, seed=7)
    y, lq = p.sample(2000)
    torch.testing.assert_close(lq, p.get_log_prob(y), rtol=1e-9, atol=1e-9)


def test_sample_outer_runs_on_a_massive_equilibrium_boson():
    # smoke test: the tilt multiplies target and envelope identically, so sample_outer's rejection
    # loop must fill on the same states sample() does
    p = _equi(3.0, True)
    torch.manual_seed(0)
    y0, _ = p.sample(5_000)
    torch.manual_seed(0)
    y1, _ = p.sample_outer(5_000)
    assert y0.shape == y1.shape and torch.isfinite(y1).all()


# --- sampler-LAW guard: REAL draws reproduce the analytic moments ------------------------------
# The zero-variance / unbiasedness tests above are formula-consistency checks (they never test that
# the drawn law matches the claimed density). This section samples the ACTUAL rejection sampler and
# compares E g/q against the closed-form e -- the only test that catches a k-marginal acceptance-rate
# bias (the massive-boson EquilibriumParticle redraws its k-categorical on rejection).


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
        (0.13, 0.0, True),  # m/T=0.1: the k-marginal acceptance-bias case (k redrawn on reject)
        (1.3, 0.65, False),  # fermion (k=1, envelope-only tilt): runs-and-finite coverage
    ],
)
@pytest.mark.parametrize("measure", ("number", "energy"))
def test_equilibrium_massive_sampler_law(mass, mu, is_boson, measure):
    # +1e-9 floor: at the energy measure sample_outer is a matched (near-)zero-variance estimator of
    # exactly this moment, so seo can round to 0.0 and float-epsilon noise in reo would trip 6*seo.
    p = _equi(mass, is_boson, chem_pot=mu, g_measure=measure, seed=1)
    re, se = _energy_moment_ratio(p, p.sample, 40_000)
    assert abs(re - 1) < 6 * se + 1e-9, f"sample() energy moment {re:.5f} +- {se:.5f}"
    reo, seo = _energy_moment_ratio(p, p.sample_outer, 40_000)
    assert abs(reo - 1) < 6 * seo + 1e-9, f"sample_outer() energy moment {reo:.5f} +- {seo:.5f}"


# --- k-marginal analytic identities (deterministic) --------------------------------------------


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


# Independent check of the TILTED k-categorical -- does NOT reuse the source's M_k/I_k/norm_env
# shortcuts. The tilted-envelope acceptance P'(accept|k) = E_env[A*E]/E_env[E] is computed by direct
# 1-D quadrature over the untilted zeta-envelope (Gamma(2)/Gamma(3/2) mix); softmax(mix_tilt.logits)_k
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

    accepted = torch.softmax(p.mix_tilt.logits.reshape(-1), 0)[:8] * Pprime
    ratio = accepted / number_k
    assert float(ratio.std() / ratio.mean()) < 1e-6  # constant across k (quadrature-grid-limited)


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


# --- the zeta-envelope tilt terms --------------------------------------------------------------


def test_energy_tilt_envelope_at_power1_matches_the_closed_form():
    # prepare() keeps a hand-written norm_env at p=1; _energy_tilt_terms(power=1) is the same number,
    # so the shared helper can serve both powers.
    p = _equi(0.5, True, chem_pot=0.0, g_measure="number")
    full_mass = p.mass.unsqueeze(-1)
    temperature = p.get_temperature().unsqueeze(-1)
    arg = p.k * full_mass / temperature
    sqrt_piarg2 = (math.pi * arg / 2).clamp(min=0).sqrt()
    sigma = sqrt_piarg2 / (1 + sqrt_piarg2)
    norm_env_closed = full_mass + (temperature / p.k) * (2 - 0.5 * sigma)
    _, comp_w = p._energy_tilt_terms(full_mass, temperature / p.k, sigma, 1)
    torch.testing.assert_close(comp_w.sum(-1), norm_env_closed, rtol=1e-10, atol=1e-12)


def test_energy_tilt_envelope_power0_is_untilted_split():
    p = _equi(0.5, True, chem_pot=0.0, g_measure="eta")
    full_mass = p.mass.unsqueeze(-1)
    temperature = p.get_temperature().unsqueeze(-1)
    arg = p.k * full_mass / temperature
    sqrt_piarg2 = (math.pi * arg / 2).clamp(min=0).sqrt()
    sigma = sqrt_piarg2 / (1 + sqrt_piarg2)
    concs, comp_w = p._energy_tilt_terms(full_mass, temperature / p.k, sigma, 0)
    assert concs == [2.0, 1.5]
    torch.testing.assert_close(comp_w[..., 0], 1 - sigma, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(comp_w[..., 1], sigma, rtol=1e-12, atol=1e-14)
