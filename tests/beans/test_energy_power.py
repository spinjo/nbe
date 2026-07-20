"""Unit tests for the g_measure generalization: g_p(y) = y^2 * E(y)^(p-1) * f(y), p in {0,1,2}
<-> g_measure in {"eta","number","energy"}. Covers T1/T2/T3/T5/T6/T9; T4/T7/T8 are covered by
test_etilt_sampler.py / test_stratified.py. Fast (no march/e2e).
"""

import math

import pytest
import torch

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
        num_rho=0,
        mass=mass,
        is_boson=is_boson,
        temperature=temperature,
        dofs=1,
        unit_map="exp",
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


# --- T9: g_measure / g_power ctor wiring -----------------------------------------------------


def test_g_measure_ctor_and_default():
    p = _learned(1.0, True)
    assert p.g_measure == "number" and p.g_power == 1  # default unchanged
    for measure, power in G_MEASURE_POWERS.items():
        assert _learned(1.0, True, g_measure=measure).g_power == power


def test_g_measure_rejects_unknown_value():
    with pytest.raises(AssertionError):
        _learned(1.0, True, g_measure="boltzmann")  # unknown g_measure value must not silently work


# --- T1: g_weight / f_from_g / equilibrium_g consistency across p in {0,1,2} -----------------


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
        f = p.get_f(y)
        g = p.g_weight(y) * f
        torch.testing.assert_close(p.f_from_g(g, y), f, rtol=1e-9, atol=1e-12)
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
    rho = torch.zeros(y.shape[0], 0)
    g_fit = p.fit_quantity(rho, y).reshape(-1)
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
    rho = torch.zeros(y.shape[0], 0)
    fs = {}
    for meas in MEASURES:
        p = _equi(mass, is_boson, g_measure=meas, learn_temperature=True, seed=0)
        g_fit = p.fit_quantity(rho, y).reshape(-1)
        fs[meas] = g_fit / p.g_weight(y).reshape(-1)
    torch.testing.assert_close(fs["eta"], fs["number"], rtol=1e-9, atol=1e-12)
    torch.testing.assert_close(fs["number"], fs["energy"], rtol=1e-9, atol=1e-12)


# --- T3: outer_log_prob normalization + sample_outer unbiasedness at power=2 -----------------


@pytest.mark.parametrize("mass,is_boson", [(2.0, True), (1.5, False)])
def test_learned_sample_outer_power2_zero_variance(mass, is_boson):
    # q_2 propto y^2*E*f EXACTLY -> (E*g)/q_2 is constant (the "energy-flux -> machine-zero var"
    # identity one power up from the p=1 number-flux result).
    p = _learned(mass, is_boson, g_measure="energy", seed=1)
    y, lq = p.sample_outer(5_000, power=2)
    y, q = y.reshape(-1), lq.reshape(-1).exp()
    g2 = (p.g_weight(y) * p.get_f(y)).reshape(-1)
    r = g2 / q
    assert float(r.std() / r.mean()) < 1e-9


def test_outer_log_prob_power0_is_get_log_prob():
    p = _learned(2.0, True, g_measure="number")
    y = torch.linspace(0.1, 6.0, 25)
    torch.testing.assert_close(p.outer_log_prob(y, power=0), p.get_log_prob(y), rtol=0, atol=0)


# --- T2 (non-negotiable): EquilibriumParticle massive-boson power=2 sampler LAW --------------
# The zero-variance/unbiasedness checks above are formula-consistency (they never test that the
# rejection sampler's REAL draws reproduce the claimed density) -- this is the only check that
# catches a k-marginal acceptance-rate bias, one power down; m/T=0.1 mirrors the regression case.


@torch.no_grad()
def _energy_moment_ratio(p, sampler, N):
    # (mean, se) of E g/q from REAL draws, as a ratio to the analytic energy moment. Single draw.
    e_ana = float(p.get_energy_density().reshape(-1)[0]) * 2 * math.pi**2 / p.dofs
    y, lq = sampler(N)
    y, q = y.reshape(-1), lq.reshape(-1).exp()
    ee = p.get_energy(y).reshape(-1) * (y**2 * p.get_f(y)).reshape(-1) / q
    return float(ee.mean()) / e_ana, float(ee.std() / math.sqrt(N)) / e_ana


@pytest.mark.parametrize(
    "mass,mu,is_boson",
    [
        (0.13, 0.0, True),  # m/T=0.1: the k-marginal acceptance-bias regime, one power up
        (1.3, 0.65, False),  # fermion (k=1, envelope-only tilt): runs-and-finite coverage
    ],
)
def test_equilibrium_energy_measure_massive_sampler_law(mass, mu, is_boson):
    # Real-draws-vs-analytic-moment smoke (power=2): the ACTUAL rejection sampler's E g/q must
    # reproduce the closed-form energy moment. Catches a GROSS k-marginal acceptance-rate bias.
    # +1e-9 floor: sample_outer(power=2) is a matched (near-)zero-variance estimator so seo can
    # round to exactly 0.0; without the floor float-epsilon noise in reo trips `< 6*seo`.
    p = _equi(mass, is_boson, chem_pot=mu, g_measure="energy", seed=1)
    re, se = _energy_moment_ratio(p, p.sample, 40_000)
    assert abs(re - 1) < 6 * se + 1e-9, f"sample() energy moment {re:.5f} +- {se:.5f}"
    sampler2 = lambda n: p.sample_outer(n, power=2)  # noqa: E731
    reo, seo = _energy_moment_ratio(p, sampler2, 40_000)
    assert abs(reo - 1) < 6 * seo + 1e-9, (
        f"sample_outer(power=2) energy moment {reo:.5f} +- {seo:.5f}"
    )


def test_equilibrium_energy_tilt_envelope_reduces_to_number_tilt_at_power1():
    # _energy_tilt_terms(power=1) must reproduce the PRE-EXISTING mix_number/4-term envelope exactly
    # (the byte-compat anchor for the shared helper -- see prepare()'s norm_env comment).
    p = _equi(0.5, True, chem_pot=0.0, g_measure="number")
    full_mass = p.mass.unsqueeze(-1)
    temperature = p.get_temperature().unsqueeze(-1)
    arg = p.k * full_mass / temperature
    sqrt_piarg2 = (math.pi * arg / 2).clamp(min=0).sqrt()
    sigma = sqrt_piarg2 / (1 + sqrt_piarg2)
    norm_env_old = full_mass + (temperature / p.k) * (2 - 0.5 * sigma)
    _, comp_w = p._energy_tilt_terms(full_mass, temperature / p.k, sigma, 1)
    torch.testing.assert_close(comp_w.sum(-1), norm_env_old, rtol=1e-10, atol=1e-12)


def test_equilibrium_energy_tilt_envelope_power0_is_untilted_split():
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


# --- T5: GN-direction oracle (native power=2 == power=1 with folded weights) ------------------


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
    rho = torch.zeros(Ns, 0)
    E = p1.get_energy(y)

    def build(p):
        theta, flatten, unflatten = flat_funcs(p)
        args = (rho, y, *p.natgrad_constants(rho))

        def fn(th, *args_s):
            return torch.func.functional_call(p, th, args_s)

        return PerSampleJacobian(fn, theta, args, flatten, unflatten)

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


# --- T6: pins at p != 1 land the physical number/energy moment (boundary-conversion contract) --


def test_to_number_units_boundary_conversion():
    from beans.ode.stepper import ODEStepper

    p_num = _learned(1.5, True, g_measure="number")
    p_eng = _learned(1.5, True, g_measure="energy")
    p_eng.net.generator_params.data.copy_(p_num.net.generator_params.data)
    y = torch.linspace(0.2, 5.0, 20)

    class _Dummy:  # ODEStepper._to_number_units only needs self.eps
        eps = 1e-30

    to_number = ODEStepper._to_number_units
    g_num = p_num.fit_quantity(torch.zeros(y.shape[0], 0), y).reshape(-1)
    g_eng = p_eng.fit_quantity(torch.zeros(y.shape[0], 0), y).reshape(-1)
    converted = to_number(_Dummy(), p_eng, y, g_eng)
    torch.testing.assert_close(converted, g_num, rtol=1e-9, atol=1e-12)
    # p=1 is an exact identity (no multiply at all, not just numerically close)
    identity = to_number(_Dummy(), p_num, y, g_num)
    assert identity is g_num
