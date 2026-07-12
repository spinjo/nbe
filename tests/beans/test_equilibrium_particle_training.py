"""The EquilibriumParticle pins the y-shape to the equilibrium form, leaving only (T, mu) free.
A boson with mu>0 makes the Bose moment series diverge, so the constructor guards against it.

The learnable variant (learn_temperature / learn_chemical_potential) exposes the same natural-gradient
fit surface as LearnedParticle (forward / natgrad_constants / fit_quantity) so the ODEStepper +
NaturalGradientOptimizer drive it with only 1-2 trainable params. These tests exercise that surface plus
the factor-out pin hooks -- collision-free, so they stay in the light unit suite."""

import math

import pytest
import torch

from beans.natgrad import NaturalGradientOptimizer
from beans.particle import EquilibriumParticle


@pytest.fixture(autouse=True)
def _fp64():
    prev = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    yield
    torch.set_default_dtype(prev)


def _learnable(is_boson, mass=0.0, dofs=1):
    return EquilibriumParticle(
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=dofs,
        learn_temperature=True,
        learn_chemical_potential=True,
    )


def test_boson_chem_pot_above_zero_is_rejected():
    """mu>0 diverges the Bose moment series; construction must reject it."""
    with pytest.raises(AssertionError):
        EquilibriumParticle(mass=1.0, is_boson=True, temperature=1.0, chem_pot=0.5, dofs=1)


def test_learnable_has_direct_params_and_partner():
    p = _learnable(is_boson=True)
    assert p.num_rho == 0
    # exactly two trainable scalars: log(T/T0) and mu/T0
    names = [n for n, t in p.named_parameters() if t.requires_grad]
    assert names == ["net.generator_params"]
    assert p.net.generator_params.numel() == 2
    assert p.net.learn_eta is True  # the stepper's factor-out gate
    assert p.equilibrium_partner is not None  # fixed (T0, mu0) n_eq reference
    assert p.equilibrium_partner.equilibrium_partner is None  # no recursion


@pytest.mark.parametrize("is_boson", [True, False])
def test_fit_quantity_matches_closed_form(is_boson):
    """The vmapped fit_quantity twin equals the analytic y^2*f at the prepared (T, mu)."""
    p = _learnable(is_boson)
    p.set_logx(0.0)
    rho0 = torch.zeros(1, p.num_rho)
    # a non-trivial state so the check is not degenerate at the init zeros
    with torch.no_grad():
        p.net.generator_params[0] = 0.1
        p.net.generator_params[1] = -0.3
    Ns = 128
    rho = rho0.expand(Ns, -1)
    p.prepare(rho)
    y = p.sample(1)[0].reshape(-1).detach()
    fq = p.fit_quantity(rho, y)
    E = p.get_energy(y)
    mu = p.get_chemical_potential()[0]
    T = p.get_temperature()[0]
    arg = (E - mu) / T
    f = 1.0 / torch.expm1(arg) if is_boson else torch.sigmoid(-arg)
    ref = y**2 * f
    assert torch.allclose(fq, ref, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("is_boson", [True, False])
def test_natgrad_recovers_perturbed_T_mu(is_boson):
    """A 2-param Gauss-Newton fit of a perturbed-(T, mu) equilibrium target recovers the parameters
    (the fit is exactly determined -- no shape DOF, so no pins needed: the pins-off end state)."""
    p = _learnable(is_boson)
    p.set_logx(0.0)
    rho0 = torch.zeros(1, p.num_rho)
    Ns = 256
    rho = rho0.expand(Ns, -1)
    p.prepare(rho)
    y = p.sample(1)[0].reshape(-1).detach()
    # target from a known (T_raw, mu_raw) perturbation
    T_raw, mu_raw = 0.15, -0.4
    with torch.no_grad():
        p.net.generator_params[0] = T_raw
        p.net.generator_params[1] = mu_raw
    p.prepare(rho)
    target = p.fit_quantity(rho, y).detach()
    # reset to the init zeros and fit back
    with torch.no_grad():
        p.net.generator_params.zero_()
    p.prepare(rho)
    opt = NaturalGradientOptimizer([p], lr=1.0, step_control="line_search")
    for _ in range(8):
        opt.step(lambda: [(rho, y, target, None)])
        p.prepare(rho)
    assert p.net.generator_params[0].item() == pytest.approx(T_raw, abs=1e-6)
    assert p.net.generator_params[1].item() == pytest.approx(mu_raw, abs=1e-6)


def test_number_pin_scales_density():
    """apply_eta_log_shift(delta) scales the number density by exp(delta) (the factor-out number pin)."""
    p = _learnable(is_boson=True)
    p.set_logx(0.0)
    rho0 = torch.zeros(1, p.num_rho)
    p.prepare(rho0)
    n0 = float(p.get_number_density())
    p.apply_eta_log_shift(math.log(1.5))
    p.prepare(rho0)
    assert float(p.get_number_density()) / n0 == pytest.approx(1.5, rel=1e-9)


def test_fermion_number_pin_is_fugacity_shift():
    """For a fermion, apply_eta_log_shift(delta) is the exact log-fugacity shift: mu -> mu + T*delta
    on the raw channel, realizing f -> a*f/(1-f+a*f) with a=exp(delta) -- matching the stepper's
    LearnedParticle number pin, not the boson n->e^delta scaling."""
    p = _learnable(is_boson=False, mass=0.5)
    p.set_logx(0.0)
    rho0 = torch.zeros(1, p.num_rho)
    with torch.no_grad():
        p.net.generator_params[0] = 0.1  # log(T/T0) -> T_live != T0
        p.net.generator_params[1] = 0.3  # mu/T0
    p.prepare(rho0)
    y = torch.linspace(0.05, 6.0, 40)
    f_before = p.get_f(y.unsqueeze(0)).squeeze(0)
    T_live = float(p.get_temperature())
    mu_raw0 = float(p.net.generator_params[1])

    delta = 0.4
    p.apply_eta_log_shift(delta)
    assert float(p.net.generator_params[1]) == pytest.approx(
        mu_raw0 + delta * T_live / p.temperature, rel=1e-12
    )
    p.prepare(rho0)
    f_after = p.get_f(y.unsqueeze(0)).squeeze(0)
    a = math.exp(delta)
    torch.testing.assert_close(f_after, a * f_before / (1 - f_before + a * f_before))


def test_temperature_pin_cools():
    """apply_energy_shift(b) realizes the exp(-b*E) reweight as T -> T/(1+b) on the temperature DOF."""
    p = _learnable(is_boson=True)
    p.set_logx(0.0)
    rho0 = torch.zeros(1, p.num_rho)
    p.prepare(rho0)
    T0 = float(p.get_temperature())
    b = 0.2
    p.apply_energy_shift(b)
    p.prepare(rho0)
    assert float(p.get_temperature()) == pytest.approx(T0 / (1 + b), rel=1e-12)
