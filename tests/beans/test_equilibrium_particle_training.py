"""EquilibriumParticle: the (T, mu)-only natural-gradient fit surface and its construction guard."""

import pytest
import torch

from beans.natgrad import NaturalGradientOptimizer
from beans.particle import EquilibriumParticle


def _learnable(is_boson, mass=0.0, dofs=1):
    return EquilibriumParticle(
        mass=mass,
        is_boson=is_boson,
        temperature=1.0,
        dofs=dofs,
        learn_temperature=True,
        learn_chemical_potential=True,
    )


def test_boson_chem_pot_guard_is_mu_below_mass():
    """The Bose k-series summand carries exp(k*(mu-m)/T), so it converges iff mu < mass -- not iff
    mu <= 0. A massive boson with 0 < mu < m is physical and must construct."""
    EquilibriumParticle(mass=1.0, is_boson=True, temperature=1.0, chem_pot=0.5, dofs=1)
    with pytest.raises(AssertionError):
        EquilibriumParticle(mass=1.0, is_boson=True, temperature=1.0, chem_pot=1.5, dofs=1)
    with pytest.raises(AssertionError):  # massless: mu must be <= 0
        EquilibriumParticle(mass=0.0, is_boson=True, temperature=1.0, chem_pot=0.5, dofs=1)


def test_the_learnable_surface_is_the_t_mu_pair_and_nothing_else():
    """The only trainable tensor is the (T, mu) pair, and the fixed reference carries no partner."""
    p = _learnable(is_boson=True)
    assert [name for name, _ in p.named_parameters()] == ["net.generator_params"]
    assert p.equilibrium_partner.equilibrium_partner is None


@pytest.mark.parametrize("is_boson", [True, False])
def test_fit_quantity_matches_closed_form(is_boson):
    """The vmapped fit_quantity twin equals the analytic y^2*f at the prepared (T, mu)."""
    p = _learnable(is_boson)
    p.set_logx(0.0)
    condition0 = torch.zeros(1, p.condition_dim)
    # a non-trivial state so the check is not degenerate at the init zeros
    with torch.no_grad():
        p.net.generator_params[0] = 0.1
        p.net.generator_params[1] = -0.3
    Ns = 128
    condition = condition0.expand(Ns, -1)
    p.prepare(condition)
    y = p.sample(1)[0].reshape(-1).detach()
    fq = p.fit_quantity(condition, y)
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
    condition0 = torch.zeros(1, p.condition_dim)
    Ns = 64
    condition = condition0.expand(Ns, -1)
    p.prepare(condition)
    y = p.sample(1)[0].reshape(-1).detach()
    # target from a known (T_raw, mu_raw) perturbation
    T_raw, mu_raw = 0.15, -0.4
    with torch.no_grad():
        p.net.generator_params[0] = T_raw
        p.net.generator_params[1] = mu_raw
    p.prepare(condition)
    target = p.fit_quantity(condition, y).detach()
    # reset to the init zeros and fit back
    with torch.no_grad():
        p.net.generator_params.zero_()
    p.prepare(condition)
    opt = NaturalGradientOptimizer([p], lr=1.0)
    for _ in range(6):
        opt.step_batch([(condition, y, target, None)])
        p.prepare(condition)
    assert p.net.generator_params[0].item() == pytest.approx(T_raw, abs=1e-6)
    assert p.net.generator_params[1].item() == pytest.approx(mu_raw, abs=1e-6)
