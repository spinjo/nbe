"""The EM species (experiments/neff/particle.py): its fit surface, QED EoS and sampling surfaces."""

import math
from functools import partial
from types import SimpleNamespace

import pytest
import torch

from beans.conditioning import ConditionPrior, LogAxis
from beans.mlp import MLP
from beans.particle import EquilibriumParticle
from experiments.neff.analytic import make_electron
from experiments.neff.experiment import NeffIIAExperiment, NeffNoMixingExperiment
from experiments.neff.particle import EMParticle, PhotonParticle
from experiments.neff.qed import thermal_mass2
from tests.experiments.conftest import DOFS_E, ME, em_kwargs, em_particle

MASS0 = ME  # the comoving reference mass; the fixed background sets it to the electron's

_MLP_HEAD = partial(MLP, hidden_channels=8, hidden_layers=2, activation="tanh")
_MASS_PRIOR = ConditionPrior(mass=LogAxis(0.3))


def _em_kwargs(qed_order=0, num_quad=64):
    return em_kwargs(quadrature="hermgauss", qed_order=qed_order, num_quad=num_quad)


def _prepare(parts, logx, condition=None):
    condition = torch.zeros(1, 0) if condition is None else condition
    for p in parts:
        p.set_logx(logx)
        p.prepare(condition)


def _em_fit_value(em):
    y, _ = em.sample_outer(1)
    return float(em.fit_quantity(em.condition, y).reshape(-1)[0])


def test_em_quadrature_buffers_are_not_in_state_dict():
    """The quadrature buffers are run constants, so they stay out of state_dict()."""
    em = em_particle(num_quad=16)
    assert not {"_em_nodes", "_em_weights"} & set(em.state_dict())


def test_emparticle_fit_quantity_matches_reference():
    """The natgrad fit quantity is rho_e(T) + rho_gamma(T), on an independent moment path."""
    nl = 128
    em = em_particle(num_quad=nl)
    logx = -0.3
    _prepare([em], logx)
    m = math.exp(logx) / MASS0 * ME  # comoving electron mass at this logx
    ref_el = make_electron(ME, MASS0, DOFS_E, num_quad=nl, quadrature="hermgauss")
    Tt = torch.tensor([[1.0]])
    mt = torch.tensor([[m]])
    _, _, rho_e, _ = ref_el._get_equi_moments(
        temperature=Tt, chemical_potential=torch.zeros_like(Tt), mass=mt
    )
    ref = float(rho_e) + math.pi**2 / 15.0  # photon pi^2/15 * T0^4, T0=1
    y, _ = em.sample_outer(1)
    got = float(em.fit_quantity(em.condition, y).reshape(-1)[0])
    assert got == pytest.approx(ref, rel=1e-4)


def test_qed_order_zero_leaves_the_em_sector_untouched():
    """qed_order=0 has to reproduce the pre-QED code bit for bit on every EM accessor."""
    logx = -0.3
    base, off = em_particle(num_quad=64), em_particle(num_quad=64, qed_order=0)
    _prepare([base, off], logx)
    assert _em_fit_value(off) == _em_fit_value(base)
    assert float(off.get_energy_density()) == float(base.get_energy_density())
    assert float(off.get_pressure_density()) == float(base.get_pressure_density())


@pytest.mark.parametrize("qed_order", [2, 3])
def test_qed_fit_quantity_and_moments_agree(qed_order):
    """The correction lands in the vmapped fit quantity and in the moments alike, once each."""
    em = em_particle(num_quad=64, qed_order=qed_order)
    _prepare([em], -0.3)
    ref = float(em.get_energy_density()) + math.pi**2 / 15.0
    assert _em_fit_value(em) == pytest.approx(ref, rel=1e-6)


def test_prepare_exposes_the_qed_energy_density():
    """The N_eff readout adds rho_QED to the photons, so prepare() hands out the term it added."""
    off, on = em_particle(num_quad=64), em_particle(num_quad=64, qed_order=5)
    _prepare([off, on], -0.3)
    d_rho = float(on.get_energy_density()) - float(off.get_energy_density())
    assert float(on.qed_energy_density) == pytest.approx(d_rho, rel=1e-9)


def test_neff_readout_divides_by_photons_plus_rho_qed():
    """EJLS eq. 5.2: the march and eval readouts take rho_gamma + rho_QED, not the photons alone."""
    em = em_particle(num_quad=64, qed_order=5, qed_damp_constants=False)
    _prepare([em], 3.0)  # e+- gone, so rho_QED is the kept constants' photon-gas term
    photon = SimpleNamespace(get_energy_density=lambda: torch.tensor([math.pi**2 / 15]))
    stub = SimpleNamespace(photon=photon, electron=em)
    rho_qed = float(em.qed_energy_density)
    assert rho_qed != 0.0
    got = NeffNoMixingExperiment._rho_em_readout(stub)
    assert got == pytest.approx(math.pi**2 / 15 + rho_qed, rel=1e-14)


def test_iia_endpoint_readout_divides_by_photons_plus_rho_qed():
    """The per-mass IIA endpoint takes the same eq. 5.2 denominator, row by row."""
    em = em_particle(num_quad=64, qed_order=5, qed_damp_constants=False)
    em.set_logx(3.0)
    rho_gamma, rho_nu = torch.tensor([0.6, 0.7]), torch.tensor([1.1, 1.3])
    photon = SimpleNamespace(prepare=lambda c: None, get_energy_density=lambda: rho_gamma)
    nu = SimpleNamespace(prepare=lambda c: None, get_energy_density=lambda: rho_nu)
    stub = SimpleNamespace(
        electron=em,
        photon=photon,
        particles=[nu],
        em_only=False,
        eval_conditions=torch.zeros(2, 0),
        condition0=torch.zeros(1, 0),
    )
    em.prepare(stub.eval_conditions)
    rho_qed = em.qed_energy_density.clone()
    _, neff = NeffIIAExperiment._endpoint_by_mass(stub)
    want = 8 / 7 * (11 / 4) ** (4 / 3) * rho_nu / (rho_gamma + rho_qed)
    assert neff == pytest.approx(want.tolist(), rel=1e-14)
    assert (rho_qed != 0).all()


def test_qed_preserves_moment_shapes():
    """The corrected moments stay per-condition (B,), so they cannot broadcast out to (B, B)."""
    em = em_particle(num_quad=32, qed_order=3)
    for batch in (1, 8):
        em.set_logx(-0.3)
        em.prepare(torch.zeros(batch, 0))
        assert em.get_energy_density().shape == (batch,)
        assert em.get_pressure_density().shape == (batch,)


@pytest.mark.parametrize("qed_order", [2, 3])
def test_qed_lowers_the_em_energy_and_pressure(qed_order):
    """The correction is negative and a per-mille effect on the EM sector around x ~ 1."""
    logx = -0.3
    off, on = em_particle(num_quad=64), em_particle(num_quad=64, qed_order=qed_order)
    _prepare([off, on], logx)
    d_rho = float(on.get_energy_density()) - float(off.get_energy_density())
    d_P = float(on.get_pressure_density()) - float(off.get_pressure_density())
    assert d_rho < 0.0 and d_P < 0.0
    assert 1e-5 < abs(d_rho) / float(off.get_energy_density()) < 1e-2


def test_emparticle_fit_quantity_monotone_and_differentiable():
    """rho_EM rises with the plasma temperature, which is what makes the 1x1 GN solve well posed."""
    em = em_particle(num_quad=64)
    _prepare([em], -0.3)
    theta = em.net.generator_params
    theta.requires_grad_(True)
    y, _ = em.sample_outer(1)
    g = em.fit_quantity(em.condition, y).reshape(-1)[0]
    (grad,) = torch.autograd.grad(g, theta)
    assert float(grad.reshape(-1)[0]) > 0.0
    vals = []
    for dlog in (-0.05, 0.0, 0.05):
        with torch.no_grad():
            theta.copy_(torch.full_like(theta, dlog))
        vals.append(float(em.fit_quantity(em.condition, em.sample_outer(1)[0]).reshape(-1)[0]))
    assert vals[0] < vals[1] < vals[2]


def test_em_particle_sample_is_the_real_electron_draw():
    """sample() is the real electron draw a free incoming leg needs, with its matching density."""
    torch.manual_seed(0)
    em = em_particle()
    em.set_logx(0.0)
    em.prepare(torch.zeros(8, 0))
    y, lp = em.sample(16)
    assert y.shape == (8, 16)
    assert float(y.std()) > 0.1  # a real thermal spread, not a dummy grid
    ref = EquilibriumParticle.get_log_prob(em, y)
    assert torch.allclose(lp, ref)
    assert float(lp.std()) > 0.0  # density varies with the drawn momentum


def test_emparticle_outer_sampler_is_identity():
    """The outer surface is a dummy identity, so no g_measure can draw real momenta."""
    em = em_particle(mass0=1.0)
    em.set_logx(-2.0)
    em.prepare(torch.zeros(1, 0))
    y, lq = em.sample_outer(6)
    torch.testing.assert_close(y, torch.ones(1, 6), rtol=0, atol=0)
    torch.testing.assert_close(lq, torch.zeros(1, 6), rtol=0, atol=0)
    torch.testing.assert_close(em.outer_log_prob(y), lq, rtol=0, atol=0)


def test_conditional_em_head_is_the_config_mlp_starting_at_T0():
    """A conditional head starts at T(condition) = T0 exactly, from its zeroed output layer."""
    p = EMParticle(**_em_kwargs(), condition_dim=1, net=_MLP_HEAD, condition_prior=_MASS_PRIOR)
    p.set_logx(-1.0)
    condition = torch.tensor([[-1.0], [0.0], [0.7]])
    p.prepare(condition)
    assert torch.equal(p.get_temperature(), torch.full((3,), 1.0).double())


def test_photon_can_share_a_conditional_em_head():
    """The photon shares the electron's temperature dof by identity, conditioning included."""
    em = EMParticle(**_em_kwargs(), condition_dim=1, net=_MLP_HEAD, condition_prior=_MASS_PRIOR)
    photon = PhotonParticle(em, mass=0.0, is_boson=True, temperature=1.0, dofs=2, mass0=ME)
    assert photon.net is em.net and photon.condition_dim == 1
    condition = torch.tensor([[-0.5], [0.5]])
    for p in (em, photon):
        p.set_logx(-1.0)
        p.prepare(condition)
    assert torch.equal(em.get_temperature(), photon.get_temperature())


# --- the thermal electron mass (B21 type (a)) -----------------------------------------------------


def _vac_and_kin(logx=-0.3, batch=1):
    vac = em_particle(num_quad=64, qed_order=5)
    kin = em_particle(num_quad=64, qed_order=5, thermal_mass=True)
    for p in (vac, kin):
        p.set_logx(logx)
        p.prepare(torch.zeros(batch, 0))
    return vac, kin


@pytest.mark.parametrize("batch", [1, 4])
def test_thermal_mass_leaves_the_eos_and_the_fit_surface_alone(batch):
    """B21 fn. 5: the EoS, rho_QED and the natgrad fit surface stay at the vacuum mass, bit for bit."""
    vac, kin = _vac_and_kin(batch=batch)
    for name in ("energy_density", "pressure_density", "qed_energy_density"):
        assert torch.equal(getattr(vac, name), getattr(kin, name)), name
    assert _em_fit_value(kin) == _em_fit_value(vac)
    assert torch.equal(kin.mass_vac, vac.mass)
    assert torch.equal(kin.natgrad_constants(kin.condition)[0], vac.mass)
    assert vac.thermal_mass2 is None and torch.equal(vac.mass_vac, vac.mass)


@pytest.mark.parametrize("batch", [1, 4])
def test_thermal_mass_moves_the_kinematic_surfaces_to_m_kin(batch):
    """self.mass is m_kin; the sampler normalisation and the matter-term pair are the moments there."""
    vac, kin = _vac_and_kin(batch=batch)
    T = kin.get_temperature()
    want = thermal_mass2(T, kin.mass_vac, kin._em_nodes, kin._em_weights)
    assert torch.equal(kin.thermal_mass2, want)
    torch.testing.assert_close(kin.mass**2, kin.mass_vac**2 + want, rtol=1e-14, atol=0.0)
    Tc = T.unsqueeze(-1)
    eta, number, rho, P = kin._get_equi_moments(Tc, torch.zeros_like(Tc), kin.mass.unsqueeze(-1))
    assert kin.eta_density.shape == vac.eta_density.shape == (batch,)
    assert torch.equal(kin.eta_density, eta) and torch.equal(kin.number_density, number)
    assert torch.equal(kin.ideal_rho_plus_P, rho + P)
    # a heavier pair is a thinner one
    assert (kin.mass > vac.mass).all() and (kin.eta_density < vac.eta_density).all()
    assert (kin.ideal_rho_plus_P < vac.ideal_rho_plus_P).all()


def test_thermal_mass_sampler_density_is_normalised_at_m_kin():
    """sample()/get_log_prob stay one normalised density once the draw moves to the m_kin shell."""
    vac, kin = _vac_and_kin()
    y = torch.linspace(1e-6, 60.0, 400_001, dtype=torch.float64).unsqueeze(0)
    norms = [float(torch.trapezoid(p.get_log_prob(y).exp(), y)) for p in (vac, kin)]
    assert norms[1] == pytest.approx(norms[0], rel=1e-6)
    torch.manual_seed(0)
    ys, _ = kin.sample(64)
    torch.testing.assert_close(kin.get_energy(ys) ** 2 - ys**2, kin.mass.expand_as(ys) ** 2)


def test_thermal_mass_needs_the_dofs_4_electron():
    with pytest.raises(AssertionError):
        em_particle(dofs=2, thermal_mass=True)
