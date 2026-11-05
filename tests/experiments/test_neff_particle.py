"""The EM and photon species (experiments/neff/particle.py)."""

import math
from types import SimpleNamespace

import pytest
import torch

from beans.condition import ConditionPrior, LogAxis
from experiments.neff.analytic import make_electron
from experiments.neff.experiment import NeffNoMixingExperiment
from experiments.neff.particle import EMParticle, PhotonParticle
from experiments.neff.qed import thermal_mass2
from tests.experiments.conftest import (
    DOFS_E,
    ME,
    MLP_HEAD,
    em_particle,
    hermgauss_em_kwargs,
    prepare,
)


def _em_fit_value(em):
    y, _ = em.sample_outer(1)
    return float(em.fit_quantity(em.condition, y).reshape(-1)[0])


def test_fit_quantity_is_rho_e_plus_rho_gamma():
    """Checked against an independent moment path."""
    nl = 128
    em = em_particle(num_quad=nl)
    logx = -0.3
    prepare([em], logx)
    m = math.exp(logx)  # comoving electron mass at this logx
    ref_el = make_electron(ME, ME, DOFS_E, num_quad=nl, quadrature="hermgauss")
    Tt = torch.tensor([[1.0]])
    _, _, rho_e, _ = ref_el._get_equi_moments(
        temperature=Tt, chemical_potential=torch.zeros_like(Tt), mass=torch.tensor([[m]])
    )
    ref = float(rho_e) + math.pi**2 / 15.0
    assert _em_fit_value(em) == pytest.approx(ref, rel=1e-4)


@pytest.mark.parametrize("qed_order", [2, 3, 5])
def test_qed_correction_lands_once(qed_order):
    """A negative per-mille shift, added once to the fit quantity and exposed for the readout."""
    off, on = em_particle(num_quad=64), em_particle(num_quad=64, qed_order=qed_order)
    prepare([off, on], -0.3)
    assert _em_fit_value(on) == pytest.approx(
        float(on.get_energy_density()) + math.pi**2 / 15.0, rel=1e-6
    )
    d_rho = float(on.get_energy_density()) - float(off.get_energy_density())
    d_P = float(on.get_pressure_density()) - float(off.get_pressure_density())
    assert float(on.qed_energy_density) == pytest.approx(d_rho, rel=1e-9)
    assert d_rho < 0.0 and d_P < 0.0
    assert 1e-5 < abs(d_rho) / float(off.get_energy_density()) < 1e-2


def test_neff_readout_divides_by_photons_plus_rho_qed():
    """EJLS eq. 5.2."""
    em = em_particle(num_quad=64, qed_order=5)
    prepare([em], 3.0)  # e+- gone, so rho_QED is the kept constants' photon-gas term
    rho_qed = float(em.qed_energy_density)
    assert rho_qed != 0.0
    got = NeffNoMixingExperiment._rho_em_readout(SimpleNamespace(electron=em), math.pi**2 / 15)
    assert got == pytest.approx(math.pi**2 / 15 + rho_qed, rel=1e-14)


def test_fit_quantity_monotone_and_differentiable():
    """What makes the 1x1 GN solve well posed."""
    em = em_particle(num_quad=64)
    prepare([em], -0.3)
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
        vals.append(_em_fit_value(em))
    assert vals[0] < vals[1] < vals[2]


def test_conditional_em_head_starts_at_T0_shared_by_photon():
    em = EMParticle(
        **hermgauss_em_kwargs(),
        condition_dim=1,
        net=MLP_HEAD,
        condition_prior=ConditionPrior(mass=LogAxis(0.3)),
    )
    photon = PhotonParticle(em, mass=0.0, is_boson=True, temperature=1.0, dofs=2, mass0=ME)
    assert photon.net is em.net and photon.condition_dim == 1
    prepare([em, photon], -1.0, torch.tensor([[-1.0], [0.0], [0.7]]))
    assert torch.equal(em.get_temperature(), torch.full((3,), 1.0).double())
    assert torch.equal(em.get_temperature(), photon.get_temperature())


def _vac_and_kin(logx=-0.3, batch=1):
    vac = em_particle(num_quad=64, qed_order=5)
    kin = em_particle(num_quad=64, qed_order=5, thermal_mass=True)
    prepare([vac, kin], logx, torch.zeros(batch, 0))
    return vac, kin


@pytest.mark.parametrize("batch", [1, 4])
def test_thermal_mass_moves_kinematics_not_eos(batch):
    """B21 fn. 5: the EoS, rho_QED and the fit surface stay at the vacuum mass, bit for bit."""
    vac, kin = _vac_and_kin(batch=batch)
    for name in ("energy_density", "pressure_density", "qed_energy_density"):
        assert torch.equal(getattr(vac, name), getattr(kin, name)), name
    assert _em_fit_value(kin) == _em_fit_value(vac)
    assert torch.equal(kin.mass_vac, vac.mass)
    assert torch.equal(kin.natgrad_constants(kin.condition)[0], vac.mass)
    assert vac.thermal_mass2 is None and torch.equal(vac.mass_vac, vac.mass)

    T = kin.get_temperature()
    want = thermal_mass2(T, kin.mass_vac, (kin._em_nodes, kin._em_weights))
    assert torch.equal(kin.thermal_mass2, want)
    torch.testing.assert_close(kin.mass**2, kin.mass_vac**2 + want, rtol=1e-14, atol=0.0)
    Tc = T.unsqueeze(-1)
    eta, number, rho, P = kin._get_equi_moments(Tc, torch.zeros_like(Tc), kin.mass.unsqueeze(-1))
    assert kin.eta_density.shape == vac.eta_density.shape == (batch,)
    assert torch.equal(kin.eta_density, eta) and torch.equal(kin.number_density, number)
    assert torch.equal(kin.ideal_rho_plus_P, rho + P)
    assert (kin.mass > vac.mass).all() and (kin.eta_density < vac.eta_density).all()
    assert (kin.ideal_rho_plus_P < vac.ideal_rho_plus_P).all()


def test_thermal_mass_sampler_normalised_at_m_kin():
    vac, kin = _vac_and_kin()
    y = torch.linspace(1e-6, 60.0, 400_001, dtype=torch.float64).unsqueeze(0)
    norms = [float(torch.trapezoid(p.get_log_prob(y).exp(), y)) for p in (vac, kin)]
    assert norms[1] == pytest.approx(norms[0], rel=1e-6)
    torch.manual_seed(0)
    ys, _ = kin.sample(64)
    torch.testing.assert_close(kin.get_energy(ys) ** 2 - ys**2, kin.mass.expand_as(ys) ** 2)
