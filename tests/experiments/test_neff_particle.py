"""The EM and photon species (experiments/neff/particle.py)."""

import math

import pytest
import torch

from experiments.neff.analytic import make_electron
from experiments.neff.qed import thermal_mass2
from tests.experiments.conftest import (
    DOFS_E,
    ME,
    em_particle,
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


def test_qed_correction_lands_once():
    """A negative per-mille shift, added once to the fit quantity and exposed for the readout."""
    off, on = em_particle(num_quad=64), em_particle(num_quad=64, qed_order=5)
    prepare([off, on], -0.3)
    assert _em_fit_value(on) == pytest.approx(
        float(on.get_energy_density()) + math.pi**2 / 15.0, rel=1e-6
    )
    d_rho = float(on.get_energy_density()) - float(off.get_energy_density())
    d_P = float(on.get_pressure_density()) - float(off.get_pressure_density())
    assert float(on.qed_energy_density) == pytest.approx(d_rho, rel=1e-9)
    assert d_rho < 0.0 and d_P < 0.0
    assert 1e-5 < abs(d_rho) / float(off.get_energy_density()) < 1e-2


def test_thermal_mass_moves_kinematics_not_eos():
    """B21 fn. 5: the EoS, rho_QED and the fit surface stay at the vacuum mass, bit for bit."""
    batch = 4
    vac = em_particle(num_quad=64, qed_order=5)
    kin = em_particle(num_quad=64, qed_order=5, thermal_mass=True)
    prepare([vac, kin], -0.3, torch.zeros(batch, 0))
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
