"""The EM species and its BSM extension (experiments/neff/particle.py)."""

import math
from types import SimpleNamespace

import pytest
import torch

from beans.condition import ConditionPrior, LinearAxis, LogAxis
from beans.particle import boson_moments
from experiments.neff.analytic import make_electron
from experiments.neff.experiment import NeffBSMExperiment, NeffNoMixingExperiment
from experiments.neff.particle import BSMEMParticle, EMParticle, PhotonParticle
from experiments.neff.qed import thermal_mass2
from tests.experiments.conftest import (
    DOFS_E,
    ME,
    MLP_HEAD,
    PHI_AP,
    em_particle,
    hermgauss_em_kwargs,
    prepare,
)

# the A' mass is baked at the centre of R_BOUNDS and carries r(condition)/r_mid on top
R_BOUNDS = (2.01, 2.7)
R_MID = 0.5 * sum(R_BOUNDS)
PHI_AP_R = [
    {"dofs": 2, "mass": 10.0, "r_scaled": False},
    {"dofs": 3, "mass": R_MID * 10.0, "r_scaled": True},
]
MASS_PRIOR = ConditionPrior(mass=LogAxis(0.3))
R_PRIOR = ConditionPrior(mass=LogAxis(0.3), r=LinearAxis(*R_BOUNDS))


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


def test_neff_readouts_divide_by_photons_plus_rho_qed():
    """EJLS eq. 5.2, for the no-mixing readout and the BSM endpoint."""
    em = em_particle(num_quad=64, qed_order=5)
    prepare([em], 3.0)  # e+- gone, so rho_QED is the kept constants' photon-gas term
    rho_qed = float(em.qed_energy_density)
    assert rho_qed != 0.0
    got = NeffNoMixingExperiment._rho_em_readout(SimpleNamespace(electron=em), math.pi**2 / 15)
    assert got == pytest.approx(math.pi**2 / 15 + rho_qed, rel=1e-14)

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
    _, neff = NeffBSMExperiment._endpoint_by_mass(stub)
    want = 8 / 7 * (11 / 4) ** (4 / 3) * rho_nu / (rho_gamma + rho_qed)
    assert neff == pytest.approx(want.tolist(), rel=1e-14)
    assert (rho_qed != 0).all()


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


def boson_rho_P(T, mass, dofs, k):
    return boson_moments(T, torch.zeros_like(T), mass, dofs, k)[2:]


def _conditional(species, prior):
    return BSMEMParticle(
        **hermgauss_em_kwargs(),
        bsm_species=species,
        condition_dim=prior.dim,
        net=MLP_HEAD,
        condition_prior=prior,
    )


def test_no_bsm_species_matches_emparticle_bitwise():
    condition0, y = torch.zeros(1, 0), torch.ones(1, 3)
    for qed in (0, 3):
        em = EMParticle(**hermgauss_em_kwargs(qed_order=qed))
        bsm = BSMEMParticle(**hermgauss_em_kwargs(qed_order=qed), bsm_species=[])
        prepare([em, bsm], -1.0)
        assert torch.equal(em.energy_density, bsm.energy_density)
        assert torch.equal(em.pressure_density, bsm.pressure_density)
        assert torch.equal(em.fit_quantity(condition0, y), bsm.fit_quantity(condition0, y))
        assert bsm.bsm_reference() is None


def test_bsm_terms_land_once_in_fit_quantity_and_moments():
    """The fit quantity drives the T <-> rho_EM inversion, the moments the trace source and H."""
    condition0, y = torch.zeros(1, 0), torch.ones(1, 3)
    p = BSMEMParticle(**hermgauss_em_kwargs(), bsm_species=PHI_AP)
    ref = EMParticle(**hermgauss_em_kwargs())
    prepare([p, ref], -1.5)
    rho_b, P_b = p.bsm_rho_P(p.get_temperature(), p.mass)
    assert float(rho_b) > 0.1 * float(ref.energy_density)
    assert torch.allclose(p.energy_density, ref.energy_density + rho_b, rtol=1e-14)
    assert torch.allclose(p.pressure_density, ref.pressure_density + P_b, rtol=1e-14)
    assert float(p.fit_quantity(condition0, y)[0]) == pytest.approx(
        float(ref.fit_quantity(condition0, y)[0]) + float(rho_b), rel=1e-14
    )


def test_bsm_mass_comoving_with_electron():
    logx = -1.3
    p = BSMEMParticle(
        **hermgauss_em_kwargs(), bsm_species=[{"dofs": 2, "mass": 7.0, "r_scaled": False}]
    )
    prepare([p], logx)
    assert float(p.mass) == pytest.approx(math.exp(logx), rel=1e-14)
    expect = boson_rho_P(p.get_temperature(), p.mass * (7.0 / ME), 2.0, p._bsm_k)
    got = p.bsm_rho_P(p.get_temperature(), p.mass)
    assert float(got[0]) == float(expect[0]) and float(got[1]) == float(expect[1])


def test_mass_condition_scales_every_species_per_row():
    """Each row inverts against its own EoS; the centre row is the unconditional one."""
    p = _conditional(PHI_AP, MASS_PRIOR)
    flat = BSMEMParticle(**hermgauss_em_kwargs(), bsm_species=PHI_AP)
    condition = torch.tensor([[-1.0], [0.0], [1.0]])
    prepare([p], -1.0, condition)
    prepare([flat], -1.0, torch.zeros(3, 0))
    assert p.bsm_mass_factors(condition)[0].tolist() == pytest.approx([10.0**-0.3, 1.0, 10.0**0.3])
    assert flat.bsm_mass_factors(torch.zeros(3, 0))[0] == 1.0
    rho_b, P_b = p.bsm_rho_P(flat.get_temperature(), flat.mass, *p.bsm_mass_factors(condition))
    ref_b, refP_b = flat.bsm_rho_P(flat.get_temperature(), flat.mass)
    assert float(rho_b[1]) == float(ref_b[1]) and float(P_b[1]) == float(refP_b[1])
    assert float(rho_b[0]) > float(ref_b[1]) > float(rho_b[2])

    g = p.fit_quantity(condition, torch.ones(3, 1))
    assert g[0] > g[1] > g[2]  # heavier species -> more energy in rho_EM at fixed T
    prepare([flat], -1.0)
    assert float(g[1]) == pytest.approx(
        float(flat.fit_quantity(torch.zeros(1, 0), torch.ones(1, 1)))
    )


def test_r_condition_scales_only_the_ap():
    p = _conditional(PHI_AP_R, R_PRIOR)
    flat = BSMEMParticle(**hermgauss_em_kwargs(), bsm_species=PHI_AP_R)
    condition = torch.tensor([[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]])
    factor = p.bsm_mass_factors(condition)[1]
    assert factor.tolist() == pytest.approx([R_BOUNDS[0] / R_MID, 1.0, R_BOUNDS[1] / R_MID])
    assert flat.bsm_mass_factors(torch.zeros(3, 2))[1] == 1.0

    prepare([p], -1.0, condition)
    T, mass = p.get_temperature(), p.mass
    got = p.bsm_rho_P(T, mass, *p.bsm_mass_factors(condition))[0]
    assert float(got[0]) > float(got[1]) > float(got[2])
    ap = got - boson_rho_P(T, mass * (10.0 / ME), 2.0, p._bsm_k)[0]
    r_vals = torch.tensor([R_BOUNDS[0], R_MID, R_BOUNDS[1]])
    for i in range(3):
        expect = boson_rho_P(T[i], mass[i] * (r_vals[i] * 10.0 / ME), 3.0, p._bsm_k)[0]
        assert float(ap[i]) == pytest.approx(float(expect), rel=1e-12)
    baked = p.bsm_reference(scale=1.0, r=R_BOUNDS[1])(T, mass)[0]
    assert torch.equal(baked, p.bsm_rho_P(T, mass, 1.0, R_BOUNDS[1] / R_MID)[0])

    g = p.fit_quantity(condition, torch.ones(3, 1))
    assert g[0] > g[1] > g[2]
    prepare([flat], -1.0)
    assert float(got[1]) == pytest.approx(float(flat.bsm_rho_P(T[1], mass[1])[0]), rel=1e-14)
    assert float(g[1]) == pytest.approx(
        float(flat.fit_quantity(torch.zeros(1, 0), torch.ones(1, 1)))
    )


@pytest.mark.parametrize("thermal", [False, True])
def test_thermal_mass_and_matter_potential_leave_bsm_out(thermal):
    """The BSM EoS scales off the vacuum electron mass, and phi/A' carry no weak charge."""
    condition0, y = torch.zeros(1, 0), torch.ones(1, 3)
    ref = EMParticle(**hermgauss_em_kwargs(qed_order=3), thermal_mass=thermal)
    off = BSMEMParticle(**hermgauss_em_kwargs(qed_order=3), bsm_species=PHI_AP)
    bsm = BSMEMParticle(
        **hermgauss_em_kwargs(qed_order=3), bsm_species=PHI_AP, thermal_mass=thermal
    )
    prepare([ref, off, bsm], -1.5)
    assert float(bsm.energy_density) > 1.1 * float(ref.energy_density)
    assert torch.equal(bsm.ideal_rho_plus_P, ref.ideal_rho_plus_P)
    assert torch.equal(bsm.energy_density, off.energy_density)
    assert torch.equal(bsm.pressure_density, off.pressure_density)
    assert torch.equal(bsm.fit_quantity(condition0, y), off.fit_quantity(condition0, y))
    assert (bsm.mass > off.mass).all() == thermal
