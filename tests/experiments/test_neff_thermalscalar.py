"""The thermal-scalar EM species and readout (experiments/neff/experiment_thermalscalar.py)."""

import math
from types import SimpleNamespace

import pytest
import torch

from beans.condition import ConditionPrior, LinearAxis, LogAxis
from beans.particle import boson_moments
from experiments.neff.experiment_thermalscalar import (
    NeffThermalScalarExperiment,
    ThermalScalarEMParticle,
)
from experiments.neff.particle import EMParticle
from tests.experiments.conftest import (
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


def boson_rho_P(T, mass, dofs, k):
    return boson_moments(T, torch.zeros_like(T), mass, dofs, k)[2:]


def _conditional(species, prior):
    return ThermalScalarEMParticle(
        **hermgauss_em_kwargs(),
        extra_species=species,
        condition_dim=prior.dim,
        net=MLP_HEAD,
        condition_prior=prior,
    )


def test_no_extra_species_matches_emparticle_bitwise():
    condition0, y = torch.zeros(1, 0), torch.ones(1, 3)
    for qed in (0, 3):
        em = EMParticle(**hermgauss_em_kwargs(qed_order=qed))
        ts = ThermalScalarEMParticle(**hermgauss_em_kwargs(qed_order=qed), extra_species=[])
        prepare([em, ts], -1.0)
        assert torch.equal(em.energy_density, ts.energy_density)
        assert torch.equal(em.pressure_density, ts.pressure_density)
        assert torch.equal(em.fit_quantity(condition0, y), ts.fit_quantity(condition0, y))


def test_extra_terms_land_once_in_fit_quantity_and_moments():
    """The fit quantity drives the T <-> rho_EM inversion, the moments the trace source and H."""
    condition0, y = torch.zeros(1, 0), torch.ones(1, 3)
    p = ThermalScalarEMParticle(**hermgauss_em_kwargs(), extra_species=PHI_AP)
    ref = EMParticle(**hermgauss_em_kwargs())
    prepare([p, ref], -1.5)
    rho_b, P_b = p.extra_rho_P(p.get_temperature(), p.mass)
    assert float(rho_b) > 0.1 * float(ref.energy_density)
    assert torch.allclose(p.energy_density, ref.energy_density + rho_b, rtol=1e-14)
    assert torch.allclose(p.pressure_density, ref.pressure_density + P_b, rtol=1e-14)
    assert float(p.fit_quantity(condition0, y)[0]) == pytest.approx(
        float(ref.fit_quantity(condition0, y)[0]) + float(rho_b), rel=1e-14
    )


def test_extra_mass_comoving_with_electron():
    logx = -1.3
    p = ThermalScalarEMParticle(
        **hermgauss_em_kwargs(), extra_species=[{"dofs": 2, "mass": 7.0, "r_scaled": False}]
    )
    prepare([p], logx)
    assert float(p.mass) == pytest.approx(math.exp(logx), rel=1e-14)
    expect = boson_rho_P(p.get_temperature(), p.mass * (7.0 / ME), 2.0, p._extra_k)
    got = p.extra_rho_P(p.get_temperature(), p.mass)
    assert float(got[0]) == float(expect[0]) and float(got[1]) == float(expect[1])


def test_mass_condition_scales_every_species_per_row():
    """Each row inverts against its own EoS; the centre row is the unconditional one."""
    p = _conditional(PHI_AP, MASS_PRIOR)
    flat = ThermalScalarEMParticle(**hermgauss_em_kwargs(), extra_species=PHI_AP)
    condition = torch.tensor([[-1.0], [0.0], [1.0]])
    prepare([p], -1.0, condition)
    prepare([flat], -1.0, torch.zeros(3, 0))
    assert p.extra_mass_factors(condition)[0].tolist() == pytest.approx(
        [10.0**-0.3, 1.0, 10.0**0.3]
    )
    assert flat.extra_mass_factors(torch.zeros(3, 0))[0] == 1.0
    rho_b, P_b = p.extra_rho_P(flat.get_temperature(), flat.mass, *p.extra_mass_factors(condition))
    ref_b, refP_b = flat.extra_rho_P(flat.get_temperature(), flat.mass)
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
    flat = ThermalScalarEMParticle(**hermgauss_em_kwargs(), extra_species=PHI_AP_R)
    condition = torch.tensor([[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]])
    factor = p.extra_mass_factors(condition)[1]
    assert factor.tolist() == pytest.approx([R_BOUNDS[0] / R_MID, 1.0, R_BOUNDS[1] / R_MID])
    assert flat.extra_mass_factors(torch.zeros(3, 2))[1] == 1.0

    prepare([p], -1.0, condition)
    T, mass = p.get_temperature(), p.mass
    got = p.extra_rho_P(T, mass, *p.extra_mass_factors(condition))[0]
    assert float(got[0]) > float(got[1]) > float(got[2])
    ap = got - boson_rho_P(T, mass * (10.0 / ME), 2.0, p._extra_k)[0]
    r_vals = torch.tensor([R_BOUNDS[0], R_MID, R_BOUNDS[1]])
    for i in range(3):
        expect = boson_rho_P(T[i], mass[i] * (r_vals[i] * 10.0 / ME), 3.0, p._extra_k)[0]
        assert float(ap[i]) == pytest.approx(float(expect), rel=1e-12)

    g = p.fit_quantity(condition, torch.ones(3, 1))
    assert g[0] > g[1] > g[2]
    prepare([flat], -1.0)
    assert float(got[1]) == pytest.approx(float(flat.extra_rho_P(T[1], mass[1])[0]), rel=1e-14)
    assert float(g[1]) == pytest.approx(
        float(flat.fit_quantity(torch.zeros(1, 0), torch.ones(1, 1)))
    )


@pytest.mark.parametrize("thermal", [False, True])
def test_thermal_mass_and_matter_potential_leave_extra_out(thermal):
    """The extra EoS scales off the vacuum electron mass, and phi/A' carry no weak charge."""
    condition0, y = torch.zeros(1, 0), torch.ones(1, 3)
    ref = EMParticle(**hermgauss_em_kwargs(qed_order=3), thermal_mass=thermal)
    off = ThermalScalarEMParticle(**hermgauss_em_kwargs(qed_order=3), extra_species=PHI_AP)
    ts = ThermalScalarEMParticle(
        **hermgauss_em_kwargs(qed_order=3), extra_species=PHI_AP, thermal_mass=thermal
    )
    prepare([ref, off, ts], -1.5)
    assert float(ts.energy_density) > 1.1 * float(ref.energy_density)
    assert torch.equal(ts.ideal_rho_plus_P, ref.ideal_rho_plus_P)
    assert torch.equal(ts.energy_density, off.energy_density)
    assert torch.equal(ts.pressure_density, off.pressure_density)
    assert torch.equal(ts.fit_quantity(condition0, y), off.fit_quantity(condition0, y))
    assert (ts.mass > off.mass).all() == thermal


def test_endpoint_neff_divides_by_photons_plus_rho_qed():
    """EJLS eq. 5.2 at every eval control point."""
    em = em_particle(num_quad=64, qed_order=5)
    prepare([em], 3.0)  # e+- gone, so rho_QED is the kept constants' photon-gas term
    rho_gamma, rho_nu = torch.tensor([0.6, 0.7]), torch.tensor([1.1, 1.3])
    photon = SimpleNamespace(prepare=lambda c: None, get_energy_density=lambda: rho_gamma)
    nu = SimpleNamespace(prepare=lambda c: None, get_energy_density=lambda: rho_nu)
    stub = SimpleNamespace(
        electron=em,
        photon=photon,
        particles=[nu],
        eval_conditions=torch.zeros(2, 0),
        condition0=torch.zeros(1, 0),
    )
    em.prepare(stub.eval_conditions)
    rho_qed = em.qed_energy_density.clone()
    neff = NeffThermalScalarExperiment._endpoint_neff(stub)
    want = 8 / 7 * (11 / 4) ** (4 / 3) * rho_nu / (rho_gamma + rho_qed)
    assert neff == pytest.approx(want.tolist(), rel=1e-14)
    assert (rho_qed != 0).all()
