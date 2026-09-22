"""BSMEMParticle: the extra massive equilibrium bosons of scenario iia folded into the EM bath."""

import math
from functools import partial

import pytest
import torch

from beans.conditioning import ConditionPrior, LinearAxis, LogAxis
from beans.mlp import MLP
from beans.particle import EquilibriumParticle
from experiments.neff.particle import BSMEMParticle, EMParticle, boson_rho_P
from tests.experiments.conftest import ME, em_kwargs

# the paper's chi^2 minimum: phi at 10 MeV, A' at r = 2.01
PHI_AP = [{"dofs": 2, "mass": 10.0}, {"dofs": 3, "mass": 20.1}]

_MLP_HEAD = partial(MLP, hidden_channels=8, hidden_layers=2, activation="tanh")


def _em_kwargs(qed_order=0, num_quad=64):
    return em_kwargs(quadrature="hermgauss", qed_order=qed_order, num_quad=num_quad)


# --- the closed-form Bose (rho, P) helper -------------------------------------------------------


def test_boson_rho_P_matches_the_equilibrium_moment_branch():
    """The helper is the same Bessel series EquilibriumParticle marches, up to shape handling."""
    boson = EquilibriumParticle(
        mass=1.0, is_boson=True, temperature=1.0, dofs=3, mass0=1.0, n_dist=100
    )
    for w in (0.02, 0.1, 0.5, 3.0, 20.0):
        T = torch.tensor([[1.7]])
        m = torch.tensor([[1.7 * w]])
        zero = torch.zeros_like(T)
        _, _, rho_ref, P_ref = boson._get_equi_moments(
            temperature=T, chemical_potential=zero, mass=m
        )
        rho, P = boson_rho_P(T, m, 3.0, boson.k.reshape(-1))
        assert float(rho) == pytest.approx(float(rho_ref), rel=1e-12), w
        assert float(P) == pytest.approx(float(P_ref), rel=1e-12), w


def test_boson_rho_P_massless_limit():
    """In the massless limit rho = g pi^2/30 T^4 and P = rho/3, pinning prefactor and k-sum."""
    k = torch.arange(1, 101).double()
    T = torch.tensor(2.0)
    rho, P = boson_rho_P(T, torch.tensor(1e-4), 2.0, k)
    assert rho.shape == () and P.shape == ()
    assert float(rho) == pytest.approx(2.0 * math.pi**2 / 30 * 2.0**4, rel=1e-5)
    assert float(P) == pytest.approx(float(rho) / 3, rel=1e-6)


def test_boson_rho_P_vmap_and_grad_compose():
    """d rho/dT survives vmap(grad(.)) and matches a central difference, as the fit needs."""
    k = torch.arange(1, 21).double()

    def rho_of_T(T, m):
        return boson_rho_P(T, m, 2.0, k)[0]

    T = torch.tensor([0.8, 1.3, 2.5])
    m = torch.tensor([0.4, 1.1, 0.2])
    g = torch.func.vmap(torch.func.grad(rho_of_T))(T, m)
    assert torch.isfinite(g).all() and (g > 0).all()  # rho grows with T at fixed mass
    h = 1e-6
    fd = (
        torch.stack([rho_of_T(t + h, mi) for t, mi in zip(T, m, strict=True)])
        - torch.stack([rho_of_T(t - h, mi) for t, mi in zip(T, m, strict=True)])
    ) / (2 * h)
    assert torch.allclose(g, fd, rtol=1e-6)


def test_boson_rho_P_underflows_cleanly_at_large_mass():
    """At the large m/T of the frozen tail the series decays to zero with finite gradients."""
    k = torch.arange(1, 101).double()
    T = torch.tensor(1.0, requires_grad=True)
    rho, P = boson_rho_P(T, torch.tensor(300.0), 2.0, k)
    assert torch.isfinite(rho) and torch.isfinite(P) and 0.0 <= float(rho.detach()) < 1e-100
    (rho + P).backward()
    assert torch.isfinite(T.grad)
    rho_far, P_far = boson_rho_P(torch.tensor(1.0), torch.tensor(1e4), 2.0, k)
    assert float(rho_far) == 0.0 and float(P_far) == 0.0


# --- BSMEMParticle ------------------------------------------------------------------------------


def test_no_bsm_species_is_bit_identical_to_emparticle():
    """With no BSM species the class reproduces EMParticle exactly on every SM accessor."""
    condition0, y = torch.zeros(1, 0), torch.ones(1, 3)
    for qed in (0, 3):
        em = EMParticle(**_em_kwargs(qed))
        bsm = BSMEMParticle(**_em_kwargs(qed), bsm_species=[])
        for p in (em, bsm):
            p.set_logx(-1.0)
            p.prepare(condition0)
        assert torch.equal(em.energy_density, bsm.energy_density)
        assert torch.equal(em.pressure_density, bsm.pressure_density)
        assert torch.equal(em.fit_quantity(condition0, y), bsm.fit_quantity(condition0, y))
        assert bsm.bsm_reference() is None


def test_bsm_terms_land_in_the_fit_quantity_and_the_moments_exactly_once():
    """The BSM term reaches the fit quantity and the stored moments alike, added exactly once."""
    # the fit quantity drives the T <-> rho_EM inversion, the moments the trace source and Hubble
    condition0, y = torch.zeros(1, 0), torch.ones(1, 3)
    p = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP)
    ref = EMParticle(**_em_kwargs())
    for q in (p, ref):
        q.set_logx(-1.5)
        q.prepare(condition0)
    rho_b, P_b = p.bsm_rho_P(p.get_temperature(), p.mass)
    assert float(rho_b) > 0.1 * float(ref.energy_density)  # the term is not accidentally ~0 here
    assert torch.allclose(p.energy_density, ref.energy_density + rho_b, rtol=1e-14)
    assert torch.allclose(p.pressure_density, ref.pressure_density + P_b, rtol=1e-14)
    assert float(p.fit_quantity(condition0, y)[0]) == pytest.approx(
        float(ref.fit_quantity(condition0, y)[0]) + float(rho_b), rel=1e-14
    )


def test_bsm_mass_is_comoving_relative_to_the_electron():
    """The BSM comoving mass is mass * (m_i/m_e), mass being the x-clock of the vmapped surface."""
    logx = -1.3
    p = BSMEMParticle(**_em_kwargs(), bsm_species=[{"dofs": 2, "mass": 7.0}])
    p.set_logx(logx)
    p.prepare(torch.zeros(1, 0))
    assert float(p.mass) == pytest.approx(math.exp(logx), rel=1e-14)
    expect = boson_rho_P(p.get_temperature(), p.mass * (7.0 / ME), 2.0, p._bsm_k)
    got = p.bsm_rho_P(p.get_temperature(), p.mass)
    assert float(got[0]) == float(expect[0]) and float(got[1]) == float(expect[1])


# --- conditioning over m_phi -------------------------------------------------------------------


def test_mass_conditioning_scales_every_species_and_is_inert_at_rho_zero():
    """m_phi scales as 10**(width*condition), so the centre row reproduces the unconditional run."""
    width = 0.3
    p = BSMEMParticle(
        **_em_kwargs(),
        bsm_species=PHI_AP,
        condition_dim=1,
        net=_MLP_HEAD,
        condition_prior=ConditionPrior(mass=LogAxis(width)),
    )
    flat = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP)
    condition = torch.tensor([[-1.0], [0.0], [1.0]])
    for q, r in ((p, condition), (flat, torch.zeros(3, 0))):
        q.set_logx(-1.0)
        q.prepare(r)
    assert p.bsm_mass_factors(condition)[0].tolist() == pytest.approx(
        [10.0**-width, 1.0, 10.0**width]
    )
    assert flat.bsm_mass_factors(torch.zeros(3, 0))[0] == 1.0
    # condition=0 row: identical to the unconditional particle at the same (T, mass)
    rho_b, P_b = p.bsm_rho_P(flat.get_temperature(), flat.mass, *p.bsm_mass_factors(condition))
    ref_b, refP_b = flat.bsm_rho_P(flat.get_temperature(), flat.mass)
    assert float(rho_b[1]) == float(ref_b[1]) and float(P_b[1]) == float(refP_b[1])
    # heavier phi -> less energy left in it at the same T
    assert float(rho_b[0]) > float(ref_b[1]) > float(rho_b[2])


def test_mass_conditioning_reaches_the_fit_quantity_per_row():
    """The mass scale reaches the fit quantity per row, so each row inverts against its own EoS."""
    p = BSMEMParticle(
        **_em_kwargs(),
        bsm_species=PHI_AP,
        condition_dim=1,
        net=_MLP_HEAD,
        condition_prior=ConditionPrior(mass=LogAxis(0.3)),
    )
    p.set_logx(-1.0)
    condition = torch.tensor([[-1.0], [0.0], [1.0]])
    p.prepare(condition)
    g = p.fit_quantity(condition, torch.ones(3, 1))
    assert g[0] > g[1] > g[2]  # heavier phi/A' -> more energy in rho_EM at fixed T
    # the condition=0 row equals the unconditional fit quantity at the same state
    flat = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP)
    flat.set_logx(-1.0)
    flat.prepare(torch.zeros(1, 0))
    assert float(g[1]) == pytest.approx(
        float(flat.fit_quantity(torch.zeros(1, 0), torch.ones(1, 1)))
    )


# --- the r axis (2-D conditioning) ---------------------------------------------------------------

# baked at the centre of R_BOUNDS: the A' carries r(condition)/r_mid on top (bsm_mass_factors)
R_BOUNDS = (2.01, 2.7)
R_MID = 0.5 * sum(R_BOUNDS)
PHI_AP_R = [
    {"dofs": 2, "mass": 10.0, "r_scaled": False},
    {"dofs": 3, "mass": R_MID * 10.0, "r_scaled": True},
]


_R_PRIOR = ConditionPrior(mass=LogAxis(0.3), r=LinearAxis(*R_BOUNDS))


def _r_particle(**kw):
    return BSMEMParticle(
        **_em_kwargs(),
        bsm_species=PHI_AP_R,
        condition_dim=2,
        net=_MLP_HEAD,
        condition_prior=_R_PRIOR,
        **kw,
    )


def test_r_factor_maps_condition_column_1_onto_the_r_bounds():
    """Condition column 1 maps onto the r bounds, and is a plain 1.0 when there is no r axis."""
    p = _r_particle()
    condition = torch.tensor([[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]])
    f = p.bsm_mass_factors(condition)[1]
    assert f.tolist() == pytest.approx([R_BOUNDS[0] / R_MID, 1.0, R_BOUNDS[1] / R_MID])
    # no r axis -> a plain 1.0, so the 1-D conditional and unconditional paths are untouched
    flat = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP_R)
    assert flat.bsm_mass_factors(torch.zeros(3, 2))[1] == 1.0


def test_r_conditioning_scales_only_the_ap():
    """Only the A' mass follows r; at the centre row the 2-D particle matches the fixed-r one."""
    p = _r_particle()
    p.set_logx(-1.0)
    condition = torch.tensor([[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]])
    p.prepare(condition)
    T, mass = p.get_temperature(), p.mass
    got = p.bsm_rho_P(T, mass, *p.bsm_mass_factors(condition))[0]
    # heavier A' -> less energy left in it at the same T; phi contributes identically per row
    assert float(got[0]) > float(got[1]) > float(got[2])
    phi_only = boson_rho_P(T, mass * (10.0 / ME), 2.0, p._bsm_k)[0]
    ap = got - phi_only
    r_vals = torch.tensor([R_BOUNDS[0], R_MID, R_BOUNDS[1]])
    for i in range(3):
        expect = boson_rho_P(T[i], mass[i] * (r_vals[i] * 10.0 / ME), 3.0, p._bsm_k)[0]
        assert float(ap[i]) == pytest.approx(float(expect), rel=1e-12)
    flat = BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP_R)
    flat.set_logx(-1.0)
    flat.prepare(torch.zeros(1, 0))
    assert float(got[1]) == pytest.approx(float(flat.bsm_rho_P(T[1], mass[1])[0]), rel=1e-14)


def test_r_reaches_the_fit_quantity_per_row():
    """The r factor reaches the fit quantity, so rho_EM varies with r across the condition rows."""
    p = _r_particle()
    p.set_logx(-1.0)
    condition = torch.tensor([[0.0, -1.0], [0.0, 0.0], [0.0, 1.0]])
    p.prepare(condition)
    g = p.fit_quantity(condition, torch.ones(3, 1))
    assert g[0] > g[1] > g[2]  # heavier A' -> more energy in rho_EM at fixed T


def test_bsm_reference_resolves_r():
    """bsm_reference bakes a requested r into the closure, and refuses one without an r axis."""
    p = _r_particle()
    p.set_logx(-1.0)
    p.prepare(torch.zeros(1, 2))
    T, mass = p.get_temperature(), p.mass
    got = p.bsm_reference(scale=1.0, r=R_BOUNDS[1])(T, mass)[0]
    expect = p.bsm_rho_P(T, mass, 1.0, R_BOUNDS[1] / R_MID)[0]
    assert float(got) == float(expect)
    with pytest.raises(AssertionError, match="r condition axis"):
        BSMEMParticle(**_em_kwargs(), bsm_species=PHI_AP_R).bsm_reference(r=2.7)


def test_the_r_axis_needs_a_second_channel_and_an_r_scaled_species():
    """An r prior needs both a second condition channel and a species marked r_scaled."""
    with pytest.raises(AssertionError, match="condition channel"):
        BSMEMParticle(
            **_em_kwargs(),
            bsm_species=PHI_AP_R,
            condition_dim=1,
            net=_MLP_HEAD,
            condition_prior=_R_PRIOR,
        )
    with pytest.raises(AssertionError, match="r_scaled"):
        BSMEMParticle(
            **_em_kwargs(),
            bsm_species=PHI_AP,
            condition_dim=2,
            net=_MLP_HEAD,
            condition_prior=_R_PRIOR,
        )


def test_thermal_mass_leaves_the_bsm_eos_at_the_vacuum_mass():
    """The BSM species scale off the vacuum electron mass, not off m_kin."""
    condition0, y = torch.zeros(1, 0), torch.ones(1, 3)
    off = BSMEMParticle(**_em_kwargs(3), bsm_species=PHI_AP)
    on = BSMEMParticle(**_em_kwargs(3), bsm_species=PHI_AP, thermal_mass=True)
    for p in (off, on):
        p.set_logx(-1.5)
        p.prepare(condition0)
    assert (on.mass > off.mass).all()
    assert torch.equal(on.energy_density, off.energy_density)
    assert torch.equal(on.pressure_density, off.pressure_density)
    assert torch.equal(on.fit_quantity(condition0, y), off.fit_quantity(condition0, y))


def test_ideal_rho_plus_P_excludes_the_bsm_species():
    """The matter potential's input stays the e+- pair alone, which is what lets BSM run on the
    ATAO leg: `ideal_rho_plus_P` is the only thing the frame reads off the EM node (atao.py), and
    phi/A' are not charged under the weak interaction."""
    condition0 = torch.zeros(1, 0)
    for thermal in (False, True):
        ref = EMParticle(**_em_kwargs(3), thermal_mass=thermal)
        bsm = BSMEMParticle(**_em_kwargs(3), bsm_species=PHI_AP, thermal_mass=thermal)
        for p in (ref, bsm):
            p.set_logx(-1.5)
            p.prepare(condition0)
        # the BSM term is large here, so an accidental inclusion could not hide in the tolerance
        assert float(bsm.energy_density) > 1.1 * float(ref.energy_density)
        assert torch.equal(bsm.ideal_rho_plus_P, ref.ideal_rho_plus_P)
